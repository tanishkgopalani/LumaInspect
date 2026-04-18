"""Catalog construction + stratified train/val/test split utilities.

The Severstal dataset has 12,568 training images, ~53% of which carry at
least one defect annotation. A useful split must preserve two things:

1. The ratio of defect vs. no-defect images.
2. The relative frequency of each defect-class combination (``"3,4"`` multi-
   class images, for instance, are rare and need to appear in every split).

We encode both by building a single stratification label per image — the
sorted, comma-joined list of defect class IDs (``""`` for negatives) — and
feeding that to ``sklearn.model_selection.train_test_split``. Rare
combinations that occur in only one or two images get merged into a
fallback bucket so ``stratify`` does not raise.

.. note::
    Pandas' default ``read_csv`` converts empty string cells to ``NaN``. If
    you need the ``defect_classes`` column to round-trip losslessly (empty
    string stays empty string), read the split CSVs with
    ``pd.read_csv(path, keep_default_na=False, dtype={"defect_classes": str})``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


# --- Public API --------------------------------------------------------------


def build_catalog(
    train_images_dir: Path,
    train_csv_path: Path,
    masks_binary_dir: Path,
    masks_multilabel_dir: Path,
    base_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """Build the full per-image catalog for the Severstal dataset.

    Args:
        train_images_dir: Directory containing the 12,568 training JPEGs.
        train_csv_path: Path to Severstal's ``train.csv`` annotations file.
        masks_binary_dir: Directory where binary ``.npy`` masks live
            (referenced in the output; does not need to exist yet).
        masks_multilabel_dir: Directory where multi-label ``.npy`` masks live.
        base_dir: If provided, all paths in the output DataFrame are stored
            relative to this directory (e.g. the repo root). If ``None``,
            absolute paths are used.

    Returns:
        A DataFrame with one row per image and the columns:
        ``image_id``, ``image_path``, ``binary_mask_path``,
        ``multilabel_mask_path``, ``has_defect`` (bool),
        ``defect_classes`` (e.g. ``"3,4"`` or ``""``).
    """
    train_images_dir = Path(train_images_dir)
    train_csv_path = Path(train_csv_path)
    masks_binary_dir = Path(masks_binary_dir)
    masks_multilabel_dir = Path(masks_multilabel_dir)

    def _fmt(p: Path) -> str:
        if base_dir is not None:
            return str(p.relative_to(base_dir))
        return str(p)

    # --- Scan images on disk ---
    image_files = sorted(p.name for p in train_images_dir.glob("*.jpg"))
    if not image_files:
        raise FileNotFoundError(
            f"No .jpg files found under {train_images_dir}. "
            "Check that the Severstal dataset is extracted at this path."
        )

    # --- Load CSV and aggregate classes per image ---
    df = pd.read_csv(train_csv_path)
    # Build map: image_id -> sorted list of class ids (as strings).
    classes_per_image: Dict[str, List[str]] = {}
    for image_id, class_id in zip(df["ImageId"], df["ClassId"]):
        classes_per_image.setdefault(str(image_id), []).append(str(int(class_id)))

    rows = []
    for image_id in image_files:
        classes = sorted(set(classes_per_image.get(image_id, [])), key=int)
        defect_classes = ",".join(classes)
        rows.append(
            {
                "image_id": image_id,
                "image_path": _fmt(train_images_dir / image_id),
                "binary_mask_path": _fmt(
                    masks_binary_dir / f"{Path(image_id).stem}.npy"
                ),
                "multilabel_mask_path": _fmt(
                    masks_multilabel_dir / f"{Path(image_id).stem}.npy"
                ),
                "has_defect": bool(classes),
                "defect_classes": defect_classes,
            }
        )

    return pd.DataFrame(rows)


def stratified_split(
    catalog: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42,
    min_stratum_size: int = 5,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split the catalog into train/val/test, stratified on class combos.

    Stratification uses the ``defect_classes`` column (``""`` for negatives,
    ``"3"``, ``"3,4"`` etc.). Strata with fewer than ``min_stratum_size``
    members are merged into a fallback bucket so ``train_test_split`` does
    not fail on single-image groups.

    Args:
        catalog: DataFrame produced by :func:`build_catalog`.
        train_ratio: Fraction of images for the training split.
        val_ratio: Fraction of images for the validation split.
        test_ratio: Fraction of images for the test split.
        random_state: Seed for reproducibility.
        min_stratum_size: Minimum samples required to keep a stratum
            distinct; smaller groups fall back to ``has_defect`` only.

    Returns:
        Tuple ``(train_df, val_df, test_df)``.
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-6):
        raise ValueError(
            f"ratios must sum to 1.0, got {train_ratio + val_ratio + test_ratio}"
        )

    strat = _build_stratify_labels(catalog, min_stratum_size=min_stratum_size)

    # First carve off the test split, then split the remainder into train/val.
    train_val_df, test_df = train_test_split(
        catalog,
        test_size=test_ratio,
        stratify=strat,
        random_state=random_state,
    )

    # Recompute stratification for the remaining rows.
    remaining_strat = strat.loc[train_val_df.index]
    # val proportion within the remaining (train+val) pool:
    val_prop = val_ratio / (train_ratio + val_ratio)

    train_df, val_df = train_test_split(
        train_val_df,
        test_size=val_prop,
        stratify=remaining_strat,
        random_state=random_state,
    )

    # Sort by image_id for deterministic output order.
    train_df = train_df.sort_values("image_id").reset_index(drop=True)
    val_df = val_df.sort_values("image_id").reset_index(drop=True)
    test_df = test_df.sort_values("image_id").reset_index(drop=True)

    return train_df, val_df, test_df


def summarize_splits(splits: Dict[str, pd.DataFrame]) -> str:
    """Return a human-readable summary of split composition.

    Args:
        splits: Mapping from split name (``"train"``/``"val"``/``"test"``)
            to the corresponding DataFrame.

    Returns:
        Multi-line string with row counts, defect ratios, and per-class
        distribution for each split.
    """
    lines = []
    total = sum(len(df) for df in splits.values())
    lines.append(f"Total images across all splits: {total}")
    for name, df in splits.items():
        n = len(df)
        n_defect = int(df["has_defect"].sum())
        pct = (n_defect / n * 100.0) if n else 0.0
        lines.append(
            f"  {name:5s} n={n:5d}  defect={n_defect:5d} ({pct:5.2f}%)"
        )
        # Per-class counts (multi-class images count in multiple classes).
        class_counts = {c: 0 for c in ("1", "2", "3", "4")}
        for combo in df["defect_classes"]:
            if not combo:
                continue
            for c in combo.split(","):
                class_counts[c] = class_counts.get(c, 0) + 1
        counts_str = "  ".join(
            f"c{c}={class_counts[c]}" for c in ("1", "2", "3", "4")
        )
        lines.append(f"         {counts_str}")
    return "\n".join(lines)


# --- Internal helpers --------------------------------------------------------


def _build_stratify_labels(
    catalog: pd.DataFrame, min_stratum_size: int
) -> pd.Series:
    """Produce a stratification label per row, merging tiny groups."""
    labels = catalog["defect_classes"].fillna("").astype(str).copy()
    counts = labels.value_counts()
    rare = set(counts[counts < min_stratum_size].index)
    if rare:
        # Merge rare class combinations into a coarser "has_defect" bucket.
        labels = labels.map(
            lambda s: ("__RARE_DEFECT__" if s and s in rare else s)
        )
    return labels
