"""Prepare the Severstal dataset for LumaInspect training.

This script performs two jobs, selectable via subcommand:

* ``masks`` (default) — Decode every RLE annotation in ``train.csv`` into
  binary and multi-label ``.npy`` masks, and fill in all-zeros masks for
  images that have no CSV entry.
* ``split`` — Build a catalog of all training images and produce a
  stratified 70/15/15 train/val/test split, written to
  ``data/processed/{train,val,test}.csv``.

Usage::

    python data/prepare_data.py masks                 # generate all masks
    python data/prepare_data.py masks --limit 5       # smoke-test on 5 images
    python data/prepare_data.py split                 # produce split CSVs
    python data/prepare_data.py masks --dataset-root /custom/path

The script is idempotent — re-running it reuses existing files and only
writes missing masks.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

# Allow ``python data/prepare_data.py`` style invocation by putting the repo
# root on ``sys.path`` so the ``data`` package imports resolve cleanly.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from data.rle_utils import rle_decode  # noqa: E402
from data.split_utils import (  # noqa: E402
    build_catalog,
    stratified_split,
    summarize_splits,
)


# --- Dataset constants -------------------------------------------------------

MASK_SHAPE: tuple[int, int] = (256, 1600)
NUM_CLASSES: int = 4  # Severstal has exactly 4 defect classes

# Default paths (relative to repo root); all overridable via CLI flags.
DEFAULT_DATASET_ROOT = _REPO_ROOT / "severstal-steel-defect-detection"
DEFAULT_PROCESSED_DIR = _REPO_ROOT / "data" / "processed"


# --- Mask generation ---------------------------------------------------------


def _group_annotations_by_image(train_csv_path: Path) -> Dict[str, List[tuple[int, str]]]:
    """Load ``train.csv`` and group ``(class_id, rle)`` by ``ImageId``.

    Args:
        train_csv_path: Path to Severstal's ``train.csv``.

    Returns:
        Mapping from image filename to a list of ``(class_id, rle_string)``
        tuples. Images not present in the CSV are absent from the map.
    """
    df = pd.read_csv(train_csv_path)
    grouped: Dict[str, List[tuple[int, str]]] = {}
    for image_id, class_id, rle in zip(
        df["ImageId"], df["ClassId"], df["EncodedPixels"]
    ):
        grouped.setdefault(str(image_id), []).append((int(class_id), rle))
    return grouped


def _build_masks_for_image(
    annotations: List[tuple[int, str]],
) -> tuple[np.ndarray, np.ndarray]:
    """Build the binary and multi-label masks for one image.

    Args:
        annotations: List of ``(class_id, rle)`` pairs. May be empty (for
            negative images).

    Returns:
        ``(binary_mask, multilabel_mask)`` — shapes ``(H, W)`` and
        ``(4, H, W)`` respectively, dtype ``uint8``, values ``{0, 1}``.
    """
    multilabel = np.zeros((NUM_CLASSES, *MASK_SHAPE), dtype=np.uint8)
    for class_id, rle in annotations:
        if not (1 <= class_id <= NUM_CLASSES):
            raise ValueError(
                f"Unexpected class_id {class_id}; expected 1..{NUM_CLASSES}."
            )
        multilabel[class_id - 1] = rle_decode(rle, MASK_SHAPE)

    # Binary mask is the union across the 4 class channels.
    binary = multilabel.any(axis=0).astype(np.uint8)
    return binary, multilabel


def generate_masks(
    dataset_root: Path,
    processed_dir: Path,
    limit: Optional[int] = None,
    force: bool = False,
) -> None:
    """Generate binary + multi-label ``.npy`` masks for every training image.

    Args:
        dataset_root: Root of the Severstal dataset (contains
            ``train.csv`` and ``train_images/``).
        processed_dir: Output directory. Masks are written to
            ``{processed_dir}/masks_binary/`` and
            ``{processed_dir}/masks_multilabel/``.
        limit: If set, only the first ``limit`` images (alphabetically by
            filename) are processed. Useful for smoke-testing.
        force: If True, overwrite existing ``.npy`` files; otherwise skip
            them so re-runs are cheap and idempotent.
    """
    train_images_dir = dataset_root / "train_images"
    train_csv_path = dataset_root / "train.csv"

    if not train_images_dir.is_dir():
        raise FileNotFoundError(
            f"train_images directory not found at {train_images_dir}"
        )
    if not train_csv_path.is_file():
        raise FileNotFoundError(f"train.csv not found at {train_csv_path}")

    binary_dir = processed_dir / "masks_binary"
    multilabel_dir = processed_dir / "masks_multilabel"
    binary_dir.mkdir(parents=True, exist_ok=True)
    multilabel_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading annotations from {train_csv_path} ...")
    annotations = _group_annotations_by_image(train_csv_path)

    image_files = sorted(p.name for p in train_images_dir.glob("*.jpg"))
    if limit is not None:
        image_files = image_files[:limit]

    print(
        f"Processing {len(image_files)} images "
        f"({sum(1 for i in image_files if i in annotations)} with defects, "
        f"{sum(1 for i in image_files if i not in annotations)} negatives)."
    )

    n_written = 0
    n_skipped = 0
    for image_id in tqdm(image_files, desc="masks", unit="img"):
        stem = Path(image_id).stem
        bin_path = binary_dir / f"{stem}.npy"
        ml_path = multilabel_dir / f"{stem}.npy"

        if not force and bin_path.exists() and ml_path.exists():
            n_skipped += 1
            continue

        image_annotations = annotations.get(image_id, [])
        binary, multilabel = _build_masks_for_image(image_annotations)

        # Atomic-ish writes: numpy.save writes to the final path directly,
        # but because we only reach this line when both files need updating
        # we write both even if only one was missing — this keeps the pair
        # in sync.
        np.save(bin_path, binary)
        np.save(ml_path, multilabel)
        n_written += 1

    print(f"Done. Wrote {n_written} mask pairs, skipped {n_skipped} existing.")


# --- Split generation --------------------------------------------------------


def generate_splits(
    dataset_root: Path,
    processed_dir: Path,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    random_state: int,
) -> None:
    """Build the image catalog and write train/val/test CSVs.

    Args:
        dataset_root: Root of the Severstal dataset.
        processed_dir: Destination directory for ``train.csv``, ``val.csv``,
            and ``test.csv``.
        train_ratio: Fraction for the training split.
        val_ratio: Fraction for the validation split.
        test_ratio: Fraction for the test split.
        random_state: Seed for reproducibility.
    """
    train_images_dir = dataset_root / "train_images"
    train_csv_path = dataset_root / "train.csv"
    binary_dir = processed_dir / "masks_binary"
    multilabel_dir = processed_dir / "masks_multilabel"

    processed_dir.mkdir(parents=True, exist_ok=True)

    print("Building catalog ...")
    catalog = build_catalog(
        train_images_dir=train_images_dir,
        train_csv_path=train_csv_path,
        masks_binary_dir=binary_dir,
        masks_multilabel_dir=multilabel_dir,
        base_dir=_REPO_ROOT,
    )
    print(f"  catalog: {len(catalog)} images, "
          f"{int(catalog['has_defect'].sum())} with defects.")

    train_df, val_df, test_df = stratified_split(
        catalog,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        random_state=random_state,
    )

    train_path = processed_dir / "train.csv"
    val_path = processed_dir / "val.csv"
    test_path = processed_dir / "test.csv"
    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    print("\n" + summarize_splits(
        {"train": train_df, "val": val_df, "test": test_df}
    ))
    print(f"\nWrote:\n  {train_path}\n  {val_path}\n  {test_path}")
    print(
        "\nTip: to preserve the empty-string convention for negatives when "
        "reading these CSVs, use:\n"
        "  pd.read_csv(path, keep_default_na=False, "
        'dtype={"defect_classes": str})'
    )


# --- CLI ---------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="LumaInspect data preparation (masks + splits)."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help="Path to the Severstal dataset root "
             "(contains train.csv + train_images/).",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=DEFAULT_PROCESSED_DIR,
        help="Output directory for processed artifacts.",
    )

    sub = parser.add_subparsers(dest="command")

    p_masks = sub.add_parser("masks", help="Generate .npy masks from RLE.")
    p_masks.add_argument(
        "--limit", type=int, default=None,
        help="Process only the first N images (smoke-test mode).",
    )
    p_masks.add_argument(
        "--force", action="store_true",
        help="Overwrite existing .npy files.",
    )

    p_split = sub.add_parser("split", help="Build train/val/test CSVs.")
    p_split.add_argument("--train-ratio", type=float, default=0.70)
    p_split.add_argument("--val-ratio", type=float, default=0.15)
    p_split.add_argument("--test-ratio", type=float, default=0.15)
    p_split.add_argument("--random-state", type=int, default=42)

    return parser


def main(argv: Optional[List[str]] = None) -> None:
    """Entry point for the CLI."""
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    # Default subcommand = ``masks`` (matches README/task wording where
    # ``python data/prepare_data.py`` should generate masks).
    command = args.command or "masks"

    if command == "masks":
        generate_masks(
            dataset_root=args.dataset_root,
            processed_dir=args.processed_dir,
            limit=getattr(args, "limit", None),
            force=getattr(args, "force", False),
        )
    elif command == "split":
        generate_splits(
            dataset_root=args.dataset_root,
            processed_dir=args.processed_dir,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            random_state=args.random_state,
        )
    else:
        parser.error(f"Unknown command: {command}")


if __name__ == "__main__":
    main()
