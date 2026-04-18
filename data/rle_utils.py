"""Run-Length Encoding utilities for the Severstal steel defect dataset.

Severstal encodes each annotated defect as a column-major (Fortran-order)
Run-Length Encoded (RLE) string. Every RLE is a space-separated sequence of
`start length start length ...` pairs where `start` is a 1-indexed position
into the column-major flattened pixel array of a (height, width) mask.

Reference:
    https://www.kaggle.com/c/severstal-steel-defect-detection/overview/evaluation
"""

from __future__ import annotations

import math
from typing import Tuple, Union

import numpy as np


# A sentinel type hint covering both `str` and the various "empty" values that
# appear in the Severstal CSV (NaN floats read by pandas, None, empty string).
RLEInput = Union[str, float, None]


def _is_empty_rle(rle_string: RLEInput) -> bool:
    """Return True if the RLE payload is considered empty/NaN."""
    if rle_string is None:
        return True
    if isinstance(rle_string, float) and math.isnan(rle_string):
        return True
    if isinstance(rle_string, str) and rle_string.strip() == "":
        return True
    return False


def rle_decode(rle_string: RLEInput, shape: Tuple[int, int]) -> np.ndarray:
    """Decode a Severstal column-major RLE string into a binary mask.

    Args:
        rle_string: Space-separated `start length` pairs. Starts are 1-indexed
            into the column-major (Fortran-order) flattened pixel array. May
            also be ``None``, ``NaN`` or an empty/whitespace-only string — all
            of which yield an all-zeros mask of ``shape``.
        shape: Target mask shape as ``(height, width)`` — e.g. ``(256, 1600)``
            for Severstal images.

    Returns:
        ``np.ndarray`` of dtype ``uint8`` and shape ``shape`` with values in
        ``{0, 1}``.

    Raises:
        ValueError: If ``shape`` is not a 2-tuple of positive ints, if the RLE
            string contains non-integer tokens, has an odd number of tokens,
            or encodes a run that extends beyond the mask.
    """
    # --- Validate shape ---
    if (
        not isinstance(shape, tuple)
        or len(shape) != 2
        or not all(isinstance(d, int) and d > 0 for d in shape)
    ):
        raise ValueError(
            f"shape must be a 2-tuple of positive ints, got {shape!r}"
        )
    height, width = shape
    total_pixels = height * width

    # --- Handle empty / NaN cases ---
    if _is_empty_rle(rle_string):
        return np.zeros(shape, dtype=np.uint8)

    # At this point rle_string is a non-empty str.
    assert isinstance(rle_string, str)

    tokens = rle_string.split()
    if len(tokens) % 2 != 0:
        raise ValueError(
            f"RLE string must contain an even number of tokens "
            f"(start/length pairs), got {len(tokens)} tokens."
        )

    try:
        nums = np.asarray(tokens, dtype=np.int64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"RLE string contains non-integer tokens: {exc}") from exc

    starts = nums[0::2]
    lengths = nums[1::2]

    if np.any(starts < 1):
        raise ValueError("RLE starts must be >= 1 (1-indexed positions).")
    if np.any(lengths < 1):
        raise ValueError("RLE run lengths must be >= 1.")

    # Convert to 0-indexed positions.
    starts0 = starts - 1
    ends0 = starts0 + lengths  # exclusive

    if np.any(ends0 > total_pixels):
        raise ValueError(
            f"RLE run extends past the end of the mask "
            f"(max index {ends0.max()} > total pixels {total_pixels})."
        )

    # Build the flat column-major mask, then reshape using Fortran order so
    # that indexing follows column-first traversal (Severstal convention).
    flat = np.zeros(total_pixels, dtype=np.uint8)
    for s, e in zip(starts0, ends0):
        flat[s:e] = 1

    return flat.reshape(shape, order="F")


def rle_encode(mask: np.ndarray) -> str:
    """Encode a binary mask back to a Severstal-style column-major RLE string.

    This is the inverse of :func:`rle_decode` for any mask with values in
    ``{0, 1}``. For an all-zeros mask the function returns an empty string.

    Args:
        mask: 2-D array of dtype integer or boolean with values in ``{0, 1}``.

    Returns:
        Space-separated ``start length`` pairs (1-indexed, column-major). An
        empty string is returned for an all-zeros mask, matching the "no
        annotation" convention in Severstal's CSV.

    Raises:
        ValueError: If ``mask`` is not a 2-D array or contains values outside
            ``{0, 1}``.
    """
    if not isinstance(mask, np.ndarray):
        raise ValueError(f"mask must be a numpy ndarray, got {type(mask).__name__}.")
    if mask.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {mask.shape}.")

    # Coerce boolean / other integer dtypes to uint8 for consistent handling.
    if mask.dtype == np.bool_:
        bin_mask = mask.astype(np.uint8)
    else:
        unique_vals = np.unique(mask)
        if not np.all(np.isin(unique_vals, (0, 1))):
            raise ValueError(
                f"mask must contain only 0 and 1, got unique values {unique_vals}."
            )
        bin_mask = mask.astype(np.uint8)

    # Flatten in column-major order, then locate run boundaries by comparing
    # neighbouring pixels. We pad with a leading/trailing zero so runs that
    # start or end at the array boundaries still register as transitions.
    flat = bin_mask.flatten(order="F")
    if flat.sum() == 0:
        return ""

    padded = np.concatenate(([0], flat, [0]))
    diffs = np.diff(padded)
    run_starts = np.where(diffs == 1)[0]  # 0-indexed into `flat`
    run_ends = np.where(diffs == -1)[0]   # exclusive, 0-indexed into `flat`
    run_lengths = run_ends - run_starts

    # Convert back to the 1-indexed Severstal convention.
    pairs = np.empty(run_starts.size * 2, dtype=np.int64)
    pairs[0::2] = run_starts + 1
    pairs[1::2] = run_lengths
    return " ".join(str(int(v)) for v in pairs)
