# C6 · Severity calculator

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict

import cv2
import numpy as np


def calculate_severity(mask: np.ndarray, severity_threshold: float = 5.0) -> Dict:
    """Compute defect severity statistics from a binary mask.

    Parameters
    ----------
    mask : np.ndarray
        Binary mask, shape ``(H, W)``, dtype uint8, values ``{0, 1}``.
    severity_threshold : float
        Severity-percentage cutoff above which ``action_required`` is True.

    Returns
    -------
    dict
        ``{
            "timestamp": ISO-8601 UTC string,
            "severity_percentage": float,
            "bounding_box": {"x": int, "y": int, "w": int, "h": int},
            "defect_type": str,
            "action_required": bool,
        }``
    """
    if mask is None:
        raise ValueError("calculate_severity received mask=None.")
    if mask.ndim != 2:
        raise ValueError(f"Expected 2D mask (H, W); got shape {mask.shape}.")

    # Work in uint8 for OpenCV. Values other than 0 are treated as foreground.
    mask_u8 = mask.astype(np.uint8)
    if mask_u8.max() == 1:
        mask_u8 = mask_u8 * 255  # cv2.findContours wants {0, 255}

    total_pixels = int(mask_u8.size)
    defect_pixels = int(np.count_nonzero(mask_u8))
    severity_percentage = (defect_pixels / total_pixels) * 100.0 if total_pixels else 0.0

    # Locate bounding box of the largest contour.
    bbox = {"x": 0, "y": 0, "w": 0, "h": 0}
    if defect_pixels > 0:
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(largest)
            bbox = {"x": int(x), "y": int(y), "w": int(w), "h": int(h)}

    action_required = bool(severity_percentage > float(severity_threshold))

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "severity_percentage": float(severity_percentage),
        "bounding_box": bbox,
        "defect_type": "Surface Defect",
        "action_required": action_required,
    }
