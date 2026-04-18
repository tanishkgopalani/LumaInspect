# C5 · Single-frame inference function

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision


# ImageNet normalization stats — matches the training pipeline.
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Model input resolution. Matches the training `cfg.image_height/width` default.
_MODEL_INPUT_HEIGHT = 256
_MODEL_INPUT_WIDTH = 512

# Output channels of the deployed binary segmentation head.
_NUM_CLASSES = 1


def _build_default_model(num_classes: int = _NUM_CLASSES) -> nn.Module:
    """Reconstruct the deployed architecture (DeepLabV3-MobileNetV3-Large).

    Built without pretrained weights — the caller loads a task-trained
    state dict via ``load_model``.
    """
    model = torchvision.models.segmentation.deeplabv3_mobilenet_v3_large(weights=None)

    # Replace the main and auxiliary classifier heads to emit num_classes channels.
    main_in = model.classifier[-1].in_channels
    model.classifier[-1] = nn.Conv2d(main_in, num_classes, kernel_size=1)
    if getattr(model, "aux_classifier", None) is not None:
        aux_in = model.aux_classifier[-1].in_channels
        model.aux_classifier[-1] = nn.Conv2d(aux_in, num_classes, kernel_size=1)

    return model


def load_model(weights_path: str, device: torch.device) -> nn.Module:
    """Load segmentation model weights and return a model ready for inference.

    Parameters
    ----------
    weights_path : str
        Path to a ``.pth`` state dict saved by ``training/train.py``.
    device : torch.device
        Device the model should live on (``cuda`` or ``cpu``).

    Returns
    -------
    nn.Module
        DeepLabV3-MobileNetV3-Large model in eval mode, on ``device``.
    """
    model = _build_default_model(num_classes=_NUM_CLASSES)
    state_dict = torch.load(weights_path, map_location=device, weights_only=False)

    # Unwrap common wrappers (DataParallel, checkpoint dicts, etc.).
    if isinstance(state_dict, dict) and "state_dict" in state_dict and not any(
        k.startswith(("classifier.", "backbone.", "aux_classifier.")) for k in state_dict.keys()
    ):
        state_dict = state_dict["state_dict"]

    if isinstance(state_dict, dict):
        state_dict = {k.replace("module.", "", 1) if k.startswith("module.") else k: v
                      for k, v in state_dict.items()}

    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()
    return model


def _preprocess(frame_bgr: np.ndarray) -> Tuple[torch.Tensor, Tuple[int, int]]:
    """BGR frame → normalized CHW tensor + original ``(H, W)``."""
    if frame_bgr is None or frame_bgr.size == 0:
        raise ValueError("predict_mask received an empty frame.")

    orig_h, orig_w = frame_bgr.shape[:2]

    # BGR → RGB
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    # Resize to model input size (W, H for cv2.resize).
    resized = cv2.resize(
        frame_rgb,
        (_MODEL_INPUT_WIDTH, _MODEL_INPUT_HEIGHT),
        interpolation=cv2.INTER_LINEAR,
    )

    # To float32 in [0, 1], then ImageNet normalize.
    img = resized.astype(np.float32) / 255.0
    img = (img - _IMAGENET_MEAN) / _IMAGENET_STD

    # HWC → CHW, add batch dim.
    tensor = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).unsqueeze(0)
    return tensor, (orig_h, orig_w)


@torch.no_grad()
def predict_mask(
    model: nn.Module,
    frame_bgr: np.ndarray,
    device: torch.device,
    threshold: float = 0.5,
) -> np.ndarray:
    """Run a single forward pass and return a binary mask at the frame's
    original resolution.

    Parameters
    ----------
    model : nn.Module
        Model returned by ``load_model`` (must be in eval mode).
    frame_bgr : np.ndarray
        BGR image of any size, shape ``(H, W, 3)``, dtype uint8.
    device : torch.device
        Device to run inference on.
    threshold : float
        Sigmoid threshold. Pixels with prob > threshold become 1.

    Returns
    -------
    np.ndarray
        Binary mask, shape ``(H, W)``, dtype uint8, values ``{0, 1}``.
    """
    input_tensor, (orig_h, orig_w) = _preprocess(frame_bgr)
    input_tensor = input_tensor.to(device, non_blocking=True)

    logits = model(input_tensor)["out"]         # (1, num_classes, H, W)
    probs = torch.sigmoid(logits)[0, 0]         # (H, W) for binary head

    binary = (probs > threshold).to(torch.uint8).cpu().numpy()

    # Resize back to original frame dimensions.
    # cv2.resize expects (W, H).
    mask_full = cv2.resize(
        binary,
        (orig_w, orig_h),
        interpolation=cv2.INTER_NEAREST,
    )

    # Guarantee contract: dtype uint8, values {0, 1}.
    mask_full = mask_full.astype(np.uint8)
    return mask_full
