# C2 · Augmentation pipeline (config-driven)

from __future__ import annotations

import albumentations as A
from albumentations.pytorch import ToTensorV2

# ImageNet normalization stats — required by torchvision pretrained backbones.
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def _build_augmentation(name: str, cfg):
    """Resolve a single augmentation string identifier into its
    albumentations transform instance, parameterised from ``cfg``.

    Raises
    ------
    ValueError
        If ``name`` is not a recognised augmentation identifier.
    """
    if name == "RandomCrop":
        return A.RandomCrop(height=cfg.image_height, width=cfg.image_width, p=1.0)
    if name == "HorizontalFlip":
        return A.HorizontalFlip(p=0.5)
    if name == "VerticalFlip":
        return A.VerticalFlip(p=0.5)
    if name == "ShiftScaleRotate":
        return A.ShiftScaleRotate(
            shift_limit=0.0625,
            scale_limit=0.1,
            rotate_limit=10,
            p=0.5,
        )
    if name == "RandomBrightnessContrast":
        return A.RandomBrightnessContrast(p=0.5)
    if name == "MotionBlur":
        return A.MotionBlur(blur_limit=5, p=0.3)
    if name == "GaussNoise":
        return A.GaussNoise(var_limit=(10.0, 50.0), p=0.2)
    if name == "Normalize":
        return A.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD)

    raise ValueError(
        f"Unknown augmentation identifier: {name!r}. "
        "Valid options: 'RandomCrop', 'HorizontalFlip', 'VerticalFlip', "
        "'ShiftScaleRotate', 'RandomBrightnessContrast', 'MotionBlur', "
        "'GaussNoise', 'Normalize'."
    )


def get_transform(split: str, cfg):
    """Build an albumentations transform pipeline for the given split.

    Parameters
    ----------
    split : str
        One of ``"train"``, ``"val"``, ``"test"`` (or any path containing
        one of those tokens — keeps backward-compatibility with callers
        that pass the CSV path).
    cfg : TrainingConfig
        Configuration object. ``cfg.augmentation_list`` drives the train
        pipeline; ``cfg.val_image_size`` drives the val/test pipeline.

    Returns
    -------
    A.Compose
        The composed albumentations pipeline. For train, it is built
        dynamically from ``cfg.augmentation_list``; for val/test, it is
        a minimal Normalize + ToTensorV2 pipeline.
    """
    split_lower = str(split).lower()
    is_train = "train" in split_lower and "val" not in split_lower and "test" not in split_lower

    if is_train:
        pipeline = [_build_augmentation(name, cfg) for name in cfg.augmentation_list]
        pipeline.append(ToTensorV2())
        return A.Compose(pipeline)

    # Val / test pipeline — images already at val_image_size (256 x 1600).
    return A.Compose([
        A.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
        ToTensorV2(),
    ])
