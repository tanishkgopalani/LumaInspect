"""
training/config.py
==================
Central hyperparameter and path configuration for LumaInspect model training.

Usage
-----
    from training.config import TrainingConfig

    # Use all defaults:
    cfg = TrainingConfig()

    # Override specific fields:
    cfg = TrainingConfig(
        encoder_name="efficientnet-b0",
        epochs=20,
        batch_size=16,
        train_csv_path="data/processed/train.csv",
    )

    print(cfg)   # Prints a readable summary of all settings.

Design notes
------------
- All path fields default to empty strings so the dataclass can be instantiated
  without a dataset present (e.g., in unit tests or IDE exploration).
- Paths should be set to absolute paths or paths relative to the project root
  before training begins.
- ``augmentation_list`` uses string identifiers that ``training/transforms.py``
  resolves into albumentations transforms — keeping config serialisable to JSON.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class TrainingConfig:
    # -------------------------------------------------------------------------
    # Model architecture using torchvision.models.segmentation
    # -------------------------------------------------------------------------

    encoder_name: str = "mobilenet_v3_large"
    """backbone for deeplabv3. options: 
    deeplabv3 - mobilenet_v3_large, resnet50, resnet101
    fcn - resnet50, resnet101
    lraspp - mobilenet_v3_large
    """

    decoder_type: str = "DeepLabV3"
    """Decoder architecture.  Options: 'FCN', 'LRASPP', 'DeepLabV3Plus'.
    'Unet' is the blueprint default — well-documented and fast.
    """

    in_channels: int = 3
    """Number of input image channels.  Severstal images are 3-channel JPEG (RGB)."""

    num_classes: int = 1
    """Number of output segmentation channels.
    - 1  → binary segmentation (defect vs. no-defect), use sigmoid activation.
    - 4  → multi-label (one channel per Severstal defect class), use sigmoid per channel.
    Set to 1 for the initial MVP; upgrade to 4 for multi-label production model.
    """

    weights: str = "default"
    """Pretrained weights for the encoder. Use "DEFAULT" for best weights through torchvision
    """

    # -------------------------------------------------------------------------
    # Loss function
    # -------------------------------------------------------------------------

    loss_fn: str = "dice+bce"
    """Loss function identifier resolved by ``training/train.py``.
    Options:
      'dice'       → DiceLoss (pure overlap-based)
      'bce'        → BCEWithLogitsLoss (pixel-wise binary cross-entropy)
      'dice+bce'   → 0.5 * DiceLoss + 0.5 * BCEWithLogitsLoss (blueprint default)
      'focal'      → FocalLoss (down-weights easy negatives — good for imbalance)
    The 'dice+bce' combo is robust for imbalanced segmentation datasets.
    """

    dice_weight: float = 0.5
    """Weight for Dice component when ``loss_fn == 'dice+bce'``.
    BCE weight is automatically set to ``1 - dice_weight``.
    """

    # -------------------------------------------------------------------------
    # Optimizer
    # -------------------------------------------------------------------------

    optimizer: str = "adamw"
    """Optimizer identifier.  Options: 'adamw', 'adam', 'sgd'.
    AdamW is the blueprint recommendation — adaptive LR + weight decay decoupled.
    """

    lr: float = 1e-4
    """Initial learning rate.  1e-4 is a safe default for fine-tuning pretrained
    encoders.  Consider increasing to 3e-4 if training from scratch.
    """

    weight_decay: float = 1e-4
    """L2 regularization coefficient.  Applied to all parameters except biases
    and normalization layers (handled correctly by AdamW).
    """

    # -------------------------------------------------------------------------
    # LR scheduler
    # -------------------------------------------------------------------------

    scheduler: str = "cosine"
    """LR scheduler identifier.
    Options:
      'cosine'   → CosineAnnealingLR (smooth decay to eta_min)
      'plateau'  → ReduceLROnPlateau (decay on val loss stagnation)
      'onecycle' → OneCycleLR (warmup + annealing in one pass)
      'none'     → No scheduler (constant LR)
    'cosine' works well for hackathon-length training (5–15 epochs).
    """

    scheduler_eta_min: float = 1e-8
    """Minimum LR for CosineAnnealingLR at the end of the cycle."""

    scheduler_patience: int = 3
    """Patience (epochs) for ReduceLROnPlateau before reducing LR."""

    scheduler_factor: float = 0.5
    """Multiplicative factor by which LR is reduced for ReduceLROnPlateau."""

    # -------------------------------------------------------------------------
    # Training loop
    # -------------------------------------------------------------------------

    epochs: int = 10
    """Total number of training epochs.  5–15 is typical for hackathon speed;
    train longer for a submission-quality model.
    """

    batch_size: int = 8
    """Images per mini-batch.  8 fits comfortably in 8 GB VRAM with ResNet34.
    Reduce to 4 for ResNet50 or U-Net++ on smaller GPUs.
    """

    early_stopping_patience: int = 5
    """Stop training if val loss does not improve for this many consecutive epochs.
    Set to ``0`` or a large number to disable early stopping.
    """

    mixed_precision: bool = False
    """Enable automatic mixed precision (AMP) training via ``torch.amp.autocast``.
    Speeds up training 30–50% on compatible GPUs with minimal accuracy loss.
    Disable if you encounter NaN losses or gradient issues.
    """

    freeze_encoder_epochs: int = 0
    """Freeze encoder weights for this many epochs at the start of training, then
    unfreeze for fine-tuning.  Set to 0 to train the full network from epoch 1.
    Do not use for 'DEFAULT' weights since full model is pretrained.
    """

    # -------------------------------------------------------------------------
    # Input image dimensions
    # -------------------------------------------------------------------------

    image_height: int = 256
    """Target image height after resizing.  Severstal originals are 256 px tall,
    so height does not change.
    """

    image_width: int = 512
    """Target image width after resizing.  Severstal originals are 1600 px wide.
    512 is a reasonable trade-off between context and VRAM / speed.
    Other options: 256 (fast, lower context), 768 (slower, more context).
    """

    val_image_size: tuple = (256, 1600)
    """Use full resolution for validation to allow for good usage in hackathon for live video feed.
    """

    # -------------------------------------------------------------------------
    # Dataset paths  (set before training — left empty for safe default init)
    # -------------------------------------------------------------------------

    train_csv_path: str = "data/processed/train.csv"
    """Path to the training split CSV produced by Phase B (data/prepare_data.py).
    Columns: image_id, image_path, binary_mask_path, multilabel_mask_path,
             has_defect, defect_classes.
    """

    val_csv_path: str = "data/processed/val.csv"
    """Path to the validation split CSV."""

    test_csv_path: str = "data/processed/test.csv"
    """Path to the test split CSV (used only in evaluation, not during training)."""

    mask_dir: str = "data/processed/masks_binary"
    """Directory containing binary .npy mask files (one per image).
    Switch to 'data/processed/masks_multilabel' for multi-label training.
    """

    image_dir: str = "severstal-steel-defect-detection/train_images"
    """Directory containing the raw Severstal JPEG images."""

    checkpoint_dir: str = "weights"
    """Directory where model checkpoints are saved.
    Best checkpoint is saved as 'weights/lumainspect_unet.pth'.
    """

    # -------------------------------------------------------------------------
    # Data augmentation
    # -------------------------------------------------------------------------

    augmentation_list: List[str] = field(default_factory=lambda: [
        "RandomCrop",
        "HorizontalFlip",
        "VerticalFlip",
        "ShiftScaleRotate",
        "RandomBrightnessContrast",
        "MotionBlur",
        "GaussNoise",
        "Normalize",
    ])
    """Ordered list of albumentations transform names applied during training.
    Resolved into actual transforms by ``training/transforms.py``.

    Available identifiers:
      Crops: 'RandomCrop'
      Spatial  : 'HorizontalFlip', 'VerticalFlip', 'ShiftScaleRotate'
      Photometric: 'RandomBrightnessContrast', 'GaussNoise', 'MotionBlur'
      Required : 'Normalize'   (always include; uses ImageNet mean/std)

    Val/test augmentation is always: [Normalize] — ignores this list.
    """

    # -------------------------------------------------------------------------
    # Negative sample handling
    # -------------------------------------------------------------------------

    negative_sample_ratio: float = 1.0
    """Fraction of negative (defect-free) images retained in each training epoch.
    The Severstal dataset is ~47% negative; downsampling to 30% of the batch
    improves convergence speed without discarding all negative examples.
    Set to 1.0 to keep all negative images.
    """

    # -------------------------------------------------------------------------
    # Inference / post-processing thresholds
    # -------------------------------------------------------------------------

    binarization_threshold: float = 0.5
    """Sigmoid output threshold for converting probability maps to binary masks.
    Pixels with predicted probability > threshold are classified as defective.
    Tune on the validation set — typical optimal range is 0.3–0.7.
    """

    severity_threshold: float = 5.0
    """Minimum defect severity percentage that triggers an agent action (ticket
    generation + pop-up).  Defect areas below this are logged but no ticket
    is created.  Blueprint suggests 5%; tune based on demo pacing requirements.
    """

    # -------------------------------------------------------------------------
    # Miscellaneous
    # -------------------------------------------------------------------------

    num_workers: int = 4
    """Number of DataLoader worker processes for parallel data loading.
    Reduce to 0 if you encounter issues on Windows (known multiprocessing quirk).
    """

    pin_memory: bool = True
    """Pin DataLoader output tensors to page-locked memory for faster GPU transfer.
    Set to False when training on CPU only.
    """

    seed: int = 42
    """Random seed for reproducibility across numpy, random, and torch."""

    log_dir: str = "training/logs"
    """Directory where per-epoch training logs (CSV + stdout) are saved."""

    # -------------------------------------------------------------------------
    # __repr__
    # -------------------------------------------------------------------------

    def __repr__(self) -> str:
        """Render a human-readable summary of all configuration settings."""
        lines = ["TrainingConfig("]

        sections = {
            "Architecture": [
                ("encoder_name", self.encoder_name),
                ("decoder_type", self.decoder_type),
                ("in_channels", self.in_channels),
                ("num_classes", self.num_classes),
                ("weights", self.weights),
            ],
            "Loss": [
                ("loss_fn", self.loss_fn),
                ("dice_weight", self.dice_weight),
            ],
            "Optimizer": [
                ("optimizer", self.optimizer),
                ("lr", self.lr),
                ("weight_decay", self.weight_decay),
            ],
            "Scheduler": [
                ("scheduler", self.scheduler),
                ("scheduler_eta_min", self.scheduler_eta_min),
                ("scheduler_patience", self.scheduler_patience),
                ("scheduler_factor", self.scheduler_factor),
            ],
            "Training Loop": [
                ("epochs", self.epochs),
                ("batch_size", self.batch_size),
                ("early_stopping_patience", self.early_stopping_patience),
                ("mixed_precision", self.mixed_precision),
                ("freeze_encoder_epochs", self.freeze_encoder_epochs),
                ("seed", self.seed),
            ],
            "Input Size": [
                ("image_height", self.image_height),
                ("image_width", self.image_width),
                ("val_image_size", self.val_image_size)
            ],
            "Paths": [
                ("train_csv_path", self.train_csv_path),
                ("val_csv_path", self.val_csv_path),
                ("test_csv_path", self.test_csv_path),
                ("mask_dir", self.mask_dir),
                ("image_dir", self.image_dir),
                ("checkpoint_dir", self.checkpoint_dir),
                ("log_dir", self.log_dir),
            ],
            "Augmentation": [
                ("augmentation_list", self.augmentation_list),
            ],
            "Data Sampling": [
                ("negative_sample_ratio", self.negative_sample_ratio),
                ("num_workers", self.num_workers),
                ("pin_memory", self.pin_memory),
            ],
            "Thresholds": [
                ("binarization_threshold", self.binarization_threshold),
                ("severity_threshold", self.severity_threshold),
            ],
        }

        for section, fields in sections.items():
            lines.append(f"\n  # --- {section} ---")
            for key, val in fields:
                lines.append(f"  {key} = {val!r}")

        lines.append(")")
        return "\n".join(lines)
