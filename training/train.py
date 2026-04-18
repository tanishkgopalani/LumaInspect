# C3 · Training loop

from __future__ import annotations

import copy
import csv
import os
import random
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    ReduceLROnPlateau,
    OneCycleLR,
)
from tqdm import tqdm

from config import TrainingConfig
from dataset import SteelDefectDataset as dataset
from evaluate import evaluate_epoch, evaluate


# ======================================================================
# Losses
# ======================================================================

class DiceLoss(nn.Module):
    """Soft Dice loss (1 - soft Dice coefficient)."""

    def __init__(self, epsilon: float = 1e-6):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        targets = targets.float()

        dims = (0, 2, 3)
        intersection = torch.sum(probs * targets, dim=dims)
        sums = torch.sum(probs + targets, dim=dims)

        dice = (2.0 * intersection + self.epsilon) / (sums + self.epsilon)
        return 1.0 - dice.mean()


class DiceBCELoss(nn.Module):
    """Weighted combination of DiceLoss and BCEWithLogitsLoss."""

    def __init__(self, dice_weight: float = 0.5):
        super().__init__()
        self.dice_weight = float(dice_weight)
        self.bce_weight = 1.0 - self.dice_weight
        self.dice = DiceLoss()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.dice_weight * self.dice(logits, targets) + self.bce_weight * self.bce(logits, targets.float())


class FocalLoss(nn.Module):
    """Standard focal loss with sigmoid inputs (alpha=0.25, gamma=2)."""

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.float()
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        focal_weight = alpha_t * ((1.0 - p_t) ** self.gamma)
        return (focal_weight * bce).mean()


# ======================================================================
# Factory functions
# ======================================================================

def _replace_classifier_head(model: nn.Module, decoder_type: str, num_classes: int) -> nn.Module:
    """Replace the last conv of the segmentation head so the model outputs
    ``num_classes`` channels (torchvision defaults to 21 for COCO).

    Also replaces the auxiliary classifier head if present.
    """
    if decoder_type == "DeepLabV3":
        in_ch = model.classifier[-1].in_channels
        model.classifier[-1] = nn.Conv2d(in_ch, num_classes, kernel_size=1)
        if getattr(model, "aux_classifier", None) is not None:
            aux_in = model.aux_classifier[-1].in_channels
            model.aux_classifier[-1] = nn.Conv2d(aux_in, num_classes, kernel_size=1)

    elif decoder_type == "FCN":
        in_ch = model.classifier[-1].in_channels
        model.classifier[-1] = nn.Conv2d(in_ch, num_classes, kernel_size=1)
        if getattr(model, "aux_classifier", None) is not None:
            aux_in = model.aux_classifier[-1].in_channels
            model.aux_classifier[-1] = nn.Conv2d(aux_in, num_classes, kernel_size=1)

    elif decoder_type == "LRASPP":
        # LRASPP has `low_classifier` and `high_classifier` convs that are summed.
        low_in = model.classifier.low_classifier.in_channels
        high_in = model.classifier.high_classifier.in_channels
        model.classifier.low_classifier = nn.Conv2d(low_in, num_classes, kernel_size=1)
        model.classifier.high_classifier = nn.Conv2d(high_in, num_classes, kernel_size=1)

    else:
        raise ValueError(f"Unknown decoder_type for head replacement: {decoder_type!r}")

    return model


def _resolve_weights(weights: Optional[str]):
    """Translate a user-friendly string into the torchvision `weights=` arg.

    Accepts: "default", "DEFAULT", "none", None, or "" — returns either the
    literal string ``"DEFAULT"`` (torchvision understands this) or ``None``.
    """
    if weights is None:
        return None
    w = str(weights).strip()
    if w == "" or w.lower() == "none":
        return None
    if w.lower() == "default":
        return "DEFAULT"
    return w  # pass-through for explicit torchvision enum names


def build_model(cfg: TrainingConfig) -> nn.Module:
    """Construct a torchvision segmentation model driven by ``cfg``.

    Loads default pretrained weights (21-class COCO head) then replaces the
    classifier head to output ``cfg.num_classes`` channels.
    """
    key = (cfg.decoder_type, cfg.encoder_name)
    ctor_map = {
        ("DeepLabV3", "mobilenet_v3_large"): torchvision.models.segmentation.deeplabv3_mobilenet_v3_large,
        ("DeepLabV3", "resnet50"): torchvision.models.segmentation.deeplabv3_resnet50,
        ("DeepLabV3", "resnet101"): torchvision.models.segmentation.deeplabv3_resnet101,
        ("FCN", "resnet50"): torchvision.models.segmentation.fcn_resnet50,
        ("FCN", "resnet101"): torchvision.models.segmentation.fcn_resnet101,
        ("LRASPP", "mobilenet_v3_large"): torchvision.models.segmentation.lraspp_mobilenet_v3_large,
    }

    if key not in ctor_map:
        raise ValueError(
            f"Unsupported (decoder_type, encoder_name) combination: {key!r}. "
            f"Valid combos: {list(ctor_map.keys())}"
        )

    ctor = ctor_map[key]
    weights = _resolve_weights(cfg.weights)

    # Load with default head (21 classes) when using pretrained weights,
    # then surgically replace the head to cfg.num_classes.
    model = ctor(weights=weights)
    model = _replace_classifier_head(model, cfg.decoder_type, cfg.num_classes)
    return model


def build_loss(cfg: TrainingConfig):
    """Construct the loss callable selected by ``cfg.loss_fn``."""
    name = cfg.loss_fn.lower()
    if name == "bce":
        return nn.BCEWithLogitsLoss()
    if name == "dice":
        return DiceLoss()
    if name == "dice+bce":
        return DiceBCELoss(dice_weight=cfg.dice_weight)
    if name == "focal":
        return FocalLoss(alpha=0.25, gamma=2.0)

    raise ValueError(
        f"Unknown loss_fn: {cfg.loss_fn!r}. Valid options: 'bce', 'dice', 'dice+bce', 'focal'."
    )


def build_optimizer(cfg: TrainingConfig, model: nn.Module) -> torch.optim.Optimizer:
    """Construct the optimizer selected by ``cfg.optimizer``."""
    name = cfg.optimizer.lower()
    params = [p for p in model.parameters() if p.requires_grad]
    if name == "adamw":
        return torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    if name == "adam":
        return torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    if name == "sgd":
        return torch.optim.SGD(params, lr=cfg.lr, weight_decay=cfg.weight_decay, momentum=0.9)

    raise ValueError(
        f"Unknown optimizer: {cfg.optimizer!r}. Valid options: 'adamw', 'adam', 'sgd'."
    )


def build_scheduler(cfg: TrainingConfig, optimizer: torch.optim.Optimizer, steps_per_epoch: Optional[int] = None):
    """Construct the LR scheduler selected by ``cfg.scheduler``.

    Returns ``None`` for ``cfg.scheduler == "none"`` — callers must handle
    this case by skipping ``.step()``.
    """
    name = cfg.scheduler.lower()
    if name == "cosine":
        return CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=cfg.scheduler_eta_min)
    if name == "plateau":
        return ReduceLROnPlateau(optimizer, patience=cfg.scheduler_patience, factor=cfg.scheduler_factor)
    if name == "onecycle":
        if steps_per_epoch is None:
            raise ValueError("OneCycleLR requires steps_per_epoch (len(train_loader)).")
        return OneCycleLR(optimizer, max_lr=cfg.lr, epochs=cfg.epochs, steps_per_epoch=steps_per_epoch)
    if name == "none":
        return None

    raise ValueError(
        f"Unknown scheduler: {cfg.scheduler!r}. Valid options: 'cosine', 'plateau', 'onecycle', 'none'."
    )


# ======================================================================
# Encoder freeze helpers
# ======================================================================

def _set_encoder_requires_grad(model: nn.Module, requires_grad: bool) -> None:
    """Enable/disable gradients on the encoder backbone (torchvision
    segmentation models expose it as ``model.backbone``)."""
    backbone = getattr(model, "backbone", None)
    if backbone is None:
        return
    for p in backbone.parameters():
        p.requires_grad = requires_grad


# ======================================================================
# Trainer
# ======================================================================

class Trainer:
    """Training orchestrator. Handles AMP, encoder freezing, early stopping,
    and scheduler variants (cosine, plateau, onecycle, none)."""

    def __init__(
        self,
        train_dataset,
        val_dataset,
        model,
        loss_fn,
        optimizer,
        scheduler,
        batch_size,
        num_workers,
        device,
        save_path,
        mixed_precision: bool = False,
        freeze_encoder_epochs: int = 0,
        early_stopping_patience: int = 0,
        scheduler_name: str = "cosine",
        pin_memory: bool = True,
    ):
        persistent = num_workers > 0
        self.train_dataloader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            persistent_workers=persistent,
            pin_memory=pin_memory,
        )
        self.val_dataloader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            persistent_workers=persistent,
            pin_memory=pin_memory,
        )
        self.model = model
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.save_path = save_path
        self.mixed_precision = bool(mixed_precision)
        self.freeze_encoder_epochs = int(freeze_encoder_epochs)
        self.early_stopping_patience = int(early_stopping_patience)
        self.scheduler_name = scheduler_name.lower()

        # AMP machinery (only active on CUDA + mixed_precision).
        amp_enabled = self.mixed_precision and (self.device.type == "cuda")
        self.amp_enabled = amp_enabled
        self.scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

        # Apply initial freeze if requested.
        if self.freeze_encoder_epochs > 0:
            _set_encoder_requires_grad(self.model, requires_grad=False)

    def _scheduler_step(self, val_loss: Optional[float] = None) -> None:
        """Dispatch ``scheduler.step()`` correctly for each scheduler type."""
        if self.scheduler is None:
            return
        if self.scheduler_name == "plateau":
            if val_loss is None:
                return
            self.scheduler.step(val_loss)
        elif self.scheduler_name == "onecycle":
            # OneCycleLR steps per-batch — handled inside the training loop.
            return
        else:
            self.scheduler.step()

    def train(self, num_epochs, resume_epoch=0, resume_path=None):
        if resume_path:
            self.model.load_state_dict(
                torch.load(resume_path, map_location=self.device, weights_only=False)
            )

        # Fast-forward scheduler to `resume_epoch` (only for step-per-epoch variants).
        if self.scheduler is not None and self.scheduler_name not in ("plateau", "onecycle", "none"):
            for _ in range(resume_epoch):
                self.scheduler.step()

        train_losses = []
        val_losses = []
        val_metrics = []
        best_model = None
        best_val_metric = 0.0
        epochs_without_improvement = 0

        for epoch in range(resume_epoch, num_epochs):
            # Encoder unfreeze boundary.
            if self.freeze_encoder_epochs > 0 and epoch == self.freeze_encoder_epochs:
                _set_encoder_requires_grad(self.model, requires_grad=True)

            self.model.train()
            total_loss = 0.0
            loop = tqdm(self.train_dataloader, desc=f"Epoch: {epoch+1}/{num_epochs}")
            for images, masks in loop:
                images = images.to(self.device, non_blocking=True)
                masks = masks.to(self.device, non_blocking=True)

                self.optimizer.zero_grad(set_to_none=True)

                if self.amp_enabled:
                    with torch.amp.autocast(device_type="cuda"):
                        outputs = self.model(images)["out"]
                        loss = self.loss_fn(outputs, masks)
                    self.scaler.scale(loss).backward()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    outputs = self.model(images)["out"]
                    loss = self.loss_fn(outputs, masks)
                    loss.backward()
                    self.optimizer.step()

                # OneCycleLR steps per-batch.
                if self.scheduler is not None and self.scheduler_name == "onecycle":
                    self.scheduler.step()

                loop.set_postfix({"Loss": f"{loss.item():.4f}"})
                total_loss += loss.item()

            total_loss /= max(len(self.train_dataloader), 1)

            val_metric, val_loss = evaluate_epoch(
                self.model, self.val_dataloader, self.loss_fn, epoch, self.device
            )
            val_metric_f = float(val_metric)
            val_loss_f = float(val_loss)

            # Scheduler step (epoch-level variants).
            self._scheduler_step(val_loss=val_loss_f)

            if best_val_metric < val_metric_f:
                best_val_metric = val_metric_f
                best_model = copy.deepcopy(self.model.state_dict())
                os.makedirs(os.path.dirname(self.save_path) or ".", exist_ok=True)
                torch.save(self.model.state_dict(), self.save_path)
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            train_losses.append(total_loss)
            val_losses.append(val_loss_f)
            val_metrics.append(val_metric_f)

            print(
                f"[Epoch {epoch+1}/{num_epochs}] "
                f"train_loss={total_loss:.4f}  val_loss={val_loss_f:.4f}  val_dice={val_metric_f:.4f}  "
                f"best_val_dice={best_val_metric:.4f}"
            )

            if self.early_stopping_patience > 0 and epochs_without_improvement >= self.early_stopping_patience:
                print(
                    f"Early stopping triggered — no improvement for "
                    f"{self.early_stopping_patience} epochs."
                )
                break

        return best_model, train_losses, val_losses, val_metrics


# ======================================================================
# Utilities
# ======================================================================

def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _save_training_log(
    log_dir: str,
    train_losses,
    val_losses,
    val_metrics,
    filename: str = "training_log.csv",
) -> str:
    os.makedirs(log_dir, exist_ok=True)
    path = os.path.join(log_dir, filename)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_loss", "val_dice"])
        for i, (tl, vl, vm) in enumerate(zip(train_losses, val_losses, val_metrics), start=1):
            writer.writerow([i, f"{tl:.6f}", f"{vl:.6f}", f"{vm:.6f}"])
    return path


# ======================================================================
# main()
# ======================================================================

def main(cfg: Optional[TrainingConfig] = None) -> None:
    cfg = cfg or TrainingConfig()
    print(cfg)

    _set_seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # --- Datasets ---
    train_dataset = dataset(cfg.train_csv_path, cfg)
    val_dataset = dataset(cfg.val_csv_path, cfg)

    # --- Model / loss / optimizer ---
    model = build_model(cfg).to(device)
    loss_fn = build_loss(cfg)
    optimizer = build_optimizer(cfg, model)

    # --- Scheduler (needs steps_per_epoch for OneCycleLR) ---
    steps_per_epoch = max(1, (len(train_dataset) + cfg.batch_size - 1) // cfg.batch_size)
    scheduler = build_scheduler(cfg, optimizer, steps_per_epoch=steps_per_epoch)

    # --- Checkpoint path ---
    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    save_path = os.path.join(cfg.checkpoint_dir, "lumainspect_best.pth")

    # --- Trainer ---
    trainer = Trainer(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        model=model,
        loss_fn=loss_fn,
        optimizer=optimizer,
        scheduler=scheduler,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        device=device,
        save_path=save_path,
        mixed_precision=cfg.mixed_precision,
        freeze_encoder_epochs=cfg.freeze_encoder_epochs,
        early_stopping_patience=cfg.early_stopping_patience,
        scheduler_name=cfg.scheduler,
        pin_memory=cfg.pin_memory,
    )

    best_model, train_losses, val_losses, val_metrics = trainer.train(cfg.epochs)

    # --- Persist training logs ---
    log_path = _save_training_log(cfg.log_dir, train_losses, val_losses, val_metrics)
    print(f"Training logs written to: {log_path}")

    # --- Final test evaluation ---
    if cfg.test_csv_path and os.path.exists(cfg.test_csv_path):
        print("Running final evaluation on test split...")
        # Load best weights before test evaluation.
        if best_model is not None:
            model.load_state_dict(best_model)
        test_dataset = dataset(cfg.test_csv_path, cfg)
        test_loader = DataLoader(
            test_dataset,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            pin_memory=cfg.pin_memory,
        )
        model.eval()
        test_metrics = evaluate(model, test_loader, cfg.num_classes, device)
        print("Test metrics:")
        for k, v in test_metrics.items():
            try:
                print(f"  {k}: {float(v):.4f}")
            except Exception:
                print(f"  {k}: {v}")
    else:
        print(f"Test CSV not found at {cfg.test_csv_path!r} — skipping test evaluation.")


if __name__ == "__main__":
    main()
