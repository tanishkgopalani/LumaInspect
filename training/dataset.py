# C1 · PyTorch Dataset class

import numpy as np
from torch.utils.data import Dataset
from PIL import Image
import pandas as pd

from transforms import get_transform


class SteelDefectDataset(Dataset):
    """Severstal steel-defect segmentation dataset.

    Parameters
    ----------
    split : str
        Path to a CSV produced by Phase B. Used both for loading image/mask
        paths and to infer the split name (``"train"`` / ``"val"`` / ``"test"``)
        consumed by ``get_transform``.
    cfg : TrainingConfig
        Full training configuration — forwarded to ``get_transform`` so the
        augmentation pipeline is config-driven. ``cfg.num_classes`` selects
        the mask column (binary vs. multi-label).
    """

    def __init__(self, split, cfg):
        super().__init__()
        data = pd.read_csv(split)
        self.image_paths = list(data['image_path'])
        mask_column = 'binary_mask_path' if cfg.num_classes == 1 else 'multilabel_mask_path'
        self.mask_paths = list(data[mask_column])
        self.transform = get_transform(split, cfg)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image, mask = self.image_paths[idx], self.mask_paths[idx]
        image = np.array(Image.open(image))
        mask = np.load(mask)
        if mask.ndim == 3:
            mask = mask.transpose(1, 2, 0)
        augmented = self.transform(image=image, mask=mask)
        return augmented['image'], augmented['mask'].float()
