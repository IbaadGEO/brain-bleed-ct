"""Index of prepared slices and the PyTorch dataset that windows them."""
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2

from bleedct.data import SUBTYPES, make_input

log = logging.getLogger(__name__)


def build_index(data_dir: Path, labels: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """One row per slice that exists on disk, with its study, patient, file path and 6 labels."""
    df = meta[["image", "patient", "study"]].merge(labels[SUBTYPES], left_on="image", right_index=True)
    df["path"] = [Path(data_dir) / "slices" / s / f"{i}.npy" for s, i in zip(df["study"], df["image"])]
    exists = df["path"].map(Path.exists)
    if (~exists).any():
        log.warning("dropped %d label rows with no slice file", int((~exists).sum()))
    return df[exists].reset_index(drop=True)


class SliceDataset(Dataset):
    def __init__(self, index: pd.DataFrame, mode: str, augment: bool):
        self.paths = index["path"].tolist()
        self.y = torch.tensor(index[SUBTYPES].to_numpy(), dtype=torch.float32)
        self.mode = mode
        self.aug = v2.Compose([v2.RandomHorizontalFlip(0.5),
                               v2.RandomAffine(degrees=10, translate=(0.05, 0.05))]) if augment else None

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        x = torch.from_numpy(make_input(np.load(self.paths[i]).astype(np.float32), self.mode))
        if self.aug is not None:
            x = self.aug(x)
        return x, self.y[i]
