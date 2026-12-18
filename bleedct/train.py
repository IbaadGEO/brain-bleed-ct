"""Train one model (one input mode, one seed) and keep the epoch with the best validation log loss."""
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from bleedct.data import SUBTYPES
from bleedct.dataset import SliceDataset, build_index
from bleedct.model import build_model


@dataclass
class TrainConfig:
    data_dir: Path
    mode: str
    seed: int
    out_dir: Path
    epochs: int = 6
    batch_size: int = 48
    lr: float = 3e-4
    device: str = "cuda"
    pretrained: bool = True
    workers: int = 4


def load_index(data_dir: Path) -> pd.DataFrame:
    labels = pd.read_csv(Path(data_dir) / "labels.csv", index_col=0)
    meta = pd.read_csv(Path(data_dir) / "metadata.csv")
    return build_index(data_dir, labels, meta)


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def predict(model, index: pd.DataFrame, mode: str, device: str, batch_size: int = 64, workers: int = 0) -> np.ndarray:
    loader = DataLoader(SliceDataset(index, mode, augment=False), batch_size=batch_size,
                        num_workers=workers, persistent_workers=workers > 0)
    model.eval()
    out = []
    with torch.no_grad(), torch.autocast(device_type=device.split(":")[0], enabled=device.startswith("cuda")):
        for x, _ in loader:
            out.append(torch.sigmoid(model(x.to(device)).float()).cpu().numpy())
    return np.concatenate(out)


def mean_log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def train(cfg: TrainConfig, split: dict[str, list[str]]) -> Path:
    seed_everything(cfg.seed)
    index = load_index(cfg.data_dir).set_index("image")
    tr, va = index.loc[index.index.intersection(split["train"])].reset_index(), \
        index.loc[index.index.intersection(split["val"])].reset_index()
    loader = DataLoader(SliceDataset(tr, cfg.mode, augment=True), batch_size=cfg.batch_size, shuffle=True,
                        num_workers=cfg.workers, persistent_workers=cfg.workers > 0, drop_last=len(tr) > cfg.batch_size,
                        generator=torch.Generator().manual_seed(cfg.seed))
    model = build_model(cfg.pretrained).to(cfg.device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg.lr, total_steps=cfg.epochs * len(loader))
    loss_fn = torch.nn.BCEWithLogitsLoss()
    cuda = cfg.device.startswith("cuda")
    scaler = torch.amp.GradScaler(enabled=cuda)
    ckpt = Path(cfg.out_dir) / "checkpoints" / "best.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    y_val = va[SUBTYPES].to_numpy()
    best = np.inf
    progress, t0, total = Path(cfg.out_dir) / "progress.json", time.time(), cfg.epochs * len(loader)
    for epoch in range(cfg.epochs):
        model.train()
        for i, (x, y) in enumerate(loader, 1):
            if i % 50 == 0:  # read by progress.py
                progress.write_text(json.dumps({"run": Path(cfg.out_dir).name, "epoch": epoch + 1, "epochs": cfg.epochs,
                                                "step": epoch * len(loader) + i, "total": total, "started": t0}))
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=cfg.device.split(":")[0], enabled=cuda):
                loss = loss_fn(model(x.to(cfg.device)), y.to(cfg.device))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        val = mean_log_loss(y_val, predict(model, va, cfg.mode, cfg.device, workers=cfg.workers))
        print(f"{cfg.mode} seed {cfg.seed} epoch {epoch + 1}/{cfg.epochs}: train loss {loss.item():.4f}, val log loss {val:.4f}", flush=True)
        if val < best:
            best = val
            torch.save({"model": model.state_dict(), "val_log_loss": val, "epoch": epoch + 1,
                        "mode": cfg.mode, "seed": cfg.seed}, ckpt)
    return ckpt



