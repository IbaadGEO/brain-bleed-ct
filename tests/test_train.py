import numpy as np
import pandas as pd
import torch

from bleedct.data import SUBTYPES
from bleedct.dataset import SliceDataset, build_index
from bleedct.model import build_model
from bleedct.train import TrainConfig, train


def make_subset(root, n_patients=4, per=3, missing=0):
    """Synthetic prepared subset: slices/<study>/<image>.npy, labels and metadata."""
    rng = np.random.default_rng(0)
    labels, meta = [], []
    for p in range(n_patients):
        for s in range(per):
            image, study = f"ID_{p}_{s}", f"ST_{p}"
            d = root / "slices" / study
            d.mkdir(parents=True, exist_ok=True)
            if len(labels) >= missing:
                np.save(d / f"{image}.npy", rng.integers(-1024, 200, (256, 256)).astype(np.int16))
            labels.append({"image": image, **{t: int(rng.random() < 0.3) for t in SUBTYPES}})
            meta.append({"image": image, "patient": f"PAT_{p}", "study": study, "z": float(s)})
    labels = pd.DataFrame(labels).set_index("image")
    meta = pd.DataFrame(meta)
    labels.to_csv(root / "labels.csv")
    meta.to_csv(root / "metadata.csv", index=False)
    return labels, meta


def test_index_drops_missing(tmp_path):
    labels, meta = make_subset(tmp_path, n_patients=1, per=3, missing=1)
    index = build_index(tmp_path, labels, meta)
    assert len(index) == 2
    assert {"image", "study", "patient", "path", *SUBTYPES} <= set(index.columns)


def test_dataset_item(tmp_path):
    labels, meta = make_subset(tmp_path, n_patients=1, per=2)
    ds = SliceDataset(build_index(tmp_path, labels, meta), mode="three", augment=True)
    x, y = ds[0]
    assert x.shape == (3, 256, 256) and y.shape == (6,)
    assert float(x.min()) >= 0.0 and float(x.max()) <= 1.0


def test_model_outputs_six():
    model = build_model(pretrained=False).eval()
    with torch.no_grad():
        assert model(torch.zeros(2, 3, 256, 256)).shape == (2, 6)


def test_train_smoke(tmp_path):
    data = tmp_path / "data"
    labels, meta = make_subset(data, n_patients=4, per=3)
    images = list(labels.index)
    split = {"train": images[:6], "val": images[6:9], "test": images[9:]}
    cfg = TrainConfig(data_dir=data, mode="brain", seed=0, epochs=1, batch_size=4,
                      out_dir=tmp_path / "run", device="cpu", pretrained=False, workers=0)
    ckpt = train(cfg, split)
    assert ckpt.exists()
    state = torch.load(ckpt, map_location="cpu")
    assert np.isfinite(state["val_log_loss"])
