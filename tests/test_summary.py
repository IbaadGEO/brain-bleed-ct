import json

import numpy as np

from bleedct.data import SUBTYPES
from summarize import summarize


def test_summarize_synthetic(tmp_path):
    rng = np.random.default_rng(0)
    n = 60
    images = np.array([f"img{i}" for i in range(n)])
    patients = np.repeat([f"P{i}" for i in range(20)], 3)
    y = (rng.random((n, 6)) < 0.3).astype(int)
    y[:3, :] = 1  # every subtype has positives
    for mode in ("three", "brain"):
        for seed in (0, 1, 2):
            d = tmp_path / f"{mode}_s{seed}"
            d.mkdir()
            p = np.clip(y * 0.5 + rng.random((n, 6)) * 0.5, 0, 1)
            np.savez(d / "test_preds.npz", images=images, y=y, p=p, patients=patients)
    counts = {s: {t: 5 for t in SUBTYPES} | {"slices": 50, "patients": 10} for s in ("train", "val", "test")}
    (tmp_path / "class_counts.json").write_text(json.dumps(counts))
    (tmp_path / "train_prevalence.json").write_text(json.dumps({t: 0.1 for t in SUBTYPES}))
    summarize(tmp_path, n_boot=50)
    text = (tmp_path / "results.md").read_text(encoding="utf-8")
    assert all(t in text for t in SUBTYPES) and "± " in text
    for png in ("auc_by_subtype.png", "roc_three.png", "calibration_any.png"):
        assert (tmp_path / png).stat().st_size > 0


def test_roc_gives_each_output_its_own_colour(tmp_path, monkeypatch):
    from bleedct import plots
    figs = []
    monkeypatch.setattr(plots.plt, "close", figs.append)
    rng = np.random.default_rng(0)
    y = (rng.random((40, 6)) < 0.5).astype(int)
    plots.roc_curves(y, rng.random((40, 6)), tmp_path / "roc.png", "t")
    colours = [line.get_color() for line in figs[0].axes[0].lines[:6]]
    assert len(set(colours)) == 6
