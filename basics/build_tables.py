"""Totals for the public beginner page, from a finished run. No scan pixels and no per-slice rows leave the run.

usage: python basics/build_tables.py runs/2026-12-18
writes basics/threshold_any.csv (bleeds caught and clean slices flagged at each threshold, RSNA test patients)
and basics/calibration_any.csv (how often a bleed was really there, per band of predicted chance, RSNA and CT-ICH).
Seeds are the ones the README intervals come from: three windows seed 0, brain window seed 1.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).parent
SEEDS = {"three windows": "three_s0", "brain window only": "brain_s1"}


def any_bleed(npz: Path):
    z = np.load(npz)
    return z["p"][:, 0], z["y"][:, 0].astype(bool)  # column 0 is "any"


def threshold_table(run: Path) -> pd.DataFrame:
    rows = []
    for name, folder in SEEDS.items():
        p, y = any_bleed(run / folder / "test_preds.npz")
        for t in np.round(np.arange(0.01, 1.0, 0.01), 2):
            rows.append([name, t, int((p[y] >= t).sum()), int(y.sum()), int((p[~y] >= t).sum()), int((~y).sum())])
    return pd.DataFrame(rows, columns=["input", "threshold", "caught", "bleeds", "flagged", "clean"])


def calibration_table(run: Path, bins: int = 10) -> pd.DataFrame:
    rows = []
    edges = np.round(np.linspace(0, 1, bins + 1), 2)
    for source, npz in (("original hospitals", run / "three_s0" / "test_preds.npz"),
                        ("new hospital", run / "ctich" / "three_s0" / "test_preds.npz")):
        p, y = any_bleed(npz)
        b = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
        for i in range(bins):
            m = b == i
            rows.append([source, edges[i], edges[i + 1], int(m.sum()), int(y[m].sum())])
    return pd.DataFrame(rows, columns=["source", "from", "to", "slices", "with_bleed"])


if __name__ == "__main__":
    run = Path(sys.argv[1])
    threshold_table(run).to_csv(OUT / "threshold_any.csv", index=False)
    calibration_table(run).to_csv(OUT / "calibration_any.csv", index=False)
