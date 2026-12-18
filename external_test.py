"""Run every trained model on an external test set prepared like the RSNA subset (e.g. by prepare_ctich.py).

Usage: python external_test.py <run dir> <prepared data dir> <name>
Writes <run dir>/<name>/<mode>_s<seed>/test_preds.npz plus the count files summarize.py needs, so
`python summarize.py <run dir>/<name>` gives the same table and charts as the RSNA test.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

from bleedct.data import SUBTYPES
from bleedct.model import build_model
from bleedct.train import load_index, predict


def main(run_dir, data_dir, name, device="cuda"):
    run_dir, out = Path(run_dir), Path(run_dir) / name
    index = load_index(data_dir)
    y = index[SUBTYPES].to_numpy()
    for ckpt in sorted(run_dir.glob("*_s*/checkpoints/best.pt")):
        state = torch.load(ckpt, map_location=device)
        model = build_model(pretrained=False).to(device)
        model.load_state_dict(state["model"])
        p = predict(model, index, state["mode"], device)
        dst = out / ckpt.parents[1].name / "test_preds.npz"
        dst.parent.mkdir(parents=True, exist_ok=True)
        np.savez(dst, images=index["image"].to_numpy(str), y=y, p=p, patients=index["patient"].to_numpy(str))
        print(f"{ckpt.parents[1].name}: {len(p)} slices", flush=True)
    # baseline uses the training prevalence; the test row of the counts table becomes the external set
    shutil.copy(run_dir / "train_prevalence.json", out / "train_prevalence.json")
    counts = json.loads((run_dir / "class_counts.json").read_text())
    counts["test"] = {"patients": int(index["patient"].nunique()), "slices": len(index),
                      **{t: int(index[t].sum()) for t in SUBTYPES}}
    (out / "class_counts.json").write_text(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:4])
