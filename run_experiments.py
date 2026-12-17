"""Train 2 input modes x 3 seeds on the same patient split, then score each saved model on the
test patients once.

Usage: python run_experiments.py --data data/subset --out runs/<date>
Finished runs (those with test_preds.npz) are skipped, so an interrupted run can be restarted.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from bleedct.data import SUBTYPES, patient_split
from bleedct.model import build_model
from bleedct.train import TrainConfig, load_index, predict, train


def prepare_split(index, out: Path) -> dict:
    path = out / "splits.json"
    if path.exists():
        return json.loads(path.read_text())
    split = patient_split(index["image"], index["patient"], seed=0)
    path.write_text(json.dumps(split))
    by_image = index.set_index("image")
    counts = {}
    for name, images in split.items():
        part = by_image.loc[images]
        counts[name] = {t: int(part[t].sum()) for t in SUBTYPES} | {
            "slices": len(part), "patients": int(part["patient"].nunique())}
    (out / "class_counts.json").write_text(json.dumps(counts, indent=1))
    prev = by_image.loc[split["train"], SUBTYPES].mean()
    (out / "train_prevalence.json").write_text(json.dumps(prev.to_dict(), indent=1))
    return split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--modes", nargs="+", default=["three", "brain"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    index = load_index(args.data)
    split = prepare_split(index, args.out)
    test = index.set_index("image").loc[split["test"]].reset_index()
    for mode in args.modes:
        for seed in args.seeds:
            run = args.out / f"{mode}_s{seed}"
            if (run / "test_preds.npz").exists():
                print(f"skip {run.name}: already scored")
                continue
            cfg = TrainConfig(data_dir=args.data, mode=mode, seed=seed, out_dir=run, epochs=args.epochs,
                              batch_size=args.batch_size, device=args.device, workers=args.workers)
            ckpt = train(cfg, split)
            model = build_model(pretrained=False).to(args.device)
            model.load_state_dict(torch.load(ckpt, map_location=args.device)["model"])
            p = predict(model, test, mode, args.device, workers=args.workers)  # the one look at test patients
            np.savez(run / "test_preds.npz", images=test["image"].to_numpy(str), y=test[SUBTYPES].to_numpy(),
                     p=p, patients=test["patient"].to_numpy(str))
            print(f"scored {run.name} on {len(test)} test slices", flush=True)


if __name__ == "__main__":
    main()
