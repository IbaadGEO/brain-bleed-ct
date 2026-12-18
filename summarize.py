"""Turn the runs' test predictions into results.md and three charts.

Usage: python summarize.py runs/<date>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from bleedct import plots
from bleedct.data import SUBTYPES
from bleedct.metrics import patient_bootstrap, per_output, prevalence_baseline, weighted_log_loss


def _load(run_dir: Path):
    runs = {}
    for f in sorted(run_dir.glob("*_s*/test_preds.npz")):
        mode, seed = f.parent.name.rsplit("_s", 1)
        z = np.load(f, allow_pickle=False)
        runs.setdefault(mode, {})[int(seed)] = {k: z[k] for k in ("images", "y", "p", "patients")}
    return runs


def _fmt(m, s, digits=3):
    return "n/a" if np.isnan(m) else f"{m:.{digits}f} ± {s:.{digits}f}"


def summarize(run_dir, n_boot: int = 1000):
    run_dir = Path(run_dir)
    runs = _load(run_dir)
    counts = json.loads((run_dir / "class_counts.json").read_text())
    prev = json.loads((run_dir / "train_prevalence.json").read_text())
    lines = ["# Results", "", "## Slices per split", "",
             "| split | patients | slices | " + " | ".join(SUBTYPES) + " |",
             "|---" * (3 + len(SUBTYPES)) + "|"]
    for s in ("train", "val", "test"):
        c = counts[s]
        lines.append(f"| {s} | {c['patients']} | {c['slices']} | " + " | ".join(str(c[t]) for t in SUBTYPES) + " |")

    chart, roc_data, calib = {}, {}, {}
    for mode, seeds in runs.items():
        tables = {seed: per_output(r["y"], r["p"]) for seed, r in seeds.items()}
        auc = pd.DataFrame({s: t["auc"] for s, t in tables.items()})
        ll = pd.DataFrame({s: t["log_loss"] for s, t in tables.items()})
        wll = [weighted_log_loss(r["y"], r["p"]) for r in seeds.values()]
        # intervals come from the median seed (lower middle for an even count), so they don't flatter the best run
        mean_auc = auc.mean(axis=0)
        median_seed = mean_auc.sort_values().index[(len(mean_auc) - 1) // 2]
        r = seeds[median_seed]
        ci = patient_bootstrap(r["y"], r["p"], r["patients"], n=n_boot, seed=0)
        base = prevalence_baseline(np.array([[prev[t] for t in SUBTYPES]]), r["y"])
        lines += ["", f"## {plots.LABELS.get(mode, mode)} ({len(seeds)} seeds)", "",
                  "| output | test positives | AUC mean ± sd | AUC 95% CI | log loss mean ± sd | log loss 95% CI | baseline log loss |",
                  "|---|---|---|---|---|---|---|"]
        for t in SUBTYPES:
            lines.append(f"| {t} | {tables[median_seed].loc[t, 'n_pos']} | {_fmt(auc.loc[t].mean(), auc.loc[t].std())} | "
                         f"{ci.loc[t, 'auc_lo']:.3f}–{ci.loc[t, 'auc_hi']:.3f} | {_fmt(ll.loc[t].mean(), ll.loc[t].std(), 4)} | "
                         f"{ci.loc[t, 'll_lo']:.4f}–{ci.loc[t, 'll_hi']:.4f} | {base[t]:.4f} |")
        lines += ["", f"Weighted log loss (any counts double): {_fmt(np.mean(wll), np.std(wll, ddof=1), 4)}. "
                  f"Intervals: patient bootstrap ({n_boot} draws) on seed {median_seed}, the median seed by mean AUC."]
        chart[mode] = pd.DataFrame({"auc_mean": auc.mean(axis=1), "auc_lo": ci["auc_lo"], "auc_hi": ci["auc_hi"]})
        roc_data[mode] = r
        calib[mode] = (r["y"][:, 0], r["p"][:, 0])

    (run_dir / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    plots.auc_by_subtype(chart, run_dir / "auc_by_subtype.png")
    mode = "three" if "three" in roc_data else next(iter(roc_data))
    plots.roc_curves(roc_data[mode]["y"], roc_data[mode]["p"], run_dir / "roc_three.png", plots.LABELS.get(mode, mode))
    plots.calibration_any(calib, run_dir / "calibration_any.png")


if __name__ == "__main__":
    summarize(sys.argv[1])
