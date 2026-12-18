"""Results charts. None of them shows a scan."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from bleedct.data import SUBTYPES  # noqa: E402

STYLE = Path(__file__).parents[1] / "observatory.mplstyle"
LABELS = {"three": "Three windows", "brain": "Brain window only"}
# one colour per output; the style cycle has only four
COLOURS = dict(zip(SUBTYPES, ["#e8e4da", "#cc79a7", "#56b4e9", "#56c7b8", "#f2c94c", "#d55e00"]))


def _style():
    plt.style.use(STYLE if STYLE.exists() else "default")


def auc_by_subtype(results: dict, out: Path):
    """results[mode] = DataFrame with auc_mean, auc_lo, auc_hi indexed by subtype."""
    _style()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(len(SUBTYPES))
    for j, (mode, df) in enumerate(results.items()):
        mean = df["auc_mean"].to_numpy()
        err = np.vstack([mean - df["auc_lo"].to_numpy(), df["auc_hi"].to_numpy() - mean])
        ax.bar(x + (j - 0.5) * 0.38, mean, 0.36, yerr=np.nan_to_num(np.clip(err, 0, None)), capsize=3,
               label=LABELS.get(mode, mode))
    ax.set_xticks(x, [s.replace("intra", "intra-\n") for s in SUBTYPES], fontsize=8)
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("AUC on test patients")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def roc_curves(y: np.ndarray, p: np.ndarray, out: Path, title: str):
    _style()
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    for k, name in enumerate(SUBTYPES):
        if 0 < y[:, k].sum() < len(y):
            fpr, tpr, _ = roc_curve(y[:, k], p[:, k])
            ax.plot(fpr, tpr, label=name, color=COLOURS[name])
    ax.plot([0, 1], [0, 1], ls=":", c="0.5")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def calibration_any(preds: dict, out: Path, bins: int = 10):
    """preds[mode] = (y_any, p_any). Mean predicted probability against the observed rate per bin."""
    _style()
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    edges = np.linspace(0, 1, bins + 1)
    for mode, (y, p) in preds.items():
        b = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
        keep = [i for i in range(bins) if (b == i).any()]
        ax.plot([p[b == i].mean() for i in keep], [y[b == i].mean() for i in keep], marker="o", ms=3,
                label=LABELS.get(mode, mode))
    ax.plot([0, 1], [0, 1], ls=":", c="0.5")
    ax.set_xlabel("Predicted probability of any bleed")
    ax.set_ylabel("Observed rate")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
