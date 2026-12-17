"""Per-output log loss and AUC, the prevalence baseline, and confidence intervals that resample patients."""
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from bleedct.data import SUBTYPES

EPS = 1e-7


def _ll(y, p):
    return log_loss(y, np.clip(p, EPS, 1 - EPS), labels=[0, 1])


def _auc(y, p):
    return roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan  # undefined with one class


def per_output(y: np.ndarray, p: np.ndarray) -> pd.DataFrame:
    rows = [{"log_loss": _ll(y[:, k], p[:, k]), "auc": _auc(y[:, k], p[:, k]), "n_pos": int(y[:, k].sum())}
            for k in range(6)]
    return pd.DataFrame(rows, index=SUBTYPES)


def weighted_log_loss(y: np.ndarray, p: np.ndarray, weights=(2, 1, 1, 1, 1, 1)) -> float:
    """The competition's metric: per-slice weighted mean over the 6 outputs ("any" counts double)."""
    p = np.clip(p, EPS, 1 - EPS)
    w = np.asarray(weights, dtype=float)
    per_elem = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    return float(((per_elem * w).sum(1) / w.sum()).mean())


def prevalence_baseline(y_train: np.ndarray, y_test: np.ndarray) -> pd.Series:
    """Log loss of always predicting each output's training prevalence: the bar a model must beat."""
    prev = y_train.mean(0)
    return pd.Series([_ll(y_test[:, k], np.full(len(y_test), prev[k])) for k in range(6)], index=SUBTYPES)


def patient_bootstrap(y, p, patients, n: int = 1000, seed: int = 0) -> pd.DataFrame:
    """95% intervals from resampling whole test patients with replacement."""
    patients = np.asarray(patients)
    groups = [np.flatnonzero(patients == u) for u in np.unique(patients)]
    rng = np.random.default_rng(seed)
    aucs, lls = [[] for _ in range(6)], [[] for _ in range(6)]
    for _ in range(n):
        idx = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        for k in range(6):
            lls[k].append(_ll(y[idx, k], p[idx, k]))
            a = _auc(y[idx, k], p[idx, k])
            if not np.isnan(a):
                aucs[k].append(a)
    rows = []
    for k in range(6):
        a = np.percentile(aucs[k], [2.5, 97.5]) if aucs[k] else (np.nan, np.nan)
        l = np.percentile(lls[k], [2.5, 97.5])
        rows.append({"auc_lo": a[0], "auc_hi": a[1], "ll_lo": l[0], "ll_hi": l[1], "n_skipped": n - len(aucs[k])})
    return pd.DataFrame(rows, index=SUBTYPES)
