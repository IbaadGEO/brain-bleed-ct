import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import log_loss

from bleedct.data import SUBTYPES
from bleedct.metrics import patient_bootstrap, per_output, prevalence_baseline, weighted_log_loss


def _toy(n=40, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random((n, 6)) < 0.4).astype(int)
    p = np.clip(y * 0.7 + rng.random((n, 6)) * 0.3, 0, 1)
    return y, p


def test_perfect_auc():
    y, _ = _toy()
    out = per_output(y, y * 0.9 + 0.05)
    assert list(out.index) == SUBTYPES
    assert out["auc"].tolist() == [1.0] * 6


def test_auc_single_class_nan():
    y, p = _toy()
    y[:, 1] = 0
    out = per_output(y, p)
    assert np.isnan(out.loc["epidural", "auc"]) and out.loc["epidural", "n_pos"] == 0
    assert np.isfinite(out.loc["epidural", "log_loss"])


def test_weighted():
    y = np.array([[1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]])
    p = np.full((2, 6), 0.5)
    p[0, 0] = 0.8
    # per element: -log(0.8) for row 0 "any", -log(0.5) everywhere else
    per_row = [(2 * -np.log(0.8) + 5 * -np.log(0.5)) / 7, (2 * -np.log(0.5) + 5 * -np.log(0.5)) / 7]
    assert weighted_log_loss(y, p) == pytest.approx(np.mean(per_row))


def test_baseline_matches_constant():
    y_tr, _ = _toy(seed=1)
    y_te, _ = _toy(seed=2)
    base = prevalence_baseline(y_tr, y_te)
    prev = y_tr[:, 2].mean()
    assert base["intraparenchymal"] == pytest.approx(log_loss(y_te[:, 2], np.full(len(y_te), prev), labels=[0, 1]))


def test_bootstrap_resamples_patients():
    # patient A: 10 negative slices predicted badly; patient B: 1 positive slice predicted well
    y = np.zeros((11, 6), int)
    y[10] = 1
    p = np.full((11, 6), 0.6)
    p[10] = 0.99
    patients = np.array(["A"] * 10 + ["B"])
    ci = patient_bootstrap(y, p, patients, n=200, seed=0)
    # Whole-patient draws are "only B" or "only A" a quarter of the time each, so the interval ends
    # are exactly those values. Resampling single slices would almost never draw 11 copies of B.
    assert ci.loc["any", "ll_lo"] == pytest.approx(-np.log(0.99))
    assert ci.loc["any", "ll_hi"] == pytest.approx(-np.log(0.4))


def test_bootstrap_skips_degenerate():
    y = np.zeros((12, 6), int)
    y[0] = 1
    rng = np.random.default_rng(0)
    p = rng.random((12, 6))
    patients = np.repeat(np.arange(6), 2)
    ci = patient_bootstrap(y, p, patients, n=100, seed=0)
    assert ci.loc["any", "n_skipped"] > 0
    assert np.isfinite(ci.loc["any", "auc_lo"]) and np.isfinite(ci.loc["any", "auc_hi"])
