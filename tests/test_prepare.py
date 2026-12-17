import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from bleedct import data as pkg
from conftest import write_dicom

_spec = importlib.util.spec_from_file_location(
    "prepare_subset", Path(__file__).parents[1] / "kaggle" / "prepare_subset.py")
prep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prep)


def _competition(tmp_path, n_patients=3, shape=(512, 512)):
    comp = tmp_path / "comp"
    (comp / "stage_2_train").mkdir(parents=True)
    rows = []
    for p in range(n_patients):
        for s in range(2):
            image = f"ID_{p}{s}"
            write_dicom(comp / "stage_2_train" / f"{image}.dcm", f"PAT_{p}", f"1.2.826.0.1.{p}", s, shape)
            rows += [{"ID": f"{image}_{t}", "Label": int(t == "any" and p == 0)} for t in pkg.SUBTYPES]
    rows.append({"ID": "ID_00_any", "Label": 1})  # duplicate row
    pd.DataFrame(rows).to_csv(comp / "stage_2_train.csv", index=False)
    return comp


def test_prepare_end_to_end(tmp_path):
    comp = _competition(tmp_path)
    out = tmp_path / "out"
    prep.main(comp, out, n_patients=2, seed=0)
    files = sorted((out / "slices").rglob("*.npy"))
    assert len(files) == 4
    arr = np.load(files[0])
    assert arr.shape == (256, 256) and arr.dtype == np.int16
    assert arr[0, 0] == 40  # raw 1064 + intercept -1024
    labels = pd.read_csv(out / "labels.csv", index_col=0)
    assert len(labels) == 4 and list(labels.columns) == pkg.SUBTYPES
    meta = pd.read_csv(out / "metadata.csv")
    assert {"image", "patient", "study", "z"} <= set(meta.columns)


def test_prepare_any_shape(tmp_path):
    comp = _competition(tmp_path, n_patients=1, shape=(630, 630))
    out = tmp_path / "out"
    prep.main(comp, out, n_patients=1, seed=0)
    assert np.load(next((out / "slices").rglob("*.npy"))).shape == (256, 256)


def test_prepare_skips_corrupt(tmp_path):
    comp = _competition(tmp_path, n_patients=2)
    (comp / "stage_2_train" / "ID_broken.dcm").write_bytes(b"")
    meta, skipped = prep.read_headers(comp / "stage_2_train")
    assert skipped == 1 and len(meta) == 4


def test_copies_match_package():
    rows = [{"ID": f"ID_a_{t}", "Label": i % 2} for i, t in enumerate(pkg.SUBTYPES)]
    rows.append({"ID": "ID_a_any", "Label": 0})
    df = pd.DataFrame(rows)
    pd.testing.assert_frame_equal(prep.pivot_labels(df), pkg.pivot_labels(df))
    x = np.array([-3000, 0, 1000, 9000])
    assert np.array_equal(prep.to_hu(x, 1.0, -1024.0), pkg.to_hu(x, 1.0, -1024.0))


def test_fix_pixel_repr_unwraps():
    px = np.array([0, 24, 3096, 3200], dtype=np.uint16)  # wrapped air and soft tissue, intercept 0
    fixed, intercept = prep.fix_pixel_repr(px, 0, 0.0)
    assert intercept == -1000.0
    assert fixed.tolist() == [1000, 1024, 0, 104]
    same, i2 = prep.fix_pixel_repr(px, 1, -1024.0)
    assert i2 == -1024.0 and same is px


def test_find_data_searches_nested_mounts(tmp_path):
    nested = tmp_path / "competitions" / "rsna" / "rsna-inner"
    nested.mkdir(parents=True)
    (nested / "stage_2_train.csv").write_text("ID,Label\n")
    assert prep.find_data(tmp_path) == nested
    assert prep.find_data(tmp_path / "competitions" / "rsna" / "rsna-inner" / "missing") is None


def test_threaded_paths_match_serial(tmp_path, capsys):
    comp = _competition(tmp_path, n_patients=3)
    serial, _ = prep.read_headers(comp / "stage_2_train", workers=1)
    threaded, _ = prep.read_headers(comp / "stage_2_train", workers=4, progress_every=2)
    pd.testing.assert_frame_equal(serial, threaded)
    assert "headers 2/" in capsys.readouterr().out
    out = tmp_path / "out"
    prep.main(comp, out, n_patients=2, seed=0, workers=4)
    assert len(list((out / "slices").rglob("*.npy"))) == 4
