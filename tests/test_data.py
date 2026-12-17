import numpy as np
import pandas as pd

from bleedct.data import SUBTYPES, make_input, pivot_labels, to_hu, window


def _label_rows(image, values):
    return [{"ID": f"{image}_{s}", "Label": v} for s, v in zip(SUBTYPES, values)]


def test_pivot_drops_duplicates():
    rows = _label_rows("ID_a", [1, 0, 1, 0, 0, 0])
    rows.append({"ID": "ID_a_any", "Label": 1})  # duplicate row as in the real file
    out = pivot_labels(pd.DataFrame(rows))
    assert list(out.columns) == SUBTYPES
    assert out.shape == (1, 6)
    assert out.loc["ID_a", "intraparenchymal"] == 1


def test_to_hu():
    assert to_hu(np.array([1000]), 1.0, -1024.0).tolist() == [-24.0]


def test_to_hu_clips():
    assert to_hu(np.array([-2000, 9000]), 1, -1024).tolist() == [-1024.0, 3071.0]


def test_window_bounds():
    assert np.allclose(window(np.array([0.0, 40.0, 80.0]), 40, 80), [0.0, 0.5, 1.0])


def test_make_input_modes():
    hu = np.linspace(-100, 300, 64, dtype=np.float32).reshape(8, 8)
    three, brain = make_input(hu, "three"), make_input(hu, "brain")
    assert three.shape == brain.shape == (3, 8, 8)
    assert np.array_equal(brain[0], brain[1]) and np.array_equal(brain[0], brain[2])
    assert np.allclose(three[1], window(hu, 80, 200))


from bleedct.data import patient_split  # noqa: E402


def _toy_ids(n_patients=100, per=5):
    images = pd.Series([f"img_{p}_{i}" for p in range(n_patients) for i in range(per)])
    patients = pd.Series([f"pat_{p}" for p in range(n_patients) for _ in range(per)])
    return images, patients


def test_split_no_overlap():
    images, patients = _toy_ids()
    split = patient_split(images, patients)
    owner = dict(zip(images, patients))
    pats = {k: {owner[i] for i in v} for k, v in split.items()}
    assert not (pats["train"] & pats["val"] or pats["train"] & pats["test"] or pats["val"] & pats["test"])
    assert sorted(split["train"] + split["val"] + split["test"]) == sorted(images)


def test_split_proportions():
    images, patients = _toy_ids()
    split = patient_split(images, patients)
    assert 65 <= len(split["train"]) // 5 <= 75


def test_split_deterministic():
    images, patients = _toy_ids()
    assert patient_split(images, patients, seed=3) == patient_split(images, patients, seed=3)
