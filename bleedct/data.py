"""Labels, Hounsfield units, contrast windows and the patient split."""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

SUBTYPES = ["any", "epidural", "intraparenchymal", "intraventricular", "subarachnoid", "subdural"]
WINDOWS = {"brain": (40, 80), "blood": (80, 200), "soft": (40, 380)}  # (level, width) in HU
HU_MIN, HU_MAX = -1024, 3071


def pivot_labels(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (image, subtype) -> one row per image with the 6 subtype columns."""
    parts = df["ID"].str.rsplit("_", n=1, expand=True)
    long = pd.DataFrame({"image": parts[0], "subtype": parts[1], "Label": df["Label"]})
    # the label file repeats some rows; pivot refuses duplicate (image, subtype) pairs
    long = long.drop_duplicates(["image", "subtype"])
    wide = long.pivot(index="image", columns="subtype", values="Label")[SUBTYPES]
    wide.columns.name = None
    return wide.astype(np.int8)


def to_hu(pixels: np.ndarray, slope: float, intercept: float) -> np.ndarray:
    hu = pixels.astype(np.float32) * float(slope) + float(intercept)
    return np.clip(hu, HU_MIN, HU_MAX)


def window(hu: np.ndarray, level: float, width: float) -> np.ndarray:
    lo, hi = level - width / 2, level + width / 2
    return ((np.clip(hu, lo, hi) - lo) / (hi - lo)).astype(np.float32)


def make_input(hu: np.ndarray, mode: str) -> np.ndarray:
    """(3, H, W) network input: three different windows, or the brain window three times."""
    if mode == "three":
        return np.stack([window(hu, *WINDOWS[w]) for w in ("brain", "blood", "soft")])
    if mode == "brain":
        return np.repeat(window(hu, *WINDOWS["brain"])[None], 3, axis=0)
    raise ValueError(f"unknown mode {mode!r}")


def patient_split(images: pd.Series, patients: pd.Series, seed: int = 0) -> dict[str, list[str]]:
    """70/15/15 train/val/test by patient, so no patient appears in two splits."""
    images, patients = np.asarray(images), np.asarray(patients)
    rest_idx, test_val_idx = next(GroupShuffleSplit(test_size=0.30, random_state=seed)
                                  .split(images, groups=patients))
    val_rel, test_rel = next(GroupShuffleSplit(test_size=0.50, random_state=seed)
                             .split(test_val_idx, groups=patients[test_val_idx]))
    split = {"train": images[rest_idx].tolist(),
             "val": images[test_val_idx[val_rel]].tolist(),
             "test": images[test_val_idx[test_rel]].tolist()}
    owner = dict(zip(images, patients))
    sets = [{owner[i] for i in split[k]} for k in ("train", "val", "test")]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]), "patient in two splits"
    return split
