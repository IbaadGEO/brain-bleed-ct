"""Build a patient subset of RSNA Intracranial Hemorrhage Detection, inside a Kaggle notebook.

How to run: open a new private notebook on the competition page (the data is attached at
/kaggle/input), paste this file into one cell, and use "Save Version" > "Save & Run All".
Reading every header takes a while; converting the chosen slices is quicker. When it finishes,
download subset.zip from the Output tab and unzip it to data/subset/ in this repo.
The output holds patient scans: keep the notebook and the download private (the data licence
forbids sharing any part of it).
"""
import os
import random
import shutil
import sys
import warnings
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
import torch
import torch.nn.functional as F

SUBTYPES = ["any", "epidural", "intraparenchymal", "intraventricular", "subarachnoid", "subdural"]
HU_MIN, HU_MAX = -1024, 3071
SIZE = 256
KAGGLE_INPUT = Path("/kaggle/input")
KAGGLE_OUT = Path("/kaggle/working")


# These two match bleedct/data.py; tests/test_prepare.py checks they stay identical.
def pivot_labels(df: pd.DataFrame) -> pd.DataFrame:
    parts = df["ID"].str.rsplit("_", n=1, expand=True)
    long = pd.DataFrame({"image": parts[0], "subtype": parts[1], "Label": df["Label"]})
    long = long.drop_duplicates(["image", "subtype"])
    wide = long.pivot(index="image", columns="subtype", values="Label")[SUBTYPES]
    wide.columns.name = None
    return wide.astype(np.int8)


def to_hu(pixels: np.ndarray, slope: float, intercept: float) -> np.ndarray:
    hu = pixels.astype(np.float32) * float(slope) + float(intercept)
    return np.clip(hu, HU_MIN, HU_MAX)


def fix_pixel_repr(pixels: np.ndarray, pixel_repr: int, intercept: float):
    """Some scans store unsigned pixels with an intercept near 0, so air wraps round to bright
    values. Shift and unwrap them onto the usual -1000 intercept (a fix shared widely in the
    competition's public discussion)."""
    if pixel_repr != 0 or intercept < -100:
        return pixels, intercept
    x = pixels.astype(np.int32) + 1000
    x[x >= 4096] -= 4096
    return x, -1000.0


def _header(path: Path):
    try:
        d = pydicom.dcmread(path, stop_before_pixels=True,
                            specific_tags=["PatientID", "StudyInstanceUID", "ImagePositionPatient"])
        return {"image": path.stem, "patient": d.PatientID, "study": d.StudyInstanceUID,
                "z": float(d.ImagePositionPatient[2])}
    except Exception:
        return None


def _run(fn, items, workers: int, label: str, progress_every: int):
    """Map fn over items with threads (file reads are I/O-bound; worker processes forked after
    importing torch can deadlock), printing progress so a slow run is visible."""
    out = []
    with ThreadPoolExecutor(max(1, workers)) as ex:
        for i, r in enumerate(ex.map(fn, items), 1):
            out.append(r)
            if i % progress_every == 0:
                print(f"{label} {i}/{len(items)}", flush=True)
    return out


def read_headers(dcm_dir: Path, workers: int = 1, progress_every: int = 50_000):
    paths = sorted(Path(dcm_dir).glob("*.dcm"))
    print(f"found {len(paths)} scan files", flush=True)
    rows = _run(_header, paths, workers, "headers", progress_every)
    good = [r for r in rows if r is not None]
    return pd.DataFrame(good), len(rows) - len(good)


def find_data(root: Path = KAGGLE_INPUT):
    """Folder holding stage_2_train.csv; Kaggle has mounted competition data at different depths."""
    if not Path(root).is_dir():
        return None
    for pattern in ("stage_2_train.csv", "*/stage_2_train.csv", "*/*/stage_2_train.csv", "*/*/*/stage_2_train.csv"):
        hits = sorted(Path(root).glob(pattern))
        if hits:
            return hits[0].parent
    return None


def pick_patients(meta: pd.DataFrame, n: int, seed: int) -> list[str]:
    patients = sorted(meta["patient"].unique())
    return sorted(random.Random(seed).sample(patients, min(n, len(patients))))


def convert_slice(path: Path) -> np.ndarray:
    d = pydicom.dcmread(path)
    pixels, intercept = fix_pixel_repr(d.pixel_array, int(d.PixelRepresentation), float(d.RescaleIntercept))
    hu = torch.from_numpy(to_hu(pixels, d.RescaleSlope, intercept))[None, None]
    small = F.interpolate(hu, size=(SIZE, SIZE), mode="area")[0, 0].numpy()
    return np.round(small).astype(np.int16)


def _convert(job):
    src, dst = job
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        np.save(dst, convert_slice(src))
        return True
    except Exception:
        return False


def main(competition_dir, out_dir=KAGGLE_OUT, n_patients=2000, seed=0, workers=1):
    competition_dir, out_dir = Path(competition_dir), Path(out_dir)
    raw = pd.read_csv(competition_dir / "stage_2_train.csv")
    labels = pivot_labels(raw)
    print(f"label rows {len(raw)}, duplicates dropped {len(raw) - 6 * len(labels)}, images {len(labels)}")

    meta, bad = read_headers(competition_dir / "stage_2_train", workers)
    print(f"headers read {len(meta)}, unreadable {bad}")
    meta = meta[meta["image"].isin(labels.index)]
    chosen = set(pick_patients(meta, n_patients, seed))
    sub = meta[meta["patient"].isin(chosen)].sort_values(["study", "z"])

    jobs = [(competition_dir / "stage_2_train" / f"{r.image}.dcm", out_dir / "slices" / r.study / f"{r.image}.npy")
            for r in sub.itertuples()]
    ok = _run(_convert, jobs, workers, "converted", 5_000)
    sub = sub[np.array(ok, dtype=bool)] if len(sub) else sub
    print(f"patients {len(chosen)}, slices converted {sum(ok)}, failed {len(ok) - sum(ok)}")

    labels.loc[sub["image"]].to_csv(out_dir / "labels.csv")
    sub.to_csv(out_dir / "metadata.csv", index=False)
    return sub


if __name__ == "__main__" or "ipykernel" in sys.modules:
    if KAGGLE_INPUT.exists():
        data = find_data()
        if data is None:
            raise FileNotFoundError("stage_2_train.csv not found under /kaggle/input: attach the competition data")
        print(f"competition data: {data}")
        # RSNA study IDs are not valid DICOM UIDs; pydicom warns once per file and floods the log
        warnings.filterwarnings("ignore", module="pydicom")
        torch.set_num_threads(1)
        main(data, workers=16)
        with zipfile.ZipFile(KAGGLE_OUT / "subset.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for f in [KAGGLE_OUT / "labels.csv", KAGGLE_OUT / "metadata.csv", *(KAGGLE_OUT / "slices").rglob("*.npy")]:
                z.write(f, f.relative_to(KAGGLE_OUT))
        shutil.rmtree(KAGGLE_OUT / "slices")  # the zip holds them; keeps output under the 20 GB cap
        print("wrote subset.zip")
