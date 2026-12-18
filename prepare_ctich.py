"""Convert PhysioNet CT-ICH (Hssayeni 2020) into the same layout as the RSNA subset.

Usage: python prepare_ctich.py <unzipped ct-ich folder> <out dir>
Writes slices/<patient>/<image>.npy (HU, int16, 256x256), labels.csv and metadata.csv,
so bleedct.train.load_index and predict work on it unchanged.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from bleedct.data import SUBTYPES

SIZE = 256
COLUMNS = {"epidural": "Epidural", "intraparenchymal": "Intraparenchymal",
           "intraventricular": "Intraventricular", "subarachnoid": "Subarachnoid", "subdural": "Subdural"}


def to_labels(diag: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-slice diagnosis table -> (labels indexed by image, metadata) in the RSNA subset's format."""
    patient = "P" + diag["PatientNumber"].map("{:03d}".format)  # prefix keeps IDs strings when the CSV is re-read
    image = patient + "_" + diag["SliceNumber"].map("{:02d}".format)
    labels = pd.DataFrame({k: diag[v].to_numpy() for k, v in COLUMNS.items()}, index=image.to_numpy())
    labels.insert(0, "any", labels.max(axis=1))
    labels.index.name = "image"
    meta = pd.DataFrame({"image": image, "patient": patient, "study": patient, "z": diag["SliceNumber"]})
    return labels[SUBTYPES].astype(np.int8), meta


def resize(hu: np.ndarray) -> np.ndarray:
    """Same area resize as the RSNA prep."""
    small = F.interpolate(torch.from_numpy(hu.astype(np.float32))[None, None], size=(SIZE, SIZE), mode="area")
    return np.round(small[0, 0].numpy()).astype(np.int16)


def main(src, out):
    import nibabel as nib
    src, out = Path(src), Path(out)
    diag = pd.read_csv(src / "hemorrhage_diagnosis_raw_ct.csv")
    labels, meta = to_labels(diag)
    for pat, rows in meta.groupby("patient"):
        nii = src / "ct_scans" / f"{pat[1:]}.nii"
        if not nii.exists():  # the release leaves out some patients
            continue
        vol = np.asarray(nib.load(nii).dataobj)
        for image, z in zip(rows["image"], rows["z"]):
            # volumes are LAS; rot90 puts the face at the top and patient left on image right, as in the RSNA DICOMs
            hu = np.rot90(vol[:, :, z - 1])
            dst = out / "slices" / pat / f"{image}.npy"
            dst.parent.mkdir(parents=True, exist_ok=True)
            np.save(dst, resize(hu))
    out.mkdir(parents=True, exist_ok=True)
    labels.to_csv(out / "labels.csv")
    meta.to_csv(out / "metadata.csv", index=False)


if __name__ == "__main__":
    main(*sys.argv[1:3])
