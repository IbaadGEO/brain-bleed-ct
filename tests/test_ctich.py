import pandas as pd

import prepare_ctich as prep
from bleedct.data import SUBTYPES


def _diag():
    cols = ["PatientNumber", "SliceNumber", "Intraventricular", "Intraparenchymal", "Subarachnoid",
            "Epidural", "Subdural", "No_Hemorrhage", "Fracture_Yes_No"]
    return pd.DataFrame([[49, 1, 0, 0, 0, 0, 0, 1, 0],
                         [49, 2, 1, 0, 0, 0, 1, 0, 1],
                         [50, 1, 0, 0, 0, 1, 0, 0, 0]], columns=cols)


def test_labels_map_to_model_outputs():
    labels, meta = prep.to_labels(_diag())
    assert list(labels.columns) == SUBTYPES
    assert labels.loc["P049_02"].tolist() == [1, 0, 0, 1, 0, 1]
    assert labels.loc["P050_01"].tolist() == [1, 1, 0, 0, 0, 0]
    assert labels.loc["P049_01"].sum() == 0
    assert meta.set_index("image").loc["P049_02", "patient"] == "P049"


def test_external_test_writes_summarize_inputs(tmp_path):
    import json

    import numpy as np
    import torch

    import external_test
    from bleedct.model import build_model

    labels, meta = prep.to_labels(_diag())
    data = tmp_path / "data"
    for image, pat in zip(meta["image"], meta["patient"]):
        (data / "slices" / pat).mkdir(parents=True, exist_ok=True)
        np.save(data / "slices" / pat / f"{image}.npy", np.full((256, 256), 40, np.int16))
    labels.to_csv(data / "labels.csv")
    meta.to_csv(data / "metadata.csv", index=False)
    run = tmp_path / "run"
    (run / "three_s0" / "checkpoints").mkdir(parents=True)
    torch.save({"model": build_model(pretrained=False).state_dict(), "mode": "three"},
               run / "three_s0" / "checkpoints" / "best.pt")
    (run / "train_prevalence.json").write_text(json.dumps({t: 0.1 for t in SUBTYPES}))
    (run / "class_counts.json").write_text(json.dumps({"train": {}, "val": {}, "test": {}}))

    external_test.main(run, data, "ext", device="cpu")

    z = np.load(run / "ext" / "three_s0" / "test_preds.npz")
    assert z["p"].shape == (3, 6) and z["y"].sum() == labels.to_numpy().sum()
    counts = json.loads((run / "ext" / "class_counts.json").read_text())
    assert counts["test"]["patients"] == 2 and counts["test"]["any"] == 2
