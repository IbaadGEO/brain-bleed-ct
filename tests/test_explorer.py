import numpy as np

from explorer import data_status
from test_train import make_subset


def test_explorer_data_check(tmp_path):
    msg = data_status(tmp_path / "data", tmp_path / "run")
    assert msg is not None and "prepare_subset" in msg

    data, run = tmp_path / "data", tmp_path / "run"
    make_subset(data, n_patients=2, per=2)
    (run / "three_s0").mkdir(parents=True)
    np.savez(run / "three_s0" / "test_preds.npz", images=np.array(["ID_0_0"]), y=np.zeros((1, 6)),
             p=np.zeros((1, 6)), patients=np.array(["PAT_0"]))
    (run / "splits.json").write_text('{"train": [], "val": [], "test": ["ID_0_0"]}')
    assert data_status(data, run) is None
