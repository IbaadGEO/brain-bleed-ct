import json
import time

from progress import render


def test_render_shows_current_and_overall(tmp_path):
    (tmp_path / "three_s0").mkdir()
    (tmp_path / "three_s0" / "test_preds.npz").write_bytes(b"")
    cur = tmp_path / "three_s1"
    cur.mkdir()
    (cur / "progress.json").write_text(json.dumps(
        {"run": "three_s1", "epoch": 2, "epochs": 6, "step": 50, "total": 100, "started": time.time() - 100}))
    text = render(tmp_path, n_runs=6)
    assert "three_s1" in text and "epoch 2/6" in text
    assert "50%" in text            # current run: 50 of 100 steps
    assert "1/6 done" in text and "25%" in text  # overall: (1 + 0.5) / 6
    assert "left" in text


def test_render_without_progress_says_waiting(tmp_path):
    assert "waiting" in render(tmp_path, n_runs=6)
