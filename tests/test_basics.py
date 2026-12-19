import sys
from pathlib import Path

import numpy as np
from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).parents[1] / "basics"))
import app as basics  # noqa: E402


def test_bleed_shows_in_blood_setting_and_hides_in_bone():
    hu, bleed = basics.phantom()
    assert bleed.sum() > 200
    brain = (np.abs(hu - basics.BRAIN_HU) < 10) & ~bleed

    def gap(level, width):
        g = basics.window(hu, level, width).astype(float)
        return abs(g[bleed].mean() - g[brain].mean())

    assert gap(*basics.PRESETS["Blood"]) > 30 > 5 > gap(*basics.PRESETS["Bone"])


def test_window_matches_training_formula():
    from bleedct.data import window as train_window

    hu = np.array([-50.0, 0, 40, 80, 500])
    assert np.allclose(basics.window(hu, 40, 80) / 255, train_window(hu, 40, 80), atol=1 / 255)


def test_page_runs_every_step():
    at = AppTest.from_file("../basics/app.py", default_timeout=60).run()
    assert not at.exception
    at.button[3].click().run()  # Bone setting
    assert at.slider(key="width").value == 1800
    at.radio[0].set_value("brain window only").run()
    at.slider[2].set_value(10).run()
    for band in range(10):
        at.select_slider[0].set_value(band).run()
    assert not at.exception
