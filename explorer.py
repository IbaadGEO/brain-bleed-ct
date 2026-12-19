"""Local slice explorer: step through a held-out test scan and compare the model's six scores
with the radiologists' labels.

Run: streamlit run explorer.py            (uses data/subset and the newest folder in runs/)
     streamlit run explorer.py -- DATA_DIR RUN_DIR

It reads scans from your own disk and is never deployed: the data licence forbids sharing them.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from bleedct.data import SUBTYPES, WINDOWS, window

ROOT = Path(__file__).parent
WINDOW_NAMES = {"brain": "Brain window", "blood": "Blood window", "soft": "Soft-tissue window"}


def data_status(data_dir: Path, run_dir: Path) -> str | None:
    """None when the explorer can run, otherwise a plain message saying what is missing."""
    data_dir, run_dir = Path(data_dir), Path(run_dir)
    if not (data_dir / "labels.csv").exists() or not (data_dir / "slices").is_dir():
        return (f"No scan data in {data_dir}. Build it with kaggle/prepare_subset.py on Kaggle "
                "(see the README), then unzip the download there.")
    if not (run_dir / "splits.json").exists() or not list(run_dir.glob("*_s*/test_preds.npz")):
        return f"No test predictions in {run_dir}. Run run_experiments.py first."
    return None


def _default_dirs():
    args = sys.argv[1:]
    if len(args) >= 2:
        return Path(args[0]), Path(args[1])
    runs = sorted((p for p in (ROOT / "runs").glob("*") if p.is_dir()), key=lambda p: p.name)
    return ROOT / "data" / "subset", runs[-1] if runs else ROOT / "runs" / "none"


def app():
    import streamlit as st

    st.set_page_config(page_title="Brain bleed CT explorer", layout="wide")
    st.html("""<style>
h1 { text-transform: uppercase; letter-spacing: .1em; }
[data-testid="stCaptionContainer"] { color: #8b949a; }
[data-testid="stImage"] { border: 1px solid rgba(214,222,230,.12); border-radius: 4px; padding: 4px; background: #161c22; }
</style>""")
    st.title("Brain bleed CT explorer")
    st.caption("Held-out test patients only. Runs on this computer and is never published.")

    data_dir, run_dir = _default_dirs()
    msg = data_status(data_dir, run_dir)
    if msg:
        st.info(msg)
        st.stop()

    runs = sorted(p.parent.name for p in run_dir.glob("*_s*/test_preds.npz"))
    c1, c2 = st.columns(2)
    run = c1.selectbox("Model", runs, format_func=lambda r: r.replace("three", "three windows").replace("brain", "brain window").replace("_s", ", seed "))
    view = c2.radio("Show", ["All slices", "False positives", "False negatives"], horizontal=True,
                    help='Judged on "any bleed" at a 0.5 threshold.')

    z = np.load(run_dir / run / "test_preds.npz")
    preds = pd.DataFrame(z["p"], columns=SUBTYPES, index=z["images"])
    truth = pd.DataFrame(z["y"], columns=SUBTYPES, index=z["images"])
    meta = pd.read_csv(data_dir / "metadata.csv").set_index("image").loc[preds.index]
    flag = preds["any"] >= 0.5
    if view == "False positives":
        keep = flag & (truth["any"] == 0)
    elif view == "False negatives":
        keep = ~flag & (truth["any"] == 1)
    else:
        keep = pd.Series(True, index=preds.index)
    studies = sorted(meta.loc[keep[keep].index, "study"].unique())
    if not studies:
        st.info("No slices of that kind in this model's test predictions.")
        st.stop()
    study = st.selectbox(f"Scan ({len(studies)} with matching slices)", studies,
                         format_func=lambda s: f"scan {studies.index(s) + 1}")
    slices = meta[meta["study"] == study].sort_values("z").index.tolist()
    marked = [i for i in slices if keep[i]]
    start = slices.index(marked[0]) + 1 if marked else 1
    n = st.slider("Slice", 1, len(slices), start) if len(slices) > 1 else 1
    image = slices[n - 1]

    hu = np.load(data_dir / "slices" / study / f"{image}.npy").astype(np.float32)
    cols = st.columns(3)
    for col, (name, (level, width)) in zip(cols, WINDOWS.items()):
        col.image(window(hu, level, width), caption=f"{WINDOW_NAMES[name]} (level {level}, width {width} HU)",
                  width="stretch", clamp=True)

    table = pd.DataFrame({"Model probability": preds.loc[image].map("{:.3f}".format),
                          "Radiologist label": truth.loc[image].map({1: "yes", 0: "no"})})
    table.index = [t.capitalize() for t in SUBTYPES]
    st.table(table)
    st.caption(f"Slice {n} of {len(slices)}. {'Flagged as a bleed' if flag[image] else 'Not flagged'} at 0.5.")
    st.caption("Not a medical device.")


if __name__ == "__main__":
    app()
