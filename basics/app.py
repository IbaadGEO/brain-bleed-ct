"""Public page for the brain bleed project: contrast window, alarm threshold and calibration.

Run: streamlit run basics/app.py

No patient scan appears here. The head is drawn from numbers (typical CT values), and the counts are totals
written by basics/build_tables.py from the project's test results.
"""
import base64
import io
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
TEAL, YELLOW, VIOLET, MUTED = "#56c7b8", "#f2c94c", "#9b7cf2", "#8b949a"
PRESETS = {"Brain": (40, 80), "Blood": (80, 200), "Soft tissue": (40, 380), "Bone": (400, 1800)}
BRAIN_HU, BLEED_HU = 33, 62


def window(hu: np.ndarray, level: float, width: float) -> np.ndarray:
    """Hounsfield units to 0-255 grey, the same formula the model's inputs use."""
    lo = level - width / 2
    return (np.clip((hu - lo) / width, 0, 1) * 255).astype(np.uint8)


def phantom(size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """An artificial head slice in Hounsfield units, with a crescent-shaped bleed on the left. Returns (hu, bleed)."""
    y, x = np.mgrid[:size, :size] - size / 2 + 0.5
    d = np.hypot(x / (size * 0.39), y / (size * 0.47))  # 1 at the outside of the scalp
    hu = np.full((size, size), -1000.0)  # air
    hu[d < 1] = 40  # scalp
    hu[d < 0.96] = 1000  # skull
    hu[d < 0.89] = BRAIN_HU  # grey matter
    hu[d < 0.62] = 26  # white matter
    for cx in (-0.09, 0.09):  # two fluid-filled ventricles
        hu[np.hypot((x / size - cx) / 0.05, (y / size + 0.02) / 0.13) < 1] = 8
    bleed = (d >= 0.8) & (d < 0.89) & (x < -size * 0.16) & (np.abs(y) < size * 0.26)
    hu[bleed] = BLEED_HU
    hu += np.random.default_rng(0).normal(0, 3, hu.shape) * (hu > -500)  # scanner noise inside the head
    return hu, bleed


LIVE_CSS = """
.live { border: 1px solid rgba(214,222,230,.12); border-radius: 4px; padding: 8px; background: #161c22; }
.bar { display: flex; gap: 8px; align-items: center; margin-bottom: 6px; }
button { font: 600 14px "Barlow Semi Condensed", sans-serif;
  border-radius: 4px; padding: 4px 12px; cursor: pointer; border: 1px solid rgba(214,222,230,.22); background: none; color: #e8e4da; }
button.play { background: #56c7b8; color: #0b0f13; border-color: #56c7b8; }
button:focus-visible { outline: 2px solid #56c7b8; outline-offset: 2px; }
.cap { font: 13px Manrope, sans-serif; color: #a9b2b9; margin-left: 4px; }
canvas { display: block; }
"""


LENS_CSS = """
.lens { max-width: 420px; }
.view { position: relative; overflow: hidden; border-radius: 4px; cursor: none; touch-action: pan-y; }
.view:focus-visible { outline: 2px solid #56c7b8; outline-offset: 3px; }
img { display: block; width: 100%; image-rendering: pixelated; user-select: none; }
.inside { position: absolute; inset: 0; }
i { position: absolute; left: 0; top: 0; box-sizing: border-box; border: 2px solid #e8e4da; border-radius: 50%; pointer-events: none; }
.key { display: flex; flex-wrap: wrap; gap: 4px 24px; margin: 8px 0 0; font: 14px Manrope, sans-serif; color: #a9b2b9; }
.in { color: #e8e4da; }
"""


def data_url(img: np.ndarray) -> str:
    """A picture as text, so the page can hold it without a file."""
    from PIL import Image

    out = io.BytesIO()
    Image.fromarray(img).save(out, "PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


def lens(key, base, inside, **labels):
    """Two pictures of the same size: a scope that follows the pointer shows the second over the first (lens.js)."""
    import streamlit.components.v2 as components

    component = components.component("bleed_lens", js=(HERE / "lens.js").read_text(encoding="utf-8"), css=LENS_CSS)
    component(key=key, data={"base": data_url(base), "inside": data_url(inside), **labels})


def live(st, key, scene, height, caption, **data):
    """A moving diagram with Play/Pause (basics/live.js); every value it draws is passed in here."""
    import streamlit.components.v2 as components

    component = components.component("bleed_live", js=(HERE / "live.js").read_text(encoding="utf-8"), css=LIVE_CSS)
    component(key=key, data={"scene": scene, "height": height, "caption": caption, **data})


def outline(mask: np.ndarray) -> np.ndarray:
    edge = np.zeros_like(mask)
    edge[1:-1, 1:-1] = mask[1:-1, 1:-1] & ~(mask[:-2, 1:-1] & mask[2:, 1:-1] & mask[1:-1, :-2] & mask[1:-1, 2:])
    return edge


def dots(n_on: int, colour: str) -> str:
    """A 10 x 10 grid of dots, n_on of them lit: one dot per 1 in 100."""
    cells = "".join(f'<span style="color:{colour if i < n_on else "#2b333b"}">●</span>'
                    + ("<br>" if i % 10 == 9 else "") for i in range(100))
    return f'<div style="line-height:1.05;font-size:15px;letter-spacing:2px">{cells}</div>'


def step_contrast(st):
    st.subheader("1. Contrast window")
    st.write("CT values are measured in Hounsfield units (HU), from about −1,000 for air to +1,000 for bone. In this "
             "example, brain tissue is at 33 HU and fresh blood is at 62 HU. A contrast window maps part of the range to "
             "256 shades of grey, and a narrow window increases the difference between the two. The circle shows the "
             "brain setting. The bleed is on the left side of the head.")
    hu, bleed = phantom()
    lens("lens_window", window(hu, *PRESETS["Bone"]), window(hu, *PRESETS["Brain"]), base_label="Bone setting",
         inside_label="Brain setting", base_alt="Head slice with the Bone setting",
         inside_alt="The same slice with the Brain setting", x=0.62, y=0.4)  # starts away from the bleed
    st.markdown("**Adjust the contrast**")
    if "level" not in st.session_state:
        st.session_state.level, st.session_state.width = PRESETS["Soft tissue"]

    def preset(name):
        st.session_state.level, st.session_state.width = PRESETS[name]

    cols = st.columns(len(PRESETS))
    for col, name in zip(cols, PRESETS):
        col.button(f"{name} setting", on_click=preset, args=(name,), width="stretch")
    c1, c2 = st.columns(2)
    level = c1.slider("Centre of the range", -200, 600, key="level",
                      help="CT value shown as mid-grey.")
    width = c2.slider("Width of the range", 10, 2000, key="width",
                      help="A narrow range increases the contrast between similar tissues. A wide range shows more of "
                           "the CT scale.")
    show = st.checkbox("Highlight the bleed", False)
    grey = window(hu, level, width)
    img = np.repeat(grey[..., None], 3, axis=2)
    if show:
        img[outline(bleed)] = (242, 201, 76)
    st.image(img, width=420, caption="Artificial head drawn from typical CT values. No patient scan is shown.")
    g_brain, g_bleed = (int(window(np.array(v, float), level, width)) for v in (BRAIN_HU, BLEED_HU))
    a, b, c = st.columns(3)
    a.metric("Difference in shade", f"{abs(g_bleed - g_brain)} of 256",
             help="Difference in grey level between the bleed and the brain tissue.")
    b.metric("Brain tissue", g_brain)
    c.metric("Bleed", g_bleed)
    st.caption("The bone setting separates the skull but leaves almost no contrast between the bleed and the brain. One "
               "version of the model received the brain, blood and soft tissue settings of each slice together.")


def step_alarm(st):
    st.subheader("2. Alarm threshold")
    st.write("The model was tested on 12,173 slices from 300 unseen (test) patients. It gives each slice a "
             "probability of a bleed, and an alarm is raised when this reaches the threshold. A lower threshold detects "
             "more bleeds and raises more false alarms.")
    t = pd.read_csv(HERE / "threshold_any.csv")
    three = t[t.input == "three windows"]
    live(st, "live_alarm", "alarm", 210, "Bleeds detected and false alarms as the threshold rises from 1% to 99%.",
         thr=three.threshold.round(2).tolist(), caught=(three.caught / three.bleeds).round(4).tolist(),
         flagged=(three.flagged / three.clean).round(4).tolist())
    st.markdown("**Set the threshold**")
    c1, c2 = st.columns([1, 2])
    which = c1.radio("Model input", ["three windows", "brain window only"],
                     format_func=lambda s: {"three windows": "All three settings",
                                            "brain window only": "Brain setting only"}[s])
    pct = c2.slider("Threshold (%)", 1, 99, 50)
    row = t[(t.input == which) & (t.threshold.round(2) == round(pct / 100, 2))].iloc[0]
    caught, flagged = row.caught / row.bleeds, row.flagged / row.clean
    a, b = st.columns(2)
    a.markdown(f"**Bleed detected in {row.caught:,} of {row.bleeds:,} slices with a bleed ({caught:.0%})**")
    a.markdown(dots(round(caught * 100), TEAL), unsafe_allow_html=True)
    a.caption("One dot is 1% of the slices with a bleed. Dark dots: missed.")
    b.markdown(f"**False alarms on {row.flagged:,} of {row.clean:,} slices without a bleed ({flagged:.0%})**")
    b.markdown(dots(round(flagged * 100), YELLOW), unsafe_allow_html=True)
    b.caption("One dot is 1% of the slices without a bleed. Yellow dots: false alarms.")

    import altair as alt

    sub = t[t.input == which].assign(**{"Bleeds detected": lambda d: d.caught / d.bleeds,
                                        "False alarms": lambda d: d.flagged / d.clean})
    long = sub.melt(id_vars="threshold", value_vars=["Bleeds detected", "False alarms"], var_name="What",
                    value_name="Share")
    lines = alt.Chart(long).mark_line().encode(
        x=alt.X("threshold", title="Alarm threshold (%)", axis=alt.Axis(format="%")),
        y=alt.Y("Share", title=None, axis=alt.Axis(format="%")),
        color=alt.Color("What", scale=alt.Scale(range=[TEAL, YELLOW]), legend=alt.Legend(orient="top", title=None)))
    rule = alt.Chart(pd.DataFrame({"x": [pct / 100]})).mark_rule(color=MUTED).encode(x="x")
    st.altair_chart((lines + rule).properties(height=220), width="stretch")
    st.caption("At 50%, the three-setting model detected 1,443 of 1,854 slices with a bleed and raised 225 false alarms "
               "on 10,319 slices without one.")


def step_trust(st):
    st.subheader("3. Calibration at a second hospital")
    st.write("A model is calibrated if 70% of the slices scored at 70% have a bleed. This model was trained on scans "
             "from three institutions and tested without retraining on 75 patients with head injuries at a hospital "
             "in Iraq.")
    c = pd.read_csv(HERE / "calibration_any.csv")
    o, n = (c[c.source == s].reset_index(drop=True) for s in ("original hospitals", "new hospital"))
    live(st, "live_trust", "trust", 220, "Original hospitals (teal) and second hospital (violet). "
         "The dashed line is perfect calibration.",
         bands=[{"lo": float(o["from"][i]), "hi": float(o["to"][i]), "orig": round(o.with_bleed[i] / max(o.slices[i], 1), 4),
                 "new": round(n.with_bleed[i] / max(n.slices[i], 1), 4), "n_orig": int(o.slices[i]),
                 "n_new": int(n.slices[i])} for i in range(len(o))])
    st.markdown("**Observed rate by predicted range**")
    band = st.select_slider("Predicted chance of a bleed", options=list(range(10)), value=6,
                            format_func=lambda i: f"{i * 10}–{i * 10 + 10}%")
    cols = st.columns(2)
    for col, source, colour in zip(cols, ("original hospitals", "new hospital"), (TEAL, VIOLET)):
        r = c[c.source == source].iloc[band]
        label = "Original hospitals" if source == "original hospitals" else "Second hospital"
        if r.slices < 20:
            col.metric(label, "Too few slices", help=f"Only {r.slices} slices had scores in this range.")
        else:
            col.metric(label, f"{r.with_bleed / r.slices:.0%}", help=f"{r.with_bleed} of {r.slices} slices showed a bleed.")
            col.caption(f"of slices in this range showed a bleed ({r.with_bleed} of {r.slices})")
    st.caption("Between 50% and 80%, the predictions were close to the observed rate at the original hospitals and far "
               "too high at the second. The ranking of slices was still good (AUC 0.967), so the probabilities need "
               "recalibration for this hospital.")


def basics_page():
    import streamlit as st

    st.title("Brain bleed CT")
    st.caption("A ResNet-50 trained to detect intracranial haemorrhage on head CT slices: the effect of the contrast "
               "window, the alarm threshold and a change of hospital.")
    for step in (step_contrast, step_alarm, step_trust):
        st.fragment(step)(st)
        st.divider()


def notices_page():
    import streamlit as st

    st.title("Notices")
    st.markdown("""
**No patient scans.** The research licences restrict sharing, so the head in section 1 is artificial and drawn from
typical CT values. The numbers in sections 2 and 3 are the project's test results.

**Data.** RSNA Intracranial Hemorrhage Detection was used for training and for testing at the original hospitals.
The scans from the second hospital are from CT-ICH on PhysioNet. Full references are in the repository.

**Code.** [github.com/IbaadGEO/brain-bleed-ct](https://github.com/IbaadGEO/brain-bleed-ct)
""")


def app():
    import streamlit as st

    st.set_page_config(page_title="Brain bleed CT", layout="centered")
    st.html('<style>[data-testid="stCaptionContainer"] { color: #a9b2b9; opacity: 1; }</style>')  # Streamlit fades captions too far to read
    st.navigation([st.Page(basics_page, title="Results", default=True),
                   st.Page(notices_page, title="Notices", url_path="notices")], position="top").run()


if __name__ == "__main__":
    app()
