"""Public beginner page for the brain bleed project: contrast, alarms and trust, explained with things you can move.

Run: streamlit run basics/app.py

No patient scan appears here. The head is drawn from numbers (typical CT values), and the counts are totals
written by basics/build_tables.py from the project's test results.
"""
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
button { font: 600 12px "Barlow Semi Condensed", sans-serif; text-transform: uppercase; letter-spacing: .12em;
  border-radius: 4px; padding: 4px 12px; cursor: pointer; border: 1px solid rgba(214,222,230,.22); background: none; color: #e8e4da; }
button.play { background: #56c7b8; color: #0b0f13; border-color: #56c7b8; }
button:focus-visible { outline: 2px solid #56c7b8; outline-offset: 2px; }
.cap { font: 13px Manrope, sans-serif; color: #8b949a; margin-left: 4px; }
canvas { display: block; }
"""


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
    st.subheader("1. Why the contrast setting matters")
    st.write("A CT scanner measures how dense each spot in the head is, on a scale from air (−1000) to bone "
             "(about +1000). A screen only has 256 shades of grey, so you choose which slice of that scale to "
             "spread them over. Fresh blood (about 62) and brain (about 33) are very close, so the choice decides "
             "whether a bleed stands out or disappears.")
    hu, bleed = phantom()
    small, small_bleed = hu[::2, ::2], bleed[::2, ::2]
    live(st, "live_window", "window", 300, "Watch: the same head under each contrast setting",
         n=small.shape[0], hu=np.round(small).astype(int).ravel().tolist(),
         edge=np.flatnonzero(outline(small_bleed)).tolist(), brain=BRAIN_HU, bleed=BLEED_HU,
         presets=[{"name": k, "level": v[0], "width": v[1]} for k, v in PRESETS.items()])
    st.markdown("**Try it yourself**")
    if "level" not in st.session_state:
        st.session_state.level, st.session_state.width = PRESETS["Soft tissue"]

    def preset(name):
        st.session_state.level, st.session_state.width = PRESETS[name]

    cols = st.columns(len(PRESETS))
    for col, name in zip(cols, PRESETS):
        col.button(f"{name} setting", on_click=preset, args=(name,), width="stretch")
    c1, c2 = st.columns(2)
    level = c1.slider("Middle of the grey range", -200, 600, key="level",
                      help="The density that shows as mid-grey.")
    width = c2.slider("How wide the grey range is", 10, 2000, key="width",
                      help="Narrow: small differences look big. Wide: you see everything, but faintly.")
    show = st.checkbox("Show me where the bleed is", False)
    grey = window(hu, level, width)
    img = np.repeat(grey[..., None], 3, axis=2)
    if show:
        img[outline(bleed)] = (242, 201, 76)
    st.image(img, width=420, caption="An artificial head slice, drawn from typical CT values. Not a patient.")
    g_brain, g_bleed = (int(window(np.array(v, float), level, width)) for v in (BRAIN_HU, BLEED_HU))
    a, b, c = st.columns(3)
    a.metric("Shades apart", f"{abs(g_bleed - g_brain)} of 256",
             help="Below about 10 shades most people can't tell bleed and brain apart.")
    b.metric("Brain shade", g_brain)
    c.metric("Bleed shade", g_bleed)
    st.caption("Try the Bone setting: the skull looks sharp, but the bleed vanishes into the brain. The model was "
                  "given the Brain, Blood and Soft tissue settings together, as three pictures of the same slice.")


def step_alarm(st):
    st.subheader("2. Catching bleeds versus false alarms")
    st.write("For each slice the model gives a chance from 0 to 100% that there is a bleed. You pick how high that "
             "chance must be before it raises the alarm. These numbers come from 12,173 slices of 300 unseen "
             "(test) patients.")
    t = pd.read_csv(HERE / "threshold_any.csv")
    three = t[t.input == "three windows"]
    live(st, "live_alarm", "alarm", 210, "Watch: the alarm level rising from 1% to 99%",
         thr=three.threshold.round(2).tolist(), caught=(three.caught / three.bleeds).round(4).tolist(),
         flagged=(three.flagged / three.clean).round(4).tolist())
    st.markdown("**Try it yourself**")
    c1, c2 = st.columns([1, 2])
    which = c1.radio("Version of the model", ["three windows", "brain window only"],
                     format_func=lambda s: {"three windows": "Saw all three settings",
                                            "brain window only": "Saw the Brain setting only"}[s])
    pct = c2.slider("Raise the alarm when the chance of a bleed is at least (%)", 1, 99, 50)
    row = t[(t.input == which) & (t.threshold.round(2) == round(pct / 100, 2))].iloc[0]
    caught, flagged = row.caught / row.bleeds, row.flagged / row.clean
    a, b = st.columns(2)
    a.markdown(f"**Slices with a bleed: it catches {row.caught:,} of {row.bleeds:,} ({caught:.0%})**")
    a.markdown(dots(round(caught * 100), TEAL), unsafe_allow_html=True)
    a.caption("Each dot is 1 in every 100 bleeding slices. Lit dots are caught; dark ones are missed.")
    b.markdown(f"**Slices without a bleed: it wrongly alarms on {row.flagged:,} of {row.clean:,} ({flagged:.0%})**")
    b.markdown(dots(round(flagged * 100), YELLOW), unsafe_allow_html=True)
    b.caption("Each dot is 1 in every 100 clean slices. Lit dots are false alarms.")

    import altair as alt

    sub = t[t.input == which].assign(**{"Bleeds caught": lambda d: d.caught / d.bleeds,
                                        "False alarms": lambda d: d.flagged / d.clean})
    long = sub.melt(id_vars="threshold", value_vars=["Bleeds caught", "False alarms"], var_name="What",
                    value_name="Share")
    lines = alt.Chart(long).mark_line().encode(
        x=alt.X("threshold", title="Alarm when chance is at least", axis=alt.Axis(format="%")),
        y=alt.Y("Share", title=None, axis=alt.Axis(format="%")),
        color=alt.Color("What", scale=alt.Scale(range=[TEAL, YELLOW]), legend=alt.Legend(orient="top", title=None)))
    rule = alt.Chart(pd.DataFrame({"x": [pct / 100]})).mark_rule(color=MUTED).encode(x="x")
    st.altair_chart((lines + rule).properties(height=220), width="stretch")
    st.caption("Lower the alarm level and it catches more bleeds but cries wolf more often. There is no setting "
               "that does both perfectly; the right one depends on what a missed bleed or a false alarm costs.")


def step_trust(st):
    st.subheader("3. Can you trust its percentages at a new hospital?")
    st.write("A model's \"70% chance\" is only useful if about 70% of those slices really have a bleed. The model "
             "learned from three hospitals' scans. It was then run, unchanged, on 75 head-injury patients from a "
             "hospital in Iraq it had never seen.")
    c = pd.read_csv(HERE / "calibration_any.csv")
    o, n = (c[c.source == s].reset_index(drop=True) for s in ("original hospitals", "new hospital"))
    live(st, "live_trust", "trust", 220, "Watch: how often a bleed was really there, original hospitals (teal) "
         "and the new hospital (violet); the dashed line is what honest percentages would give",
         bands=[{"lo": float(o["from"][i]), "hi": float(o["to"][i]), "orig": round(o.with_bleed[i] / max(o.slices[i], 1), 4),
                 "new": round(n.with_bleed[i] / max(n.slices[i], 1), 4), "n_orig": int(o.slices[i]),
                 "n_new": int(n.slices[i])} for i in range(len(o))])
    st.markdown("**Try it yourself**")
    band = st.select_slider("When the model says the chance of a bleed is", options=list(range(10)), value=6,
                            format_func=lambda i: f"{i * 10}–{i * 10 + 10}%")
    cols = st.columns(2)
    for col, source, colour in zip(cols, ("original hospitals", "new hospital"), (TEAL, VIOLET)):
        r = c[c.source == source].iloc[band]
        label = ("Original hospitals' test patients" if source == "original hospitals" else "The new hospital")
        if r.slices < 20:
            col.metric(label, "too few", help=f"Only {r.slices} slices fell in this band.")
        else:
            col.metric(label, f"{r.with_bleed / r.slices:.0%}", help=f"{r.with_bleed} of {r.slices} slices.")
            col.caption(f"of these slices really had a bleed ({r.with_bleed} of {r.slices})")
    st.caption("At the original hospitals the percentages roughly hold. At the new hospital the model is too sure "
               "of itself in the middle range: when it says 50–80%, far fewer slices really bleed. It still ranks "
               "slices well, but its percentages would need re-tuning before anyone relied on them there.")


def basics_page():
    import streamlit as st

    st.title("Brain bleed CT: the basics")
    st.caption("A computer model learned to spot bleeding in the brain on CT scans. Three things you can move to "
               "see how it works and where it falls short.")
    for step in (step_contrast, step_alarm, step_trust):
        st.fragment(step)(st)
        st.divider()


def notices_page():
    import streamlit as st

    st.title("Notices")
    st.markdown("""
**No patient scans.** The scans used to train and test the model are licensed for research only and can't be shared,
so none appear on this site. The head in step 1 is drawn from typical CT values. The counts in steps 2 and 3 are
totals from the project's test results.

**Data.** RSNA Intracranial Hemorrhage Detection (training and the original hospitals' test patients) and CT-ICH from
PhysioNet (the new hospital). Full citations are in the repository.

**Not a medical device.** This is a research project. It hasn't been checked for use on real patients.

**Code.** [github.com/IbaadGEO/brain-bleed-ct](https://github.com/IbaadGEO/brain-bleed-ct)
""")


def app():
    import streamlit as st

    st.set_page_config(page_title="Brain bleed CT: the basics", layout="centered")
    st.navigation([st.Page(basics_page, title="The basics", default=True),
                   st.Page(notices_page, title="Notices", url_path="notices")], position="top").run()


if __name__ == "__main__":
    app()
