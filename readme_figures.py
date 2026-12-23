"""Draw the README figures: the simulated head as the contrast window narrows, the alarm threshold, promised against observed bleed rates, and AUC."""
import base64
import csv
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from basics.app import BLEED_HU, BRAIN_HU, phantom, window

HERE = Path(__file__).parent
MEDIA = HERE / "docs/media"
FONT = HERE / "static/fonts/barlow-semi-condensed-latin-500-normal.woff2"
THEMES = {
    "dark": dict(bg="#0b0f13", ink="#e8e4da", soft="#a9b2b9", line="#2b333b", said="#f2c94c", old="#56c7b8"),
    "light": dict(bg="#f4f7f6", ink="#14201e", soft="#53615f", line="#d3dcda", said="#d9a514", old="#0b7f70"),
}


def head_animation():
    """The window formula applied to the artificial head. No scan pixels."""
    hu, _ = phantom(420)
    big, mid = (ImageFont.truetype(str(FONT), size) for size in (46, 25))
    sweep = np.geomspace(2000, 80, 34)
    frames, times = [], []
    for i, width in enumerate(np.concatenate([sweep, sweep[::-1][1:-1]])):
        lo, hi = 40 - width / 2, 40 + width / 2
        im = Image.new("RGB", (1200, 480), "#0b0f13")
        im.paste(Image.fromarray(window(hu, 40, width)), (30, 30))
        d = ImageDraw.Draw(im)
        d.text((520, 56), f"Window {width:,.0f} HU wide", font=big, fill="#e8e4da")
        blood, brain = (int(window(np.array(v), 40, width)) for v in (BLEED_HU, BRAIN_HU))
        d.text((520, 122), f"Blood and brain differ by {blood - brain} of 255 grey levels", font=mid, fill="#a9b2b9")
        for x, grey, name in ((520, brain, "Brain, 33 HU"), (700, blood, "Fresh blood, 62 HU")):
            d.rectangle((x, 180, x + 170, 290), fill=(grey,) * 3, outline="#56c7b8")
            d.text((x, 298), name, font=mid, fill="#a9b2b9")
        px = lambda v: 520 + (v + 1000) / 2100 * 640
        d.rectangle((520, 380, 1160, 390), fill="#2b333b")
        d.rectangle((max(px(lo), 520), 372, min(px(hi), 1160), 398), fill="#56c7b8")
        for v, name in ((-1000, "air"), (0, "water"), (1000, "bone")):
            d.text((px(v), 412), name, font=mid, fill="#a9b2b9", anchor="ma" if v > -1000 else "la")
        frames.append(im)
        times.append(1600 if i in (0, len(sweep) - 1) else 70)
    frames[0].save(MEDIA / "window.webp", save_all=True, append_images=frames[1:], duration=times, loop=0, quality=82)


def threshold_animation():
    """Bleeds detected and false alarms on the RSNA test slices as the alarm threshold moves."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = {}
    with open(HERE / "basics/threshold_any.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            data.setdefault(r["input"], {})[round(float(r["threshold"]), 2)] = [int(r[k]) for k in ("caught", "bleeds", "flagged", "clean")]
    styles = {"three windows": ("Three windows", "#f2c94c"), "brain window only": ("Brain window only", "#56c7b8")}
    up = [round(0.05 + 0.03 * i, 2) for i in range(31)]
    sweep = up[15:] + up[-2::-1] + up[1:15]  # starts and ends at 0.5, the threshold used in the results
    frames = []
    with plt.style.context(HERE / "observatory.mplstyle"):
        fig, ax = plt.subplots(figsize=(12, 4.8), dpi=100)
        fig.subplots_adjust(left=0.07, right=0.55, top=0.82, bottom=0.14)
        for name, (label, colour) in styles.items():
            x = sorted(data[name])
            ax.plot(x, [100 * data[name][t][0] / data[name][t][1] for t in x], color=colour, lw=2.2, label=f"{label}: detected")
            ax.plot(x, [100 * data[name][t][2] / data[name][t][3] for t in x], color=colour, lw=2, ls="--", label=f"{label}: false alarms")
        ax.set(xlim=(0, 1), ylim=(0, 102), xlabel="Alarm threshold", ylabel="Test slices (%)")
        ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.01), ncols=2, fontsize=11)
        cursor = ax.axvline(0.5, color="#e8e4da", lw=1.5)
        title = fig.text(0.6, 0.85, "", fontsize=20)
        rows = {}
        for k, (name, (label, colour)) in enumerate(styles.items()):
            y = 0.67 - 0.33 * k
            fig.text(0.6, y, label, fontsize=15, color=colour)
            rows[name] = [fig.text(0.6, y - 0.09 * (j + 1), "", fontsize=13) for j in (0, 1)]
        for t in sweep:
            cursor.set_xdata([t, t])
            title.set_text(f"Threshold {t:.2f}")
            for name, (a, b) in rows.items():
                hit, bleeds, false, clean = data[name][t]
                a.set_text(f"Detected {hit:,} of {bleeds:,} slices with a bleed")
                b.set_text(f"False alarms on {false:,} of {clean:,} without")
            fig.canvas.draw()
            frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
        plt.close(fig)
    times = [2200 if i == 0 else 700 if t in (0.05, 0.95) else 110 for i, t in enumerate(sweep)]
    frames[0].save(MEDIA / "threshold.webp", save_all=True, append_images=frames[1:], duration=times, loop=0, quality=85)


def bands():
    with open(HERE / "basics/calibration_any.csv", encoding="utf-8") as f:
        rows = [(r["source"], round(float(r["from"]) * 100), int(r["with_bleed"]), int(r["slices"])) for r in csv.DictReader(f)]
    return {s: {lo: (b, n) for src, lo, b, n in rows if src == s} for s in ("original hospitals", "new hospital")}


def aucs():
    """{window set: [(output, positives, mean, low, high)]} from the run's results table."""
    text = (HERE / "runs/2026-12-18/results.md").read_text(encoding="utf-8")
    row = re.compile(r"\| (\w+) \| (\d+) \| ([\d.]+) ± [\d.]+ \| ([\d.]+)–([\d.]+) \|")
    return {name: [(m[1], int(m[2]), *map(float, m.groups()[2:])) for m in row.finditer(text.split(f"## {name}")[1].split("\n## ")[0])]
            for name in ("Three windows", "Brain window only")}


def auc_chart(data, c):
    x = lambda v: 330 + (v - 0.4) * 1130
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 500" font-family="B,sans-serif" font-size="21">'
           f'<style>@font-face{{font-family:B;src:url(data:font/woff2;base64,{font_data()})}}</style>'
           f'<rect width="1200" height="500" rx="6" fill="{c["bg"]}"/><g fill="{c["soft"]}">'
           f'<text x="30" y="44">Bleed slices</text><text x="{x(.4)}" y="44">AUC on the RSNA test patients, with 95% intervals</text>']
    for v in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        out.append(f'<path d="M{x(v):.0f} 62V420" stroke="{c["line"]}"/><text x="{x(v):.0f}" y="446" text-anchor="middle" font-size="18">{v:.1f}</text>')
    out.append("</g>")
    for i, (three, brain) in enumerate(zip(*data.values())):
        y = 90 + i * 58
        name = "any bleed" if three[0] == "any" else three[0]
        out.append(f'<text x="30" y="{y + 7}" fill="{c["ink"]}">{name}</text><text x="290" y="{y + 7}" text-anchor="end" fill="{c["soft"]}">{three[1]:,}</text>')
        for (_, _, mean, lo, hi), dy, fill, stroke in ((three, -9, c["said"], c["bg"]), (brain, 11, c["bg"], c["ink"])):
            line = c["said"] if dy < 0 else c["soft"]
            out.append(f'<path d="M{x(lo):.1f} {y + dy}H{x(hi):.1f}" stroke="{line}" stroke-width="2"/>'
                       f'<circle cx="{x(mean):.1f}" cy="{y + dy}" r="7" fill="{fill}" stroke="{stroke}" stroke-width="2.5"/>')
    out.append(f'<g fill="{c["soft"]}" font-size="19"><circle cx="40" cy="474" r="7" fill="{c["said"]}"/><text x="58" y="481">three windows</text>'
               f'<circle cx="222" cy="474" r="7" fill="none" stroke="{c["ink"]}" stroke-width="2.5"/><text x="240" y="481">brain window only</text></g></svg>')
    return "".join(out)


def font_data():
    return base64.b64encode(FONT.read_bytes()).decode()


def promise_chart(data, c):
    font = font_data()
    x = lambda pct: 210 + pct * 6.6
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 560" font-family="B,sans-serif" font-size="21">'
           f'<style>@font-face{{font-family:B;src:url(data:font/woff2;base64,{font})}}</style>'
           f'<rect width="1200" height="560" rx="6" fill="{c["bg"]}"/>'
           f'<g fill="{c["soft"]}"><text x="30" y="44">Predicted</text><text x="210" y="44">Slices with a bleed (%)</text>'
           f'<text x="1000" y="44" text-anchor="end">RSNA</text><text x="1165" y="44" text-anchor="end">CT-ICH</text>']
    for pct in (0, 25, 50, 75, 100):
        out.append(f'<path d="M{x(pct)} 66V486" stroke="{c["line"]}"/><text x="{x(pct)}" y="514" text-anchor="middle" font-size="18">{pct}%</text>')
    out.append("</g>")
    for i, lo in enumerate(range(90, -1, -10)):
        y = 90 + i * 41
        old, new = data["original hospitals"][lo], data["new hospital"][lo]
        a, b = (100 * k / n for k, n in (old, new))
        out.append(f'<text x="30" y="{y + 7}" fill="{c["ink"]}">{lo} to {lo + 10}%</text>'
                   f'<rect x="{x(lo)}" y="{y - 13}" width="66" height="26" fill="{c["said"]}" opacity=".5"/>'
                   f'<path d="M{x(a):.1f} {y}H{x(b):.1f}" stroke="{c["soft"]}" stroke-width="2"/>'
                   f'<circle cx="{x(a):.1f}" cy="{y}" r="8" fill="{c["old"]}" stroke="{c["bg"]}" stroke-width="2"/>'
                   f'<circle cx="{x(b):.1f}" cy="{y}" r="7" fill="{c["bg"]}" stroke="{c["ink"]}" stroke-width="3"/>'
                   f'<text x="1000" y="{y + 7}" text-anchor="end" fill="{c["ink"]}">{old[0]:,} of {old[1]:,}</text>'
                   f'<text x="1165" y="{y + 7}" text-anchor="end" fill="{c["ink"]}">{new[0]:,} of {new[1]:,}</text>')
    out.append(f'<g fill="{c["soft"]}" font-size="19"><rect x="30" y="530" width="26" height="16" fill="{c["said"]}" opacity=".5"/><text x="66" y="545">predicted range</text>'
               f'<circle cx="262" cy="538" r="8" fill="{c["old"]}"/><text x="280" y="545">RSNA test patients</text>'
               f'<circle cx="470" cy="538" r="7" fill="none" stroke="{c["ink"]}" stroke-width="3"/><text x="488" y="545">second hospital (CT-ICH)</text></g></svg>')
    return "".join(out)


if __name__ == "__main__":
    head_animation()
    threshold_animation()
    for name, colours in THEMES.items():
        (MEDIA / f"promise-{name}.svg").write_text(promise_chart(bands(), colours), encoding="utf-8")
        (MEDIA / f"auc-{name}.svg").write_text(auc_chart(aucs(), colours), encoding="utf-8")
