// Moving diagrams for basics/app.py (st.components.v2). Every number drawn comes from the Python side.
const C = {
  bg: "#161c22", line: "rgba(214,222,230,0.12)", faint: "rgba(214,222,230,0.06)", text: "#e8e4da",
  muted: "#a9b2b9", teal: "#56c7b8", yellow: "#f2c94c", violet: "#9b7cf2", off: "#2b333b",
};
const MONO = '"JetBrains Mono", monospace', BODY = "Manrope, sans-serif", HEAD = '"Barlow Semi Condensed", sans-serif';
const NARROW = 560;

const clamp = (u, a = 0, b = 1) => Math.max(a, Math.min(b, u));
const ease = (u) => { u = clamp(u); return u < 0.5 ? 2 * u * u : 1 - (-2 * u + 2) ** 2 / 2; };

function txt(ctx, s, x, y, { font = `12px ${BODY}`, color = C.text, align = "left", base = "middle" } = {}) {
  ctx.font = font; ctx.fillStyle = color; ctx.textAlign = align; ctx.textBaseline = base; ctx.fillText(s, x, y);
}
function line(ctx, pts, color, lw = 1.5) {
  if (pts.length < 2) return;
  ctx.beginPath(); ctx.moveTo(pts[0][0], pts[0][1]);
  for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
  ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.lineJoin = "round"; ctx.stroke();
}
function dotGrid(ctx, x, y, size, lit, colour) {  // 10 x 10, one dot per 1 in 100
  const step = size / 10, r = step * 0.32;
  for (let i = 0; i < 100; i++) {
    ctx.fillStyle = i < lit ? colour : C.off;
    ctx.beginPath(); ctx.arc(x + (i % 10 + 0.5) * step, y + (Math.floor(i / 10) + 0.5) * step, r, 0, 7); ctx.fill();
  }
}

const SCENES = {
  // the alarm level sweeps up; the dots and the two curves follow the real test counts
  alarm(d) {
    const n = d.thr.length, sweep = 9;
    return {
      duration: sweep,
      extra: (w) => (w < NARROW ? 150 : 0),
      draw(ctx, w, h, t) {
        const k = Math.round(ease(t / sweep) * (n - 1)), nar = w < NARROW;
        const grid = nar ? Math.min(130, (w - 24) / 2) : 130, gy = 26;
        const caught = d.caught[k], flagged = d.flagged[k];
        txt(ctx, `Alarm at ${Math.round(d.thr[k] * 100)}% and above`, 0, 10, { font: `600 16px ${HEAD}`, color: C.yellow });
        const gx2 = nar ? grid + 24 : grid + 40;
        dotGrid(ctx, 0, gy, grid, Math.round(caught * 100), C.teal);
        dotGrid(ctx, gx2, gy, grid, Math.round(flagged * 100), C.yellow);
        txt(ctx, `bleeds detected ${Math.round(caught * 100)}%`, 0, gy + grid + 14, { font: `12px ${MONO}`, color: C.teal });
        txt(ctx, `false alarms ${Math.round(flagged * 100)}%`, gx2, gy + grid + 14, { font: `12px ${MONO}`, color: C.yellow });
        // curves
        const cx = nar ? 0 : gx2 + grid + 36, cy = nar ? gy + grid + 40 : gy, cw = w - cx, ch = nar ? 130 : h - cy - 26;
        const X = (i) => cx + (i / (n - 1)) * cw, Y = (v) => cy + ch - v * ch;
        ctx.strokeStyle = C.line; ctx.strokeRect(cx + 0.5, cy + 0.5, cw - 1, ch - 1);
        line(ctx, Array.from(d.caught, (v, i) => [X(i), Y(v)]), C.teal);
        line(ctx, Array.from(d.flagged, (v, i) => [X(i), Y(v)]), C.yellow);
        ctx.fillStyle = C.muted; ctx.fillRect(X(k), cy, 1, ch);
        for (const [v, c] of [[caught, C.teal], [flagged, C.yellow]]) {
          ctx.fillStyle = c; ctx.beginPath(); ctx.arc(X(k), Y(v), 4, 0, 7); ctx.fill();
        }
        txt(ctx, "1%", cx, cy + ch + 12, { font: `11px ${MONO}`, color: C.muted });
        txt(ctx, "alarm threshold", cx + cw / 2, cy + ch + 12, { font: `11px ${BODY}`, color: C.muted, align: "center" });
        txt(ctx, "99%", cx + cw, cy + ch + 12, { font: `11px ${MONO}`, color: C.muted, align: "right" });
      },
    };
  },

  // band by band, how often a bleed was really there, at both hospitals, against what an honest model would show
  trust(d) {
    const nb = d.bands.length, each = 0.55;
    return {
      duration: nb * each + 0.6,
      draw(ctx, w, h, t) {
        const top = 8, bot = h - 30, left = 34, cw = w - left, bw = cw / nb;
        const Y = (v) => bot - v * (bot - top);
        for (const v of [0, 0.5, 1]) {
          ctx.fillStyle = C.faint; ctx.fillRect(left, Y(v), cw, 1);
          txt(ctx, `${v * 100}%`, left - 6, Y(v), { font: `11px ${MONO}`, color: C.muted, align: "right" });
        }
        ctx.setLineDash([4, 4]); line(ctx, [[left, Y(0)], [left + cw, Y(1)]], C.muted, 1); ctx.setLineDash([]);
        d.bands.forEach((b, i) => {
          const u = ease((t - i * each) / each), x = left + i * bw;
          [[b.orig, b.n_orig, C.teal], [b.new, b.n_new, C.violet]].forEach(([v, cnt, c], j) => {
            const bx = x + bw * (0.14 + j * 0.37), ww = bw * 0.33;
            if (cnt < 20) { ctx.strokeStyle = C.off; ctx.strokeRect(bx + 0.5, Y(0.04) + 0.5, ww - 1, Y(0) - Y(0.04) - 1); return; }
            ctx.fillStyle = c; ctx.fillRect(bx, Y(v * u), ww, Y(0) - Y(v * u));
          });
          if (i % 2 === 0 || w > NARROW) txt(ctx, `${Math.round(b.lo * 100)}–${Math.round(b.hi * 100)}`, x + bw / 2, bot + 12,
            { font: `11px ${MONO}`, color: C.muted, align: "center" });
        });
        txt(ctx, "predicted chance of a bleed (%)", left + cw / 2, bot + 26, { font: `11px ${BODY}`, color: C.muted, align: "center" });
      },
    };
  },
};

export default function (component) {
  const { data, parentElement } = component;
  let root = parentElement.querySelector(".live");
  if (root && root._stop) root._stop();
  if (!root) { root = document.createElement("div"); root.className = "live"; parentElement.appendChild(root); }
  root.innerHTML = '<div class="bar"><button class="play" type="button"></button><button class="again" type="button">Replay</button><span class="cap"></span></div><canvas role="img"></canvas>';
  const canvas = root.querySelector("canvas"), btn = root.querySelector(".play"), again = root.querySelector(".again");
  root.querySelector(".cap").textContent = data.caption || "";
  canvas.setAttribute("aria-label", data.alt || data.caption || "moving diagram");
  const H = data.height || 260, scene = SCENES[data.scene](data), hold = 2.5, ctx = canvas.getContext("2d");
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  let t = reduce ? scene.duration : 0, last = null, raf = 0, w = 0, ch = H, playing = false;
  const draw = () => {
    ctx.clearRect(0, 0, w, ch); ctx.fillStyle = C.bg; ctx.fillRect(0, 0, w, ch);
    scene.draw(ctx, w, H, Math.min(t, scene.duration - 1e-6));
  };
  const size = () => {
    const dpr = window.devicePixelRatio || 1; w = Math.max(200, root.clientWidth - 16);
    ch = H + (scene.extra ? scene.extra(w) : 0);
    canvas.width = w * dpr; canvas.height = ch * dpr; canvas.style.width = `${w}px`; canvas.style.height = `${ch}px`;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0); draw();
  };
  const tick = (now) => {
    if (last !== null) { t += (now - last) / 1000; if (t > scene.duration + hold) t = 0; }
    last = now; draw(); raf = requestAnimationFrame(tick);
  };
  const setPlay = (p) => {
    playing = p; btn.textContent = p ? "Pause" : "Play"; btn.setAttribute("aria-pressed", String(p));
    cancelAnimationFrame(raf); last = null; if (p) raf = requestAnimationFrame(tick);
  };
  btn.onclick = () => setPlay(!playing);
  again.onclick = () => { t = 0; setPlay(true); };
  const ro = new ResizeObserver(size); ro.observe(root);
  size(); setPlay(!reduce);
  root._stop = () => { cancelAnimationFrame(raf); ro.disconnect(); };
  return root._stop;
}
