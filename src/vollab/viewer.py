from __future__ import annotations

import json
from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from vollab import surface
from vollab.essvi import ESSVI
from vollab.slices import SliceSurface
from vollab.surface import Smile

PLOTLY = "https://cdnjs.cloudflare.com/ajax/libs/plotly.js/2.35.3/plotly.min.js"


def _clean(x: ArrayLike, digits: int = 5) -> list:
    a = np.round(np.asarray(x, dtype=float), digits).astype(object)
    a[~np.isfinite(np.asarray(x, dtype=float))] = None
    return a.tolist()


def quoted_range(
    smiles: Sequence[Smile], T: ArrayLike, band: tuple[float, float] = (0.05, 0.95)
) -> tuple[np.ndarray, np.ndarray]:
    Ts = np.array([s.T for s in smiles])
    ks = [s.k[surface.delta_band(s, band)] for s in smiles]
    lo = np.interp(T, Ts, [k.min() for k in ks])
    hi = np.interp(T, Ts, [k.max() for k in ks])
    return lo, hi


def grid(
    sl: SliceSurface,
    k: ArrayLike,
    T: ArrayLike,
    smiles: Sequence[Smile] | None = None,
    ext: ESSVI | None = None,
) -> dict[str, list]:
    k, T = np.asarray(k, dtype=float), np.asarray(T, dtype=float)
    kk, TT = np.meshgrid(k, T)
    surfaces = {
        "iv": np.sqrt(sl.w(kk, TT) / TT),
        "lv": np.sqrt(np.maximum(sl.local_variance(kk, TT), 0.0)),
    }
    if ext is not None:
        surfaces["essvi"] = np.sqrt(ext.w(kk, TT) / TT)
    if smiles is not None:
        lo, hi = quoted_range(smiles, T)
        out = (kk < lo[:, None]) | (kk > hi[:, None])
        for z in surfaces.values():
            z[out] = np.nan
    return {"k": _clean(k), "T": _clean(T)} | {name: _clean(z) for name, z in surfaces.items()}


def quotes(
    smiles: Sequence[Smile],
    sl: SliceSurface,
    ext: ESSVI | None = None,
    band: tuple[float, float] = (0.05, 0.95),
) -> list[dict]:
    out = []
    for s, p in zip(smiles, sl.slices, strict=True):
        ok = surface.delta_band(s, band)
        k = s.k[ok]
        q = {
            "expiry": str(s.expiry)[:10],
            "T": round(float(s.T), 6),
            "k": _clean(k),
            "mid": _clean(s.iv[ok]),
            "bid": _clean(s.iv_bid[ok]),
            "ask": _clean(s.iv_ask[ok]),
            "fit": _clean(np.sqrt(p.w(k) / s.T)),
        }
        if ext is not None:
            q["essvi"] = _clean(np.sqrt(ext.w(k, s.T) / s.T))
        out.append(q)
    return out


def snapshot(
    label: str,
    note: str,
    sl: SliceSurface,
    k: ArrayLike,
    T: ArrayLike,
    smiles: Sequence[Smile],
    ext: ESSVI | None = None,
) -> dict:
    return {
        "label": label,
        "note": note,
        "grid": grid(sl, k, T, smiles, ext),
        "quotes": quotes(smiles, sl, ext),
    }


def page(title: str, subtitle: str, snapshots: Sequence[dict]) -> str:
    blob = json.dumps({"snapshots": list(snapshots)}, separators=(",", ":"), allow_nan=False)
    return (
        TEMPLATE.replace("__PLOTLY__", PLOTLY)
        .replace("__TITLE__", title)
        .replace("__SUBTITLE__", subtitle)
        .replace("__DATA__", blob)
    )


def read_data(html: str) -> dict:
    start = html.index("const DATA = ") + len("const DATA = ")
    return json.loads(html[start : html.index(";\n", start)])


TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<script src="__PLOTLY__"></script>
<style>
body { margin: 0; padding: 16px; font: 14px/1.4 system-ui, sans-serif; color: #2b2a27;
       background: #fbfaf7; }
h1 { font-size: 18px; margin: 0 0 4px; font-weight: 600; }
p { margin: 0 0 12px; color: #6b6a65; }
.bar { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin: 0 0 12px; }
select, button { font: inherit; padding: 4px 10px; border: 1px solid #d9d8d3;
                 border-radius: 6px; background: #fff; color: #2b2a27; cursor: pointer; }
button[aria-pressed="true"] { background: #2b2a27; color: #fff; border-color: #2b2a27; }
.row { display: flex; flex-wrap: wrap; gap: 12px; }
.card { background: #fff; border: 1px solid #e3e2de; border-radius: 6px; flex: 1 1 520px;
        min-width: 0; }
#surf, #smile { width: 100%; height: 560px; }
</style>
</head>
<body>
<h1>__TITLE__</h1>
<p>__SUBTITLE__</p>
<div class="bar">
<label for="date">Session</label> <select id="date"></select>
<span id="modes"></span>
</div>
<p id="note"></p>
<div class="row">
<div class="card"><div id="surf"></div></div>
<div class="card"><div id="smile"></div></div>
</div>
<script>
const DATA = __DATA__;
const S = DATA.snapshots;
const NAMES = { iv: "implied vol (slices)", essvi: "implied vol (eSSVI)", lv: "local vol" };
const pct = a => a.map(v => Array.isArray(v) ? pct(v) : (v === null ? null : 100 * v));
const days = t => t.map(v => 365 * v);
let cur = S.length - 1, mode = "iv", target = 30;

const pick = document.getElementById("date");
S.forEach((s, i) => pick.add(new Option(s.label, i)));
pick.value = cur;
pick.onchange = () => { cur = +pick.value; draw(); };

const modes = document.getElementById("modes");
const modeButtons = Object.keys(NAMES).map(m => {
  const b = document.createElement("button");
  b.textContent = NAMES[m];
  b.onclick = () => { mode = m; drawSurf(); };
  modes.appendChild(b);
  return [m, b];
});

const axis = t => ({ title: { text: t }, gridcolor: "#e3e2de", backgroundcolor: "#fff" });
function drawSurf() {
  const s = S[cur], g = s.grid;
  if (!(mode in g)) mode = "iv";
  modeButtons.forEach(([m, b]) => {
    b.hidden = !(m in g);
    b.setAttribute("aria-pressed", m === mode);
  });
  const traces = [{
    type: "surface", x: g.k, y: days(g.T), z: pct(g[mode]), name: NAMES[mode],
    colorscale: "Viridis", showscale: false, opacity: 0.92,
    hovertemplate: "ln(K/F) %{x:.3f}<br>%{y:.0f} days<br>%{z:.2f}%<extra></extra>"
  }];
  if (mode !== "lv") traces.push({
    type: "scatter3d", mode: "markers", name: "market mid",
    x: s.quotes.flatMap(q => q.k),
    y: s.quotes.flatMap(q => q.k.map(() => 365 * q.T)),
    z: pct(s.quotes.flatMap(q => q.mid)),
    marker: { size: 2, color: "#2b2a27" },
    hovertemplate: "ln(K/F) %{x:.3f}<br>%{y:.0f} days<br>mid %{z:.2f}%<extra></extra>"
  });
  Plotly.react("surf", traces, {
    uirevision: "keep", margin: { l: 0, r: 0, t: 8, b: 0 }, showlegend: false,
    scene: { xaxis: axis("ln(K / F)"), yaxis: axis("days"), zaxis: axis("vol (%)"),
             camera: { eye: { x: -1.6, y: -1.5, z: 0.7 } } }
  }, { responsive: true, displaylogo: false });
}

const smileTraces = q => {
  const t = [
    { x: q.k, y: pct(q.ask), mode: "lines", line: { width: 0 }, hoverinfo: "skip",
      showlegend: false },
    { x: q.k, y: pct(q.bid), mode: "lines", line: { width: 0 }, fill: "tonexty",
      fillcolor: "rgba(235,104,52,0.45)", name: "bid/ask" },
    { x: q.k, y: pct(q.mid), mode: "markers", marker: { size: 4, color: "#2b2a27" },
      name: "mid" },
    { x: q.k, y: pct(q.fit), mode: "lines", line: { color: "#2a78d6", width: 2 },
      name: "SVI slice" }
  ];
  if (q.essvi) t.push({ x: q.k, y: pct(q.essvi), mode: "lines",
    line: { color: "#7d5ba6", width: 2, dash: "dash" }, name: "eSSVI" });
  return t;
};
function drawSmile() {
  const Q = S[cur].quotes;
  const j = Q.reduce((b, q, i) => Math.abs(365 * q.T - target) <
                     Math.abs(365 * Q[b].T - target) ? i : b, 0);
  const q = Q[j];
  Plotly.react("smile", smileTraces(q), {
    margin: { l: 56, r: 16, t: 40, b: 96 },
    title: { text: q.expiry + " (" + Math.round(365 * q.T) + " days)", x: 0.02,
             font: { size: 14 } },
    xaxis: { title: { text: "ln(K / F)" }, gridcolor: "#e3e2de", zeroline: false },
    yaxis: { title: { text: "implied vol (%)" }, gridcolor: "#e3e2de", zeroline: false },
    legend: { orientation: "h", x: 1, xanchor: "right", y: 1.08 },
    plot_bgcolor: "#fff",
    sliders: [{
      active: j, y: -0.12, pad: { t: 30 }, currentvalue: { prefix: "expiry " },
      steps: Q.map(q => ({ label: Math.round(365 * q.T) + "d", method: "skip", args: [] }))
    }]
  }, { responsive: true, displaylogo: false });
}

function draw() {
  document.getElementById("note").textContent = S[cur].note;
  drawSurf();
  drawSmile();
}
draw();
document.getElementById("smile").on("plotly_sliderchange", e => {
  target = 365 * S[cur].quotes[e.step._index].T;
  drawSmile();
});
</script>
</body>
</html>
"""
