from __future__ import annotations

import json
from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from vollab import surface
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
    sl: SliceSurface, k: ArrayLike, T: ArrayLike, smiles: Sequence[Smile] | None = None
) -> dict[str, list]:
    k, T = np.asarray(k, dtype=float), np.asarray(T, dtype=float)
    kk, TT = np.meshgrid(k, T)
    iv = np.sqrt(sl.w(kk, TT) / TT)
    lv = np.sqrt(np.maximum(sl.local_variance(kk, TT), 0.0))
    if smiles is not None:
        lo, hi = quoted_range(smiles, T)
        out = (kk < lo[:, None]) | (kk > hi[:, None])
        iv[out] = lv[out] = np.nan
    return {"k": _clean(k), "T": _clean(T), "iv": _clean(iv), "lv": _clean(lv)}


def quotes(
    smiles: Sequence[Smile], sl: SliceSurface, band: tuple[float, float] = (0.05, 0.95)
) -> list[dict]:
    out = []
    for s, p in zip(smiles, sl.slices, strict=True):
        ok = surface.delta_band(s, band)
        k = s.k[ok]
        out.append(
            {
                "expiry": str(s.expiry)[:10],
                "T": round(float(s.T), 6),
                "k": _clean(k),
                "mid": _clean(s.iv[ok]),
                "bid": _clean(s.iv_bid[ok]),
                "ask": _clean(s.iv_ask[ok]),
                "fit": _clean(np.sqrt(p.w(k) / s.T)),
            }
        )
    return out


def page(title: str, subtitle: str, data: dict) -> str:
    blob = json.dumps(data, separators=(",", ":"), allow_nan=False)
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
.row { display: flex; flex-wrap: wrap; gap: 12px; }
.card { background: #fff; border: 1px solid #e3e2de; border-radius: 6px; flex: 1 1 520px;
        min-width: 0; }
#surf, #smile { width: 100%; height: 560px; }
</style>
</head>
<body>
<h1>__TITLE__</h1>
<p>__SUBTITLE__</p>
<div class="row">
<div class="card"><div id="surf"></div></div>
<div class="card"><div id="smile"></div></div>
</div>
<script>
const DATA = __DATA__;
const pct = a => a.map(v => Array.isArray(v) ? pct(v) : (v === null ? null : 100 * v));
const days = t => t.map(v => 365 * v);
const g = DATA.grid;
const surf = (z, name, visible) => ({
  type: "surface", x: g.k, y: days(g.T), z: pct(z), name, visible,
  colorscale: "Viridis", showscale: false, opacity: 0.92,
  hovertemplate: "ln(K/F) %{x:.3f}<br>%{y:.0f} days<br>%{z:.2f}%<extra>" + name + "</extra>"
});
const pts = {
  type: "scatter3d", mode: "markers", name: "market mid",
  x: DATA.quotes.flatMap(q => q.k),
  y: DATA.quotes.flatMap(q => q.k.map(() => 365 * q.T)),
  z: pct(DATA.quotes.flatMap(q => q.mid)),
  marker: { size: 2, color: "#2b2a27" },
  hovertemplate: "ln(K/F) %{x:.3f}<br>%{y:.0f} days<br>mid %{z:.2f}%<extra></extra>"
};
const axis = t => ({ title: { text: t }, gridcolor: "#e3e2de", backgroundcolor: "#fff" });
Plotly.newPlot("surf", [surf(g.iv, "implied vol", true), surf(g.lv, "local vol", false), pts], {
  margin: { l: 0, r: 0, t: 40, b: 0 },
  scene: { xaxis: axis("ln(K / F)"), yaxis: axis("days"), zaxis: axis("vol (%)"),
           camera: { eye: { x: -1.6, y: -1.5, z: 0.7 } } },
  showlegend: false,
  updatemenus: [{
    type: "buttons", direction: "right", x: 0.02, y: 1.06, xanchor: "left",
    buttons: [
      { label: "implied vol", method: "restyle", args: ["visible", [true, false, true]] },
      { label: "local vol", method: "restyle", args: ["visible", [false, true, false]] }
    ]
  }]
}, { responsive: true, displaylogo: false });

const smileTraces = q => [
  { x: q.k, y: pct(q.ask), mode: "lines", line: { width: 0 }, hoverinfo: "skip",
    showlegend: false },
  { x: q.k, y: pct(q.bid), mode: "lines", line: { width: 0 }, fill: "tonexty",
    fillcolor: "rgba(235,104,52,0.45)", name: "bid/ask" },
  { x: q.k, y: pct(q.mid), mode: "markers", marker: { size: 4, color: "#2b2a27" }, name: "mid" },
  { x: q.k, y: pct(q.fit), mode: "lines", line: { color: "#2a78d6", width: 2 }, name: "SVI slice" }
];
const Q = DATA.quotes;
const head = q => ({ text: q.expiry + " (" + Math.round(365 * q.T) + " days)", x: 0.02,
                    font: { size: 14 } });
const first = Math.min(Q.length - 1, Math.max(0, Q.findIndex(q => q.T * 365 >= 30)));
Plotly.newPlot("smile", smileTraces(Q[first]), {
  margin: { l: 56, r: 16, t: 40, b: 96 },
  title: head(Q[first]),
  xaxis: { title: { text: "ln(K / F)" }, gridcolor: "#e3e2de", zeroline: false },
  yaxis: { title: { text: "implied vol (%)" }, gridcolor: "#e3e2de", zeroline: false },
  legend: { orientation: "h", x: 1, xanchor: "right", y: 1.08 },
  plot_bgcolor: "#fff",
  sliders: [{
    active: first, y: -0.12, pad: { t: 30 },
    currentvalue: { prefix: "expiry " },
    steps: Q.map(q => ({ label: Math.round(365 * q.T) + "d", method: "skip", args: [] }))
  }]
}, { responsive: true, displaylogo: false });
document.getElementById("smile").on("plotly_sliderchange", e => {
  const q = Q[e.step._index];
  const layout = document.getElementById("smile").layout;
  Plotly.react("smile", smileTraces(q), Object.assign({}, layout, { title: head(q) }));
});
</script>
</body>
</html>
"""
