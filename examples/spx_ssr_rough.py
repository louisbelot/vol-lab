import json
import time
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vollab import chains, history, rates, ssr, surface
from vollab import rbergomi as rb
from vollab import rough_heston as rh
from vollab.varswap import ForwardVariance

INK, BAND, GRID = "#52514e", "#d9d8d3", "#e3e2de"
BLUE, GREEN, ORANGE = "#2a78d6", "#1f9e6e", "#eb6834"
docs = Path(__file__).resolve().parent.parent / "docs" / "img"
INDICES = {"VIX9D": 9, "VIX": 30, "VIX3M": 93, "VIX6M": 184, "VIX1Y": 365}
PICK = (9, 16, 30, 45, 63, 93, 128, 184, 270, 365)
DAYS = np.array([2, 5, 9, 14, 21, 30, 45, 60, 93, 135, 184, 270, 365])
FIT = dict(n_steps=64, n_paths=20_000, seed=0)
MC = dict(n_steps=256, n_paths=50_000)
SEEDS = range(6)
ARRAYS = ("K", "iv", "iv_bid", "iv_ask", "call_bid", "call_ask")


def smiles_at(path):
    close = chains.last_trade(path)
    chain = replace(chains.parse_cboe(json.loads(path.read_text())), time=close)
    curve = rates.bill_curve(close.date(), max_age=np.inf)
    return close, sorted(surface.surface(chain, rate=curve), key=lambda s: s.T)


def thin(s, step=3):
    return replace(s, **{a: getattr(s, a)[::step] for a in ARRAYS})


closes = {}
for p in chains.snapshots("_SPX"):
    t = chains.last_trade(p)
    if t.hour >= 16:
        closes[t.date()] = p
days = np.array(list(INDICES.values()))
T = days / 365
end = np.datetime64(max(closes), "D")
sessions = {d: smiles_at(p) for d, p in closes.items()}
skew = np.mean([ssr.skew_at(s, T) for _, s in sessions.values()], axis=0)
spot = history.fetch_history("SPX")
market = {}
for years in (1, 2):
    start = end - np.timedelta64(365 * years, "D")
    rows = []
    for name in INDICES:
        s = history.fetch_history(name)
        rows.append(ssr.beta(history.Series(s.date, s.close / 100.0), spot, start, end))
    b = np.array([r.beta for r in rows])
    se = np.array([r.se for r in rows])
    market[years] = (b / skew, se / np.abs(skew))
    cells = (f"{r:.2f} ({e:.2f})" for r, e in zip(*market[years], strict=True))
    print(f"market SSR, {years}y beta to {end}: " + "  ".join(cells))

fits = {}
for d, (_, smiles) in sessions.items():
    short = [thin(min(smiles, key=lambda s: abs(s.T * 365 - x))) for x in PICK]
    short = list({s.T: s for s in short}.values())
    t0 = time.perf_counter()
    heston = rh.calibrate_xi(short, n_steps=100)
    t1 = time.perf_counter()
    berg = rb.calibrate_curve(short, **FIT)
    t2 = time.perf_counter()
    R_h = ssr.affine(heston, DAYS / 365).ratio
    runs = np.array([rb.ssr(berg.model, T, seed=sd, **MC)[1:3] for sd in SEEDS])
    beta_m, skew_m = runs.mean(axis=0)
    beta_e, skew_e = runs.std(axis=0, ddof=1) / np.sqrt(len(SEEDS))
    R_b = beta_m / skew_m
    R_be = np.abs(R_b) * np.hypot(beta_e / beta_m, skew_e / skew_m)
    first = rb.ssr_first_order(berg.model, DAYS / 365)
    fits[d] = (heston, berg.model, R_h, R_b, R_be, first)
    m = berg.model
    print(
        f"{d}: rough Heston H {heston.H:.3f} lam {heston.lam:.2f} nu {heston.nu:.2f}"
        f" rho {heston.rho:+.2f} ({t1 - t0:.0f}s); rough Bergomi H {m.H:.3f} eta {m.eta:.2f}"
        f" rho {m.rho:+.2f} ({t2 - t1:.0f}s, rmse {berg.rmse.mean():.2f} vol pts)"
    )
    print("  days            " + " ".join(f"{x:7d}" for x in days))
    print("  rough Heston    " + " ".join(f"{x:7.3f}" for x in ssr.affine(heston, T).ratio))
    print("  rough Bergomi   " + " ".join(f"{x:7.3f}" for x in R_b))
    print("            (se)  " + " ".join(f"{x:7.3f}" for x in R_be))
    print("  first order     " + " ".join(f"{x:7.3f}" for x in rb.ssr_first_order(m, T)))

latest = max(fits)
heston = fits[latest][0]
level = heston.xi.W[-1] / heston.xi.T[-1]
knots = np.linspace(1 / 52, 1.0, 52)
shapes = {"fitted": heston.xi}
for name, ends in (("flat", (1.0, 1.0)), ("rising", (0.6, 1.4)), ("falling", (1.4, 0.6))):
    fwd = level * np.interp(knots, [0.0, 1.0], ends)
    shapes[name] = ForwardVariance(knots, np.cumsum(fwd * np.diff(knots, prepend=0.0)))
ratios = {}
for name, xi in shapes.items():
    ratios[name] = ssr.affine(replace(heston, xi=xi), DAYS / 365).ratio
    print(f"rough Heston {latest}, {name} curve: " + " ".join(f"{x:.3f}" for x in ratios[name]))

fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), dpi=150)
ax = axes[0]
for years, face in ((1, "white"), (2, INK)):
    R, e = market[years]
    ax.errorbar(days, R, 2 * e, fmt="o", color=INK, mfc=face, ms=4, capsize=2,
                label=f"SPX market, {years}-year beta")  # fmt: skip
for j, (d, (_, _, R_h, R_b, R_be, first)) in enumerate(fits.items()):
    ls = ("--", "-.", "-")[j]
    ax.plot(DAYS, R_h, ls, color=BLUE, lw=1.2, label=f"rough Heston, exact, {d:%d %b}")
    nudge = 1.0 + 0.05 * (j - 1)
    face = GREEN if d == latest else "white"
    ax.errorbar(nudge * days, R_b, 2 * R_be, fmt="s", ms=3.5, color=GREEN, mfc=face, capsize=2,
                label=f"rough Bergomi, MC, {d:%d %b}")  # fmt: skip
    ax.plot(DAYS, first, ls, color=GREEN, lw=0.8, alpha=0.6)
ax.axhline(2.0, color=INK, lw=0.8, ls=":")
ax.text(2.2, 2.03, "Markov short end", fontsize=7.5, color=INK)
ax.set_title("SSR of SPX and of rough models fitted to each close", loc="left", fontsize=10)
ax = axes[1]
styles = {"fitted": (BLUE, "-"), "flat": (INK, "--"), "rising": (ORANGE, "-"),
          "falling": (GREEN, "-")}  # fmt: skip
for name, R in ratios.items():
    color, ls = styles[name]
    ax.plot(DAYS, R, ls, color=color, lw=1.2, label=f"{name} curve")
ax.axhline(heston.H + 1.5, color=INK, lw=0.8, ls=":", label=f"H + 3/2 = {heston.H + 1.5:.2f}")
ax.set_title(f"rough Heston of {latest:%d %b}, other forward variance curves", loc="left",
             fontsize=10)  # fmt: skip
for ax in axes:
    ax.set_xscale("log")
    ax.set_xticks([2, 9, 30, 93, 184, 365], ["2", "9", "30", "93", "184", "365"])
    ax.minorticks_off()
    ax.set_xlabel("days to expiry")
    ax.grid(color=GRID, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].legend(frameon=False, fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14))
axes[1].legend(frameon=False, fontsize=7, loc="upper right")
fig.suptitle(
    f"Skew-stickiness ratio in rough models (betas to {end}, 2 se bars, thin lines first order)",
    x=0.01,
    ha="left",
    fontsize=11,
)
fig.tight_layout()
fig.savefig(docs / "spx_ssr_rough.png")
