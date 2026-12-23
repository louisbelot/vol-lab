import time
from dataclasses import astuple, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullLocator

from vollab import calib, chains, heston, levy, rates, surface
from vollab import rough_heston as rh

COLORS = {
    "market": "#52514e",
    "Heston": "#2a78d6",
    "Bates": "#eb6834",
    "Kou": "#2f9e6e",
    "rough Heston": "#8a4fc7",
}
BAND, GRID, INK = "#c9c8c2", "#e3e2de", "#52514e"
docs = Path(__file__).resolve().parent.parent / "docs" / "img"
DELTA = (0.05, 0.95)

chain = chains.load_snapshot(chains.snapshots("SPY")[-1])
curve = rates.bill_curve(chain.time.date())
smiles = sorted(surface.surface(chain, rate=curve, american=True), key=lambda s: s.T)
stamp = chain.time.strftime("%Y-%m-%d %H:%M UTC")

picked = []
for d in (9, 13, 20, 27, 34, 47, 69, 104):
    i = min(range(len(smiles)), key=lambda i: abs(smiles[i].T * 365 - d))
    if i not in picked:
        picked.append(i)
short = [smiles[i] for i in picked]
print(
    f"spot {chain.spot}, quotes at {stamp}, {len(short)} expiries from "
    f"{short[0].T * 365:.0f} to {short[-1].T * 365:.0f} days"
)

fits = {}
t0 = time.perf_counter()
fits["Heston"] = h = heston.calibrate(short, delta=DELTA)
t_h = time.perf_counter() - t0


def cost(m):
    total = 0.0
    for s in short:
        ok = surface.delta_band(s, DELTA)
        wt = surface.vol_weights(s)[ok]
        err = np.nan_to_num(calib.model_vols(m, s.F, s.K[ok], s.T)) - s.iv[ok]
        total += np.sum(wt * err**2) / wt.sum()
    return total


lo_h, hi_h = heston.BOUNDS
t0 = time.perf_counter()
starts = [(0.5, -0.1, 0.1), (0.1, -0.3, 0.1), (2.0, -0.05, 0.05)]
tries = [
    calib.fit(
        lambda x: levy.Bates(*x),
        [*astuple(h), *jumps],
        ([*lo_h, 0.0, -0.6, 0.01], [*hi_h, 20.0, 0.2, 0.6]),
        short,
        DELTA,
    )
    for jumps in starts
]
for b in tries:
    print(f"Bates start: lam={b.lam:.3g} mu={b.mu:.3g} delta={b.delta:.3g} cost {cost(b):.3e}")
fits["Bates"] = min(tries, key=cost)
t_b = time.perf_counter() - t0

t0 = time.perf_counter()
fits["Kou"] = calib.fit(
    lambda x: levy.Kou(*x),
    [0.12, 2.0, 0.3, 20.0, 8.0],
    ([0.01, 0.0, 0.0, 1.5, 0.5], [1.0, 50.0, 1.0, 200.0, 200.0]),
    short,
    DELTA,
)
t_k = time.perf_counter() - t0

t0 = time.perf_counter()
rough = calib.fit(
    lambda x: rh.RoughHeston(*x, n_steps=100),
    [h.v0, 0.5, h.theta, 0.5, h.rho, 0.1],
    ([1e-4, 0.01, 1e-4, 0.01, -0.999, 0.01], [1.0, 10.0, 1.0, 3.0, 0.999, 0.49]),
    short,
    DELTA,
)
t_r = time.perf_counter() - t0
fits["rough Heston"] = replace(rough, n_steps=200)

for name, t in zip(fits, (t_h, t_b, t_k, t_r), strict=True):
    m = fits[name]
    fields = ", ".join(f"{k}={v:.4g}" for k, v in m.__dict__.items() if k != "n_steps")
    print(f"{name:13s} {t:6.1f}s  {fields}")

print("\nspread-weighted vol RMSE (points) between 5 and 95 delta")
print("days   n  " + " ".join(f"{name:>12s}" for name in fits))
for s in short:
    ok = surface.delta_band(s, DELTA)
    wt = surface.vol_weights(s)[ok]
    rmse = [
        100
        * np.sqrt(np.sum(wt * (calib.model_vols(m, s.F, s.K[ok], s.T) - s.iv[ok]) ** 2) / wt.sum())
        for m in fits.values()
    ]
    print(f"{s.T * 365:4.0f} {ok.sum():3d}  " + " ".join(f"{r:12.2f}" for r in rmse))

near = [
    s for s in smiles if 5 / 365 <= s.T <= 0.6 and surface.delta_band(s, (0.25, 0.75)).sum() >= 5
]
Ts = np.array([s.T for s in near])


def skew(s, iv):
    ok = surface.delta_band(s, (0.25, 0.75))
    return -np.polyfit(s.k[ok], iv[ok], 2)[1]


skews = {"market": np.array([skew(s, s.iv) for s in near])}
for name, m in fits.items():
    skews[name] = np.array([skew(s, calib.model_vols(m, s.F, s.K, s.T)) for s in near])
print("\nATM skew -d(vol)/d(ln K), quadratic fit between 25 and 75 delta")
print("days          " + " ".join(f"{T * 365:6.0f}" for T in Ts[::3]))
for name, v in skews.items():
    slope = np.polyfit(np.log(Ts), np.log(v), 1)[0]
    print(f"{name:13s} " + " ".join(f"{x:6.3f}" for x in v[::3]) + f"   slope {slope:.3f}")

fig, axes = plt.subplots(2, 2, figsize=(11, 8), dpi=150)
ax = axes[0, 0]
for name, v in skews.items():
    style = dict(ls="none", marker="o", ms=3.5) if name == "market" else dict(lw=1.6)
    ax.plot(365 * Ts, v, color=COLORS[name], label=name, **style)
ax.set_xscale("log")
ax.set_yscale("log")
ax.yaxis.set_major_locator(FixedLocator([0.3, 0.4, 0.6, 1.0, 1.5, 2.0]))
ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
ax.yaxis.set_minor_locator(NullLocator())
ax.xaxis.set_major_locator(FixedLocator([10, 20, 50, 100, 150]))
ax.xaxis.set_major_formatter(FormatStrFormatter("%d"))
ax.xaxis.set_minor_locator(NullLocator())
ax.set_xlabel("days to expiry")
ax.set_ylabel("ATM skew  -d vol / d ln K")
ax.set_title("ATM skew term structure (log-log)", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=9)

for ax, s in zip(axes.flat[1:], [short[0], short[3], short[-1]], strict=True):
    lo = max(s.k.min(), -1.1 * np.sqrt(s.T) - 0.08)
    hi = min(s.k.max(), 0.5 * np.sqrt(s.T) + 0.03)
    keep = (s.k >= lo) & (s.k <= hi)
    k = np.linspace(lo, hi, 121)
    ax.fill_between(
        s.k[keep],
        100 * np.nan_to_num(s.iv_bid[keep]),
        100 * s.iv_ask[keep],
        color=BAND,
        lw=0,
        label="bid/ask",
    )
    for name, m in fits.items():
        ax.plot(
            k,
            100 * calib.model_vols(m, s.F, s.F * np.exp(k), s.T),
            color=COLORS[name],
            lw=1.4,
            label=name,
        )
    ax.set_title(f"{str(s.expiry)[:10]} ({round(s.T * 365)}d)", loc="left", fontsize=10)
    ax.set_xlabel("ln(K / F)")
    ax.set_ylabel("implied vol (%)")
    ax.plot(s.k[keep], 100 * s.iv[keep], ".", color=INK, ms=2, label="mid")
    ax.set_ylim(0.9 * 100 * np.nanmin(s.iv[keep]), 1.05 * 100 * np.nanmax(s.iv_ask[keep]))
for ax in axes.flat:
    ax.grid(True, color=GRID, lw=0.6, which="both")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
quotes = dict(zip(*axes[0, 1].get_legend_handles_labels()[::-1], strict=True))
axes[0, 1].legend(
    [quotes["mid"], quotes["bid/ask"]],
    ["mid", "bid/ask"],
    frameon=False,
    fontsize=9,
    loc="upper right",
)
fig.suptitle(
    f"SPY ({stamp}): Heston, Bates, Kou and rough Heston fitted to {len(short)} expiries "
    f"from {short[0].T * 365:.0f} to {short[-1].T * 365:.0f} days",
    x=0.01,
    ha="left",
    fontsize=11,
    color=INK,
)
fig.tight_layout()
fig.savefig(docs / "spy_jumps.png")
print("wrote docs/img/spy_jumps.png")
