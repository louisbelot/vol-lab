import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ndtri

from vollab import calib, chains, essvi, heston, rates, surface, svi, varswap
from vollab import rbergomi as rb

BLUE, ORANGE, GREEN, BAND, GRID, INK = (
    "#2a78d6",
    "#eb6834",
    "#2f9e6e",
    "#d9d8d3",
    "#e3e2de",
    "#52514e",
)
docs = Path(__file__).resolve().parent.parent / "docs" / "img"
DELTA = (0.05, 0.95)
MC = dict(n_steps=128, n_paths=40_000, seed=0, backend="cpp")

chain = chains.fetch_cboe("SPY")
curve = rates.bill_curve(chain.time.date())
smiles = sorted(surface.surface(chain, rate=curve, american=True), key=lambda s: s.T)
ext = essvi.fit(smiles, [svi.fit_smile(s, no_butterfly=True) for s in smiles])
stamp = chain.time.strftime("%Y-%m-%d %H:%M UTC")

picked = []
for d in (7, 14, 21, 30, 45, 60, 90):
    i = min(range(len(smiles)), key=lambda i: abs(smiles[i].T * 365 - d))
    if i not in picked:
        picked.append(i)
short = [smiles[i] for i in picked]
fv = varswap.from_surface(ext.w, [s.T for s in short])
print(f"spot {chain.spot}, quotes at {stamp}")
print("days  " + " ".join(f"{s.T * 365:6.1f}" for s in short))
print("xi    " + " ".join(f"{x:6.4f}" for x in fv.xi))
print(
    "vs vol" + " ".join(f"{100 * np.sqrt(w / s.T):6.2f}" for w, s in zip(fv.W, short, strict=True))
)

t0 = time.perf_counter()
m = rb.calibrate(short, fv, **MC)
t_rb = time.perf_counter() - t0
t0 = time.perf_counter()
h = heston.calibrate(short, delta=DELTA)
t_h = time.perf_counter() - t0
print(f"rough Bergomi in {t_rb:.1f}s: H={m.H:.4f} eta={m.eta:.3f} rho={m.rho:.3f}")
print(
    f"Heston in {t_h:.1f}s: v0={h.v0:.4f} kappa={h.kappa:.3f} theta={h.theta:.4f} "
    f"xi={h.xi:.3f} rho={h.rho:.3f}"
)


def rb_vols(s, K):
    kw = dict(MC, n_paths=200_000, seed=1)
    return rb.smile(m, K / s.F, s.T, estimator="mixed", antithetic=True, **kw).iv


print("expiry       days   band: n  heston rbergomi   put wing: n  heston rbergomi")
for s in short:
    row = [f"{str(s.expiry)[:10]}  {s.T * 365:5.1f}"]
    for lo, hi in (DELTA, (DELTA[1], 0.995)):
        ok = surface.delta_band(s, (lo, hi))
        wt = surface.vol_weights(s)[ok]
        model = (calib.model_vols(h, s.F, s.K[ok], s.T), rb_vols(s, s.K[ok]))
        errs = [v - s.iv[ok] for v in model]
        rmse = [100 * np.sqrt(np.sum(wt * e**2) / wt.sum()) for e in errs]
        row.append(f"{ok.sum():9d}  {rmse[0]:6.2f} {rmse[1]:8.2f}")
    print("  ".join(row))

near = [
    s for s in smiles if 2 / 365 <= s.T <= 0.5 and surface.delta_band(s, (0.25, 0.75)).sum() >= 5
]
Ts = np.array([s.T for s in near])


def skew(s, iv):
    ok = surface.delta_band(s, (0.25, 0.75))
    return -np.polyfit(s.k[ok], iv(s, ok), 2)[1]


skews = {
    "market": [skew(s, lambda s, ok: s.iv[ok]) for s in near],
    "Heston": [skew(s, lambda s, ok: calib.model_vols(h, s.F, s.K[ok], s.T)) for s in near],
    "rough Bergomi": [skew(s, lambda s, ok: rb_vols(s, s.K[ok])) for s in near],
}
print("days          " + " ".join(f"{T * 365:6.1f}" for T in Ts[::3]))
for name, v in skews.items():
    print(f"{name:13s} " + " ".join(f"{x:6.3f}" for x in v[::3]))
for name, v in skews.items():
    print(f"{name:13s} log-log slope {np.polyfit(np.log(Ts), np.log(v), 1)[0]:.3f}")

fig, axes = plt.subplots(2, 3, figsize=(12, 7), dpi=150)
for ax, s in zip(axes.flat, short[:5], strict=False):
    lo = max(s.k.min(), -1.0 * np.sqrt(s.T) - 0.1)
    hi = min(s.k.max(), 0.6 * np.sqrt(s.T) + 0.04)
    keep = (s.k >= lo) & (s.k <= hi)
    k = np.linspace(lo, hi, 41)
    bid = 100 * np.nan_to_num(s.iv_bid[keep])
    ax.fill_between(s.k[keep], bid, 100 * s.iv_ask[keep], color=BAND, lw=0, label="bid/ask")
    ax.plot(s.k[keep], 100 * s.iv[keep], ".", color=INK, ms=2, label="mid")
    ax.plot(
        k, 100 * calib.model_vols(h, s.F, s.F * np.exp(k), s.T), color=BLUE, lw=1.4, label="Heston"
    )
    ax.plot(k, 100 * rb_vols(s, s.F * np.exp(k)), color=ORANGE, lw=1.6, label="rough Bergomi")
    atm = float(np.interp(0.0, s.k, s.iv)) * np.sqrt(s.T)
    for d in DELTA:
        ax.axvline(-atm * ndtri(d) + 0.5 * atm * atm, color=INK, lw=0.8, ls=":")
    ax.set_title(f"{str(s.expiry)[:10]} ({round(s.T * 365)}d)", loc="left", fontsize=10)
    ax.set_ylim(0.9 * 100 * np.nanmin(s.iv[keep]), 1.05 * 100 * np.nanmax(s.iv_ask[keep]))
    ax.grid(True, color=GRID, lw=0.6)

ax = axes[1, 2]
days = Ts * 365
for (name, v), color, style in zip(
    skews.items(), (INK, BLUE, ORANGE), (dict(ls="", marker="o", ms=3), {}, {}), strict=True
):
    ax.loglog(days, v, color=color, label=name, **style)
ax.set_title("ATM skew: -slope at k = 0 of a quadratic, 25 to 75 delta", loc="left", fontsize=9)
ax.set_xlabel("days to expiry")
ticks = [5, 10, 20, 50, 100, 180]
ax.set_xticks(ticks, [str(t) for t in ticks])
ax.xaxis.set_minor_formatter(plt.NullFormatter())
ax.yaxis.set_minor_formatter(plt.NullFormatter())
yt = [0.3, 0.5, 1, 2]
ax.set_yticks(yt, [str(t) for t in yt])
ax.set_xlim(5, 200)
ax.set_ylim(0.3, 2.5)
ax.grid(True, color=GRID, lw=0.6)
ax.legend(frameon=False, fontsize=8)

for ax in axes.flat:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
for ax in axes[1, :2]:
    ax.set_xlabel("ln(K / F)")
for ax in axes[:, 0]:
    ax.set_ylabel("implied vol (%)")
axes[0, 0].legend(frameon=False, loc="upper right", fontsize=8)
fig.suptitle(
    f"SPY ({stamp}): Heston and rough Bergomi calibrated to the {len(short)} expiries from "
    f"{round(short[0].T * 365)} to {round(short[-1].T * 365)} days, 5 to 95 delta",
    x=0.01,
    ha="left",
    fontsize=11,
    color=INK,
)
fig.tight_layout()
fig.savefig(docs / "spy_rbergomi.png")
print("wrote docs/img/spy_rbergomi.png")
