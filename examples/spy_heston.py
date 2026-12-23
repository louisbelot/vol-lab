import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ndtr, ndtri

from vollab import calib, chains, essvi, heston, rates, surface, svi

BLUE, ORANGE, BAND, GRID, INK = "#2a78d6", "#eb6834", "#d9d8d3", "#e3e2de", "#52514e"
docs = Path(__file__).resolve().parent.parent / "docs" / "img"
DELTA = (0.05, 0.95)

chain = chains.fetch_cboe("SPY")
curve = rates.bill_curve(chain.time.date())
smiles = sorted(surface.surface(chain, rate=curve, american=True), key=lambda s: s.T)
fits = [svi.fit_smile(s, no_butterfly=True) for s in smiles]
ext = essvi.fit(smiles, fits)
stamp = chain.time.strftime("%Y-%m-%d %H:%M UTC")

t0 = time.perf_counter()
h = heston.calibrate(smiles, delta=DELTA)
elapsed = time.perf_counter() - t0
print(f"spot {chain.spot}, {len(smiles)} expiries, quotes at {stamp}")
print(
    f"calibrated in {elapsed:.1f}s: v0={h.v0:.4f} kappa={h.kappa:.3f} theta={h.theta:.4f} "
    f"xi={h.xi:.3f} rho={h.rho:.3f}"
)
print(f"Feller 2 kappa theta - xi^2 = {h.feller:.3f}")


def band(s):
    sd = s.iv * np.sqrt(s.T)
    d = ndtr(-s.k / sd + 0.5 * sd)
    return (d >= DELTA[0]) & (d <= DELTA[1])


print("expiry        T      n   heston  essvi   (spread-weighted vol RMSE inside the band)")
for s in smiles:
    ok = band(s)
    wt = surface.vol_weights(s)[ok]
    err_h = calib.model_vols(h, s.F, s.K[ok], s.T) - s.iv[ok]
    err_e = np.sqrt(ext.w(s.k[ok], s.T) / s.T) - s.iv[ok]
    rmse = [100 * np.sqrt(np.sum(wt * e**2) / wt.sum()) for e in (err_h, err_e)]
    print(f"{str(s.expiry)[:10]}  {s.T:.3f}  {ok.sum():4d}  {rmse[0]:6.2f} {rmse[1]:6.2f}")

picked = []
for d in (7, 30, 85, 180, 330, 800):
    i = min(range(len(smiles)), key=lambda i: abs(smiles[i].T * 365 - d))
    if i not in picked:
        picked.append(i)

fig, axes = plt.subplots(2, 3, figsize=(12, 7), dpi=150)
for ax, i in zip(axes.flat, picked, strict=False):
    s = smiles[i]
    lo = max(s.k.min(), -1.2 * np.sqrt(s.T) - 0.15)
    keep = s.k >= lo
    k = np.linspace(lo, s.k.max(), 300)
    bid = 100 * np.nan_to_num(s.iv_bid[keep])
    ax.fill_between(s.k[keep], bid, 100 * s.iv_ask[keep], color=BAND, lw=0, label="bid/ask")
    ax.plot(s.k[keep], 100 * s.iv[keep], ".", color=INK, ms=2, label="mid")
    ax.plot(k, 100 * np.sqrt(ext.w(k, s.T) / s.T), "--", color=ORANGE, lw=1.4, label="eSSVI")
    vol = calib.model_vols(h, s.F, s.F * np.exp(k), s.T)
    ax.plot(k, 100 * vol, color=BLUE, lw=1.6, label="Heston")
    atm = float(np.interp(0.0, s.k, s.iv)) * np.sqrt(s.T)
    for d in DELTA:
        ax.axvline(-atm * ndtri(d) + 0.5 * atm * atm, color=INK, lw=0.8, ls=":")
    ax.set_title(f"{str(s.expiry)[:10]} ({round(s.T * 365)}d)", loc="left", fontsize=10)
    ax.set_ylim(0.9 * 100 * np.nanmin(s.iv[keep]), 1.05 * 100 * np.nanmax(s.iv_ask[keep]))
    ax.grid(True, color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
for ax in axes[1]:
    ax.set_xlabel("ln(K / F)")
for ax in axes[:, 0]:
    ax.set_ylabel("implied vol (%)")
axes[0, 0].legend(frameon=False, loc="upper right", fontsize=9)
fig.suptitle(
    f"SPY ({stamp}): one Heston model for every expiry, calibrated on quotes between 5 and "
    "95 delta (dotted lines, placed at the ATM vol)",
    x=0.01,
    ha="left",
    fontsize=11,
    color=INK,
)
fig.tight_layout()
fig.savefig(docs / "spy_heston.png")
print("wrote docs/img/spy_heston.png")
