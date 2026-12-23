import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vollab import chains, rates, sabr, surface, svi

BLUE, ORANGE, GREEN, INK = "#2a78d6", "#eb6834", "#3a9a5b", "#52514e"
BAND, GRID = "#d9d8d3", "#e3e2de"
docs = Path(__file__).resolve().parent.parent / "docs" / "img"

chain = chains.fetch_cboe("SPY")
curve = rates.bill_curve(chain.time.date())
smiles = sorted(surface.surface(chain, rate=curve, american=True), key=lambda s: s.T)
stamp = chain.time.strftime("%Y-%m-%d %H:%M UTC")


def rmse(s, vol):
    wt = surface.vol_weights(s)
    ok = np.isfinite(wt)
    return 100 * np.sqrt(np.sum(wt[ok] * (vol[ok] - s.iv[ok]) ** 2) / wt[ok].sum())


t0 = time.perf_counter()
fits = {b: [sabr.calibrate(s, b) for s in smiles] for b in (1.0, 0.5)}
elapsed = time.perf_counter() - t0
svis = [svi.fit_smile(s, no_butterfly=True) for s in smiles]
print(f"spot {chain.spot}, {len(smiles)} expiries, quotes at {stamp}")
print(f"{2 * len(smiles)} SABR fits in {elapsed:.1f}s")
print("expiry        T      n    rho     nu  nu*sqrtT  alpha   b=1   b=.5   svi  (weighted RMSE)")
for s, p, q, f in zip(smiles, fits[1.0], fits[0.5], svis, strict=True):
    errs = [rmse(s, m.vol(s.F, s.K, s.T)) for m in (p, q)] + [rmse(s, np.sqrt(f.w(s.k) / s.T))]
    print(
        f"{str(s.expiry)[:10]}  {s.T:.3f}  {len(s.K):4d}  {p.rho:+.2f}  {p.nu:5.2f}  "
        f"{p.nu * np.sqrt(s.T):6.2f}  {p.alpha:.3f}  " + "  ".join(f"{e:4.2f}" for e in errs)
    )

picked = []
for d in (7, 30, 85, 180, 330, 800):
    i = min(range(len(smiles)), key=lambda i: abs(smiles[i].T * 365 - d))
    if i not in picked:
        picked.append(i)

fig, axes = plt.subplots(2, 3, figsize=(12, 7), dpi=150)
for ax, i in zip(axes.flat, picked, strict=False):
    s, p, f = smiles[i], fits[1.0][i], svis[i]
    lo = max(s.k.min(), -1.2 * np.sqrt(s.T) - 0.15)
    keep = s.k >= lo
    k = np.linspace(lo, s.k.max(), 300)
    bid = 100 * np.nan_to_num(s.iv_bid[keep])
    ax.fill_between(s.k[keep], bid, 100 * s.iv_ask[keep], color=BAND, lw=0, label="bid/ask")
    ax.plot(s.k[keep], 100 * s.iv[keep], ".", color=INK, ms=2, label="mid")
    ax.plot(k, 100 * np.sqrt(f.w(k) / s.T), "--", color=ORANGE, lw=1.4, label="SVI")
    ax.plot(k, 100 * p.vol(s.F, s.F * np.exp(k), s.T), color=BLUE, lw=1.6, label="SABR")
    ax.set_title(
        f"{str(s.expiry)[:10]} ({round(s.T * 365)}d)  rho {p.rho:+.2f}  nu {p.nu:.2f}",
        loc="left",
        fontsize=10,
    )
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
    f"SPY ({stamp}): SABR with beta = 1 fitted per expiry, ATM vol matched exactly",
    x=0.01,
    ha="left",
    fontsize=11,
    color=INK,
)
fig.tight_layout()
fig.savefig(docs / "spy_sabr.png")

T = np.array([s.T for s in smiles])
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), dpi=150)
for b, color, marker in ((1.0, BLUE, "o"), (0.5, GREEN, "s")):
    rho = [p.rho for p in fits[b]]
    nu = [p.nu * np.sqrt(t) for p, t in zip(fits[b], T, strict=True)]
    axes[0].plot(T, rho, marker=marker, color=color, lw=1.2, ms=3.5, label=f"beta = {b:g}")
    axes[1].plot(T, nu, marker=marker, color=color, lw=1.2, ms=3.5, label=f"beta = {b:g}")
axes[0].set_ylabel("rho")
axes[1].set_ylabel("nu * sqrt(T)")
axes[1].set_ylim(bottom=0.0)
for ax in axes:
    ax.set_xscale("log")
    ax.set_xlabel("T (years, log scale)")
    ax.grid(True, color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
axes[0].legend(frameon=False, loc="lower left")
fig.suptitle(
    f"SPY ({stamp}): fitted SABR parameters by expiry",
    x=0.01,
    ha="left",
    fontsize=11,
    color=INK,
)
fig.tight_layout()
fig.savefig(docs / "spy_sabr_terms.png")
print("wrote docs/img/spy_sabr.png and docs/img/spy_sabr_terms.png")
