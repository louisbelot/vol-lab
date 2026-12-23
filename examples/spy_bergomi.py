import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vollab import bergomi as bg
from vollab import chains, essvi, rates, surface, svi, varswap
from vollab import rbergomi as rb

INK, BAND, GRID = "#52514e", "#d9d8d3", "#e3e2de"
COLORS = {
    "rough": "#eb6834",
    "one-factor": "#2a78d6",
    "two-factor": "#2f9e6e",
    "path-dependent": "#8a5cc2",
}
docs = Path(__file__).resolve().parent.parent / "docs" / "img"
DELTA = (0.05, 0.95)
MC = dict(n_steps=128, n_paths=40_000, seed=0)
PRICE = dict(n_steps=128, n_paths=200_000, seed=1)

chain = chains.load_snapshot(sys.argv[1]) if len(sys.argv) > 1 else chains.fetch_cboe("SPY")
curve = rates.bill_curve(chain.time.date(), max_age=np.inf)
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

starts = {
    "one-factor": (bg.OneFactor(eta=0.756, H=-0.364), -0.684),
    "two-factor": (bg.TwoFactor(eta=0.43, H=-0.497, eta_l=0.984), -0.685),
    "path-dependent": (bg.PathDependent(eta=0.0256, H=-1.276), -0.688),
}
models = {}
names = ["rough", *starts]
t0 = time.perf_counter()
models["rough"] = rb.calibrate(short, fv, backend="cpp", **MC)
m = models["rough"]
print(f"rough in {time.perf_counter() - t0:.0f}s: H={m.H:.4f} eta={m.eta:.3f} rho={m.rho:.3f}")
for name, (k0, rho0) in starts.items():
    t0 = time.perf_counter()
    models[name] = bg.calibrate(short, fv, k0, rho=rho0, backend="cpp", **MC)
    m = models[name]
    print(f"{name} in {time.perf_counter() - t0:.0f}s: {m.kernel} rho={m.rho:.3f}")


def vols(name, s, K):
    m = models[name]
    if name == "rough":
        kw = dict(estimator="mixed", antithetic=True, backend="cpp")
        return rb.smile(m, K / s.F, s.T, **PRICE, **kw).iv
    return bg.smile(m, K / s.F, s.T, **PRICE, backend="cpp").iv


def rmse(s, iv, ok):
    wt = surface.vol_weights(s)[ok]
    return 100 * np.sqrt(np.sum(wt * (iv - s.iv[ok]) ** 2) / wt.sum())


print("spread-weighted vol RMSE (points), 5 to 95 delta | puts beyond 5 delta")
print("days   " + " ".join(f"{n:>14s}" for n in names) + " |" + "".join(f"{n:>15s}" for n in names))
for s in short:
    row = []
    for band in (DELTA, (DELTA[1], 0.995)):
        ok = surface.delta_band(s, band)
        row.append(" ".join(f"{rmse(s, vols(n, s, s.K[ok]), ok):14.2f}" for n in names))
    print(f"{s.T * 365:5.1f}  " + " |".join(row))

near = [
    s for s in smiles if 2 / 365 <= s.T <= 0.5 and surface.delta_band(s, (0.25, 0.75)).sum() >= 5
]
Ts = np.array([s.T for s in near])


def skew(s, name):
    ok = surface.delta_band(s, (0.25, 0.75))
    iv = s.iv[ok] if name == "market" else vols(name, s, s.K[ok])
    return -np.polyfit(s.k[ok], iv, 2)[1]


skews = {n: np.array([skew(s, n) for s in near]) for n in ["market", *names]}
week = Ts * 365 <= 17
print("skew error vs market, 7 to 17 days and beyond 17 days (mean abs %)")
for n in names:
    rel = 100 * (skews[n] / skews["market"] - 1)
    slope = np.polyfit(np.log(Ts), np.log(skews[n]), 1)[0]
    print(
        f"{n:15s} {np.abs(rel[week]).mean():6.1f} {np.abs(rel[~week]).mean():6.1f}"
        f"  range {rel.min():6.1f} to {rel.max():5.1f}  log-log slope {slope:.3f}"
    )
print(f"market log-log slope {np.polyfit(np.log(Ts), np.log(skews['market']), 1)[0]:.3f}")

fig, axes = plt.subplots(2, 3, figsize=(12, 7.4), dpi=150)
for ax, s in zip(axes.flat, short[:5], strict=False):
    lo = max(s.k.min(), -1.0 * np.sqrt(s.T) - 0.1)
    hi = min(s.k.max(), 0.6 * np.sqrt(s.T) + 0.04)
    keep = (s.k >= lo) & (s.k <= hi)
    k = np.linspace(lo, hi, 41)
    bid = 100 * np.nan_to_num(s.iv_bid[keep])
    ax.fill_between(s.k[keep], bid, 100 * s.iv_ask[keep], color=BAND, lw=0, label="bid/ask")
    for n in names:
        ax.plot(k, 100 * vols(n, s, s.F * np.exp(k)), color=COLORS[n], lw=1.3, label=n)
    ax.set_title(f"{str(s.expiry)[:10]} ({round(s.T * 365)}d)", loc="left", fontsize=10)
    ax.set_ylim(0.9 * 100 * np.nanmin(s.iv[keep]), 1.05 * 100 * np.nanmax(s.iv_ask[keep]))
    ax.grid(True, color=GRID, lw=0.6)

ax = axes[1, 2]
days = Ts * 365
ax.loglog(days, skews["market"], "o", color=INK, ms=3, label="market")
for n in names:
    ax.loglog(days, skews[n], color=COLORS[n], lw=1.3, label=n)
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
    f"SPY ({stamp}): four Bergomi kernels calibrated to the {len(short)} expiries from "
    f"{round(short[0].T * 365)} to {round(short[-1].T * 365)} days, 5 to 95 delta",
    x=0.01,
    ha="left",
    fontsize=11,
    color=INK,
)
fig.tight_layout()
fig.savefig(docs / "spy_bergomi.png")
print("wrote docs/img/spy_bergomi.png")
