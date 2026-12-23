import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vollab import bergomi as bg
from vollab import chains, essvi, rates, surface, svi, varswap
from vollab import rbergomi as rb

INK, GRID = "#52514e", "#e3e2de"
COLORS = {"rough": "#eb6834", "one-factor": "#2a78d6", "two-factor": "#2f9e6e"}
docs = Path(__file__).resolve().parent.parent / "docs" / "img"
MC = dict(n_steps=256, n_paths=40_000, seed=0)
PRICE = dict(n_steps=256, n_paths=200_000, seed=1)

chain = chains.load_snapshot(sys.argv[1]) if len(sys.argv) > 1 else chains.fetch_cboe("SPY")
curve = rates.bill_curve(chain.time.date(), max_age=np.inf)
smiles = sorted(surface.surface(chain, rate=curve, american=True), key=lambda s: s.T)
ext = essvi.fit(smiles, [svi.fit_smile(s, no_butterfly=True) for s in smiles])
stamp = chain.time.strftime("%Y-%m-%d %H:%M UTC")

picked = []
for d in (7, 14, 30, 60, 90, 180, 270, 365, 540, 730):
    i = min(range(len(smiles)), key=lambda i: abs(smiles[i].T * 365 - d))
    if i not in picked:
        picked.append(i)
fit = [smiles[i] for i in picked]
fv = varswap.from_surface(ext.w, [s.T for s in fit])
print(f"spot {chain.spot}, quotes at {stamp}, {len(fit)} expiries")

models = {}
t0 = time.perf_counter()
models["rough"] = m = rb.calibrate(fit, fv, backend="cpp", **MC)
print(f"rough in {time.perf_counter() - t0:.0f}s: H={m.H:.4f} eta={m.eta:.3f} rho={m.rho:.3f}")
starts = {
    "one-factor": (bg.OneFactor(eta=3.77, H=0.25), -0.62),
    "two-factor": (bg.TwoFactor(eta=3.77, H=0.25, eta_l=0.5), -0.62),
}
for name, (k0, rho0) in starts.items():
    t0 = time.perf_counter()
    models[name] = m = bg.calibrate(fit, fv, k0, rho=rho0, backend="cpp", **MC)
    print(f"{name} in {time.perf_counter() - t0:.0f}s: {m.kernel} rho={m.rho:.3f}")
names = list(models)


def vols(name, s, K):
    m = models[name]
    if name == "rough":
        kw = dict(estimator="mixed", antithetic=True, backend="cpp")
        return rb.smile(m, K / s.F, s.T, **PRICE, **kw).iv
    return bg.smile(m, K / s.F, s.T, **PRICE, backend="cpp").iv


err = {n: [] for n in names}
print("days   " + " ".join(f"{n:>11s}" for n in names))
for s in fit:
    ok = surface.delta_band(s, (0.05, 0.95))
    wt = surface.vol_weights(s)[ok]
    for n in names:
        e = vols(n, s, s.K[ok]) - s.iv[ok]
        err[n].append(100 * np.sqrt(np.sum(wt * e**2) / wt.sum()))
    print(f"{s.T * 365:5.0f}  " + " ".join(f"{err[n][-1]:11.2f}" for n in names))
for n in names:
    print(f"{n:11s} mean RMSE {np.mean(err[n]):.2f}")

near = [
    s for s in smiles if 2 / 365 <= s.T <= 2.1 and surface.delta_band(s, (0.25, 0.75)).sum() >= 5
]
Ts = np.array([s.T for s in near])


def skew(s, name):
    ok = surface.delta_band(s, (0.25, 0.75))
    iv = s.iv[ok] if name == "market" else vols(name, s, s.K[ok])
    return -np.polyfit(s.k[ok], iv, 2)[1]


skews = {n: np.array([skew(s, n) for s in near]) for n in ["market", *names]}
for n in names:
    rel = 100 * (skews[n] / skews["market"] - 1)
    print(
        f"{n:11s} skew error mean abs {np.abs(rel).mean():5.1f}%, "
        f"under 30d {np.abs(rel[Ts < 30 / 365]).mean():5.1f}%, "
        f"over 180d {np.abs(rel[Ts > 0.5]).mean():5.1f}%"
    )

fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6), dpi=150)
days = np.array([s.T * 365 for s in fit])
for n in names:
    a1.plot(days, err[n], "o-", color=COLORS[n], lw=1.3, ms=3.5, label=n)
a1.set_xscale("log")
a1.set_title("Spread-weighted vol RMSE, 5 to 95 delta (vol points)", loc="left", fontsize=10)
a1.set_ylim(0, None)
a2.loglog(Ts * 365, skews["market"], "o", color=INK, ms=3, label="market")
for n in names:
    a2.loglog(Ts * 365, skews[n], color=COLORS[n], lw=1.3, label=n)
a2.set_title("ATM skew: -slope at k = 0 of a quadratic, 25 to 75 delta", loc="left", fontsize=10)
yt = [0.1, 0.2, 0.5, 1, 2]
a2.set_yticks(yt, [str(t) for t in yt])
a2.yaxis.set_minor_formatter(plt.NullFormatter())
ticks = [7, 14, 30, 60, 90, 180, 365, 730]
for ax in (a1, a2):
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel("days to expiry")
    ax.grid(True, color=GRID, lw=0.6)
    ax.legend(frameon=False, fontsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
fig.suptitle(
    f"SPY ({stamp}): rough, one-factor and two-factor Bergomi calibrated to {len(fit)} "
    f"expiries from {round(days[0])} to {round(days[-1])} days",
    x=0.01,
    ha="left",
    fontsize=11,
    color=INK,
)
fig.tight_layout()
fig.savefig(docs / "spy_bergomi_term.png")
print("wrote docs/img/spy_bergomi_term.png")
