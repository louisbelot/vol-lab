import json
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vollab import bergomi as bg
from vollab import calib, chains, heston, joint, rates, surface, varswap, vix, vixopt
from vollab import quintic as qn
from vollab import rbergomi as rb
from vollab.chains import NEW_YORK

INK, BAND, GRID = "#52514e", "#d9d8d3", "#e3e2de"
COLORS = {
    "Heston": "#8a5cc2",
    "rough Bergomi": "#eb6834",
    "two-factor Bergomi": "#2a78d6",
    "quintic OU, joint": "#2f9e6e",
}
docs = Path(__file__).resolve().parent.parent / "docs" / "img"
DELTA = (0.05, 0.95)
BAND_VIX = (0.8, 2.5)
MC = dict(n_steps=128, n_paths=40_000, seed=0)
PRICE = dict(n_steps=128, n_paths=200_000, seed=1)

spx_path, vix_path = chains.close_pairs("_SPX", "_VIX")[0]
payload = json.loads(spx_path.read_text())
close = datetime.fromisoformat(payload["data"]["last_trade_time"])
close = close.replace(second=0, tzinfo=NEW_YORK)
chain = replace(chains.parse_cboe(payload), time=close)
curve = rates.bill_curve(close.date(), max_age=np.inf)
minutes, W = vix.total_variance(vix.strips(payload), close, curve, vix.monthly)
fv = varswap.ForwardVariance(np.asarray(minutes) / vix.MINUTES_PER_YEAR, np.asarray(W))

smiles = surface.surface(chain, rate=curve)
spx = [min(smiles, key=lambda s: abs(s.T * 365 - d)) for d in (14, 42, 70, 105)]
vxo = vix.strips(json.loads(vix_path.read_text()))
vixs = []
for e in sorted((e for e in vxo if e.root == "VIX"), key=lambda e: e.settle)[:3]:
    r = float(curve(e.minutes(close) / vix.MINUTES_PER_YEAR))
    vixs.append(vixopt.smile(vxo[e], e, close, r))
print(f"SPX {chain.spot:.2f} and VIX options at {close:%Y-%m-%d %H:%M} New York")
print("SPX slices (days):", ", ".join(f"{s.T * 365:.1f}" for s in spx))
print("VIX expiries:", ", ".join(f"{s.expiry.day} ({s.T * 365:.1f}d)" for s in vixs))

models = {}
t0 = time.perf_counter()
models["Heston"] = heston.calibrate(spx)
h = models["Heston"]
print(
    f"Heston on SPX in {time.perf_counter() - t0:.0f}s: v0={h.v0:.4f} kappa={h.kappa:.2f} "
    f"theta={h.theta:.4f} xi={h.xi:.2f} rho={h.rho:.3f}"
)
t0 = time.perf_counter()
models["rough Bergomi"] = rb.calibrate(spx, fv, backend="cpp", **MC)
m = models["rough Bergomi"]
print(
    f"rough Bergomi on SPX in {time.perf_counter() - t0:.0f}s: "
    f"H={m.H:.4f} eta={m.eta:.3f} rho={m.rho:.3f}"
)
t0 = time.perf_counter()
start = bg.TwoFactor(eta=0.43, H=-0.497, eta_l=0.984)
models["two-factor Bergomi"] = bg.calibrate(spx, fv, start, rho=-0.685, backend="cpp", **MC)
m = models["two-factor Bergomi"]
k = m.kernel
print(
    f"two-factor Bergomi on SPX in {time.perf_counter() - t0:.0f}s: eta={k.eta:.3f} "
    f"H={k.H:.3f} eta_l={k.eta_l:.3f} rho={m.rho:.3f}"
)
t0 = time.perf_counter()
paper = qn.Quintic(fv, -0.7001, 0.141, (0.7558, 1.0, 0.0885, 0.4421))
fit = joint.fit_quintic(spx, vixs, fv, paper, band=BAND_VIX, backend="cpp")
models["quintic OU, joint"] = q = fit.model
print(
    f"quintic OU on SPX and VIX in {time.perf_counter() - t0:.0f}s ({fit.evals} evaluations): "
    f"rho={q.rho:.3f} H={q.H:.3f} alpha=({', '.join(f'{a:.3f}' for a in q.alpha)})"
)
print(
    "  forward variance factors on the first knots: "
    + ", ".join(f"{f:.3f}" for f in fit.factors)
)


def spx_vols(name, s):
    m = models[name]
    x = s.K / s.F
    if name == "Heston":
        return calib.model_vols(m, 1.0, x, s.T)
    if name == "rough Bergomi":
        kw = dict(estimator="mixed", antithetic=True, backend="cpp")
        return rb.smile(m, x, s.T, **PRICE, **kw).iv
    if name == "two-factor Bergomi":
        return bg.smile(m, x, s.T, **PRICE, backend="cpp").iv
    return qn.smiles(m, [x], [s.T], PRICE["n_paths"], seed=1, backend="cpp")[0].iv


spx_iv = {n: [spx_vols(n, s) for s in spx] for n in models}
vix_fits = {n: [joint.vix_fit(models[n], s, BAND_VIX) for s in vixs] for n in models}

print()
print("SPX: vol RMSE in points inside 5 to 95 delta")
print(f"{'days':>6} " + " ".join(f"{n:>19s}" for n in models))
for i, s in enumerate(spx):
    ok = surface.delta_band(s, DELTA)
    row = " ".join(f"{joint.rmse(spx_iv[n][i][ok], s.iv[ok]):19.2f}" for n in models)
    print(f"{s.T * 365:6.1f} {row}")

print()
print(f"VIX: futures and smile RMSE in vol points for K/F in {BAND_VIX}")
print(f"{'expiry':>10} {'market':>7} " + " ".join(f"{n:>19s}" for n in models))
for i, s in enumerate(vixs):
    ok = joint.vix_band(s, BAND_VIX)
    fut = " ".join(f"{vix_fits[n][i].future:19.2f}" for n in models)
    err = " ".join(f"{joint.rmse(vix_fits[n][i].iv, s.mid[ok]):19.1f}" for n in models)
    print(f"{s.expiry.day:%Y-%m-%d} {s.F:7.2f} {fut}")
    print(f"{'':>10} {'':>7} {err}")

fig, axes = plt.subplots(2, 4, figsize=(16, 7.6), dpi=150)
for ax, s, i in zip(axes[0], spx, range(4), strict=True):
    ok = surface.delta_band(s, DELTA)
    k = s.k[ok]
    ax.fill_between(k, 100 * s.iv_bid[ok], 100 * s.iv_ask[ok], color=BAND, lw=0, label="bid-ask")
    ax.plot(k[::4], 100 * s.iv[ok][::4], ".", color=INK, ms=2.5, label="market mid")
    for n, c in COLORS.items():
        ax.plot(k, 100 * spx_iv[n][i][ok], color=c, lw=1.3, label=n)
    ax.set_title(f"SPX {s.T * 365:.0f} days", loc="left", fontsize=10)
    ax.set_xlabel("log(K / F)")
axes[0, 0].set_ylabel("implied vol (%)")
axes[0, 0].legend(frameon=False, fontsize=7.5, loc="upper right")
for ax, s, i in zip(axes[1], vixs, range(3), strict=False):
    ok = joint.vix_band(s, BAND_VIX)
    K = s.K[ok]
    ax.fill_between(K, 100 * s.bid[ok], 100 * s.ask[ok], color=BAND, lw=0)
    ax.plot(K, 100 * s.mid[ok], ".", color=INK, ms=2.5)
    for n, c in COLORS.items():
        f = vix_fits[n][i]
        ax.plot(K, 100 * f.iv, color=c, lw=1.3)
        ax.axvline(f.future, color=c, lw=0.8, ls=":")
    ax.axvline(s.F, color=INK, lw=1.0, ls="--")
    ax.set_title(f"VIX {s.expiry.day:%d %b}, {s.T * 365:.0f} days", loc="left", fontsize=10)
    ax.set_xlabel("VIX strike (futures dotted, market dashed)")
axes[1, 0].set_ylabel("Black implied vol of VIX (%)")
ax = axes[1, 3]
days = [s.T * 365 for s in vixs]
ax.plot(days, [s.F for s in vixs], "o--", color=INK, ms=5, label="market (parity)")
for n, c in COLORS.items():
    ax.plot(days, [f.future for f in vix_fits[n]], "o-", color=c, ms=4, lw=1.2, label=n)
ax.set_title("VIX futures", loc="left", fontsize=10)
ax.set_xlabel("days")
ax.set_ylabel("VIX points")
ax.legend(frameon=False, fontsize=7.5)
for ax in axes.ravel():
    ax.grid(color=GRID, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle(
    f"SPX and VIX on {close.day} {close:%B %Y}: three models fitted to SPX alone, "
    "and the quintic OU fitted to both",
    x=0.01,
    ha="left",
    fontsize=11,
)
fig.tight_layout()
fig.savefig(docs / "spx_vix_joint.png")
