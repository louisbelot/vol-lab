import json
import time
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vollab import chains, joint, rates, surface, varswap, vix, vixopt
from vollab import rbergomi2 as r2

INK, BAND, GRID = "#52514e", "#d9d8d3", "#e3e2de"
COLORS = {
    "rough Bergomi": "#eb6834",
    "two-factor rough Bergomi": "#2a78d6",
    "two-factor, own H2": "#1f9e6e",
}
STYLE = {"two-factor, own H2": (0, (4, 2))}
docs = Path(__file__).resolve().parent.parent / "docs" / "img"
DELTA = (0.05, 0.95)
BAND_VIX = (0.8, 2.5)
MC = dict(n_steps=96, n_paths=20_000, seed=0)
PRICE = dict(n_steps=128, n_paths=200_000, seed=1)
ONE_FACTOR = ("eta", "rho", "chi", "b")
RHO3_MIN = 0.1
ARRAYS = ("K", "iv", "iv_bid", "iv_ask", "call_bid", "call_ask")


def thin(s, n=4):
    return replace(s, **{a: getattr(s, a)[::n] for a in ARRAYS})


def session(spx_path, vix_path):
    payload = json.loads(spx_path.read_text())
    close = chains.last_trade(spx_path)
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
    return close, spx, vixs, fv


def score(m, spx, vixs):
    out = []
    for s in spx:
        ok = surface.delta_band(s, DELTA)
        iv = r2.smile(m, s.K / s.F, s.T, **PRICE).iv
        out.append((iv, joint.rmse(iv[ok], s.iv[ok])))
    fits = [joint.vix_fit(m, s, BAND_VIX, n_qmc=2**15) for s in vixs]
    vix_err = [
        joint.rmse(f.iv, s.mid[joint.vix_band(s, BAND_VIX)])
        for f, s in zip(fits, vixs, strict=True)
    ]
    return out, fits, vix_err


rows = []
for spx_path, vix_path in chains.close_pairs("_SPX", "_VIX"):
    close, spx, vixs, fv = session(spx_path, vix_path)
    print(
        f"{close:%Y-%m-%d %H:%M} New York: SPX {', '.join(f'{s.T * 365:.0f}' for s in spx)} days,"
        f" VIX {', '.join(f'{s.T * 365:.0f}' for s in vixs)} days"
    )
    one = r2.RoughTwoFactor(fv, nu=1.8, eta=1.8, rho=1.0, chi=1.0, H=0.1, rho1=-0.8)
    two = r2.RoughTwoFactor(fv, nu=3.0, eta=1.0, rho=0.3, chi=0.5, H=0.1, rho1=-0.8, rho2=-0.2)
    fits = {}
    for name, start, fixed, floor in (
        ("rough Bergomi", one, ONE_FACTOR, 0.0),
        ("two-factor rough Bergomi", two, (), 0.0),
        ("two-factor, own H2", replace(two, H2=0.3), (), RHO3_MIN),
    ):
        t0 = time.perf_counter()
        f = joint.fit_rough2(
            [thin(s) for s in spx], vixs, fv, start, fixed, band=BAND_VIX, rho3_min=floor, **MC
        )
        m = f.model
        secs = time.perf_counter() - t0
        fits[name] = (m, *score(m, spx, vixs))
        smile_err = np.mean([e for _, e in fits[name][1]])
        miss = [v.future - s.F for v, s in zip(fits[name][2], vixs, strict=True)]
        print(
            f"  {name:<25} H {m.H:.3f} H2 {m.h2:.3f} nu {m.nu:.2f} eta {m.eta:.2f} rho {m.rho:+.2f}"
            f" chi {m.chi:.2f} rho1 {m.rho1:+.3f} rho2 {m.rho2:+.3f}"
            f"  curve x{' '.join(f'{c:.3f}' for c in f.factors)}  ({secs:.0f}s, {f.evals} evals)"
        )
        print(
            f"  {'':<25} SPX RMSE {smile_err:.2f}  VIX RMSE"
            f" {' '.join(f'{e:5.1f}' for e in fits[name][3])}  futures"
            f" {' '.join(f'{x:+.2f}' for x in miss)}"
        )
    rows.append((close, spx, vixs, fits))

close, spx, vixs, fits = rows[-1]
fig, axes = plt.subplots(2, 4, figsize=(16, 7.6), dpi=150)
for ax, s, i in zip(axes[0], spx, range(4), strict=True):
    ok = surface.delta_band(s, DELTA)
    k = s.k[ok]
    ax.fill_between(k, 100 * s.iv_bid[ok], 100 * s.iv_ask[ok], color=BAND, lw=0, label="bid-ask")
    ax.plot(k[::4], 100 * s.iv[ok][::4], ".", color=INK, ms=2.5, label="market mid")
    for n, c in COLORS.items():
        ax.plot(k, 100 * fits[n][1][i][0][ok], color=c, lw=1.3, ls=STYLE.get(n, "-"), label=n)
    ax.set_title(f"SPX {s.T * 365:.0f} days", loc="left", fontsize=10)
    ax.set_xlabel("log(K / F)")
    ax.xaxis.set_major_locator(plt.MaxNLocator(5))
axes[0, 0].set_ylabel("implied vol (%)")
axes[0, 0].legend(frameon=False, fontsize=7.5, loc="upper right")
for ax, s, i in zip(axes[1], vixs, range(3), strict=False):
    ok = joint.vix_band(s, BAND_VIX)
    K = s.K[ok]
    ax.fill_between(K, 100 * s.bid[ok], 100 * s.ask[ok], color=BAND, lw=0)
    ax.plot(K, 100 * s.mid[ok], ".", color=INK, ms=2.5)
    for n, c in COLORS.items():
        f = fits[n][2][i]
        ax.plot(K, 100 * f.iv, color=c, lw=1.3, ls=STYLE.get(n, "-"))
        ax.axvline(f.future, color=c, lw=0.8, ls=":")
    ax.axvline(s.F, color=INK, lw=1.0, ls="--")
    ax.set_title(f"VIX {s.expiry.day:%d %b}, {s.T * 365:.0f} days", loc="left", fontsize=10)
    ax.set_xlabel("VIX strike (futures dotted, market dashed)")
axes[1, 0].set_ylabel("Black implied vol of VIX (%)")
ax = axes[1, 3]
names = list(COLORS)
x = np.arange(len(rows))
for j, n in enumerate(names):
    spx_err = [np.mean([e for _, e in r[3][n][1]]) for r in rows]
    vix_err = [np.mean(r[3][n][3]) / 10 for r in rows]
    ax.bar(x + (j - 1) * 0.3 - 0.07, spx_err, 0.14, color=COLORS[n])
    ax.bar(x + (j - 1) * 0.3 + 0.07, vix_err, 0.14, color=COLORS[n], alpha=0.45)
ax.set_xticks(x, [f"{r[0]:%d %b}" for r in rows])
ax.set_title("RMSE: SPX vol pts (solid), VIX vol pts / 10 (light)", loc="left", fontsize=10)
for ax in axes.ravel():
    ax.grid(color=GRID, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle(
    f"SPX and VIX on {close.day} {close:%B %Y}: rough Bergomi and two-factor versions"
    " fitted jointly to both",
    x=0.01,
    ha="left",
    fontsize=11,
)
fig.tight_layout()
fig.savefig(docs / "spx_vix_rough2.png")
