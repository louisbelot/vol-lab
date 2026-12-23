import json
import time
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vollab import bergomi2f as bf
from vollab import chains, joint, rates, surface, varswap, vix, vixopt
from vollab import nfactor as nf

INK, BAND, GRID = "#52514e", "#d9d8d3", "#e3e2de"
COLORS = {
    "OU mixture, rates free": "#c08a1e",
    "OU mixture, rates 8 and 0.35": "#1f9e6e",
    "OU mixture + fast factor (k0 = 50)": "#2a78d6",
}
docs = Path(__file__).resolve().parent.parent / "docs" / "img"
DELTA = (0.05, 0.95)
BAND_VIX = (0.8, 2.5)
MC = dict(n_steps=96, n_paths=20_000, seed=0)
PRICE = dict(n_steps=128, n_paths=200_000, seed=1)
SKEW = dict(n_steps=128, n_paths=100_000, seed=2)
RHO3_MIN = 0.1
DAYS = (7, 14, 21, 30, 45, 60, 90, 120, 180, 270, 365)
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
    return close, spx, vixs, fv, smiles


def pricer(m):
    return nf if isinstance(m, nf.Model) else bf


def score(m, spx, vixs):
    out = []
    for s in spx:
        ok = surface.delta_band(s, DELTA)
        iv = pricer(m).smile(m, s.K / s.F, s.T, **PRICE).iv
        out.append((iv, joint.rmse(iv[ok], s.iv[ok])))
    fits = [joint.vix_fit(m, s, BAND_VIX) for s in vixs]
    vix_err = [
        joint.rmse(f.iv, s.mid[joint.vix_band(s, BAND_VIX)])
        for f, s in zip(fits, vixs, strict=True)
    ]
    return out, fits, vix_err


def atm_skew(s, iv):
    ok = surface.delta_band(s, (0.25, 0.75))
    return -np.polyfit(s.k[ok], iv[ok], 2)[1]


def skew_term(m, term):
    return np.array([atm_skew(s, pricer(m).smooth_iv(m, s.K / s.F, s.T, **SKEW)) for s in term])


def describe(m):
    head = f"nu {m.nu:.2f} eta {m.eta:.2f} rho {m.rho:+.2f} chi {m.chi:.2f}"
    if isinstance(m, nf.FastMixture):
        return f"{head} nu0 {m.nu0:.2f} rho0 {m.rho0:+.3f} rho1 {m.rho1:+.3f} rho2 {m.rho2:+.3f}"
    return f"{head} k1 {m.k1:.2f} k2 {m.k2:.3f} rho1 {m.rho1:+.3f} rho2 {m.rho2:+.3f}"


rows = []
for spx_path, vix_path in chains.close_pairs("_SPX", "_VIX"):
    close, spx, vixs, fv, smiles = session(spx_path, vix_path)
    print(f"{close:%Y-%m-%d %H:%M} New York")
    thinned = [thin(s) for s in spx]
    ou = bf.OUMixture(fv, nu=3.0, eta=1.0, rho=0.3, chi=0.5, k1=10.0, k2=0.4, rho1=-0.8, rho2=-0.2)
    held = replace(ou, k1=8.0, k2=0.35)
    fast = nf.FastMixture(
        fv, nu=3.0, eta=1.0, rho=0.3, chi=0.5, nu0=4.0, k0=50.0, k1=8.0, k2=0.35,
        rho0=-0.7, rho1=-0.5, rho2=-0.2,
    )  # fmt: skip
    kw = dict(band=BAND_VIX, rho3_min=RHO3_MIN, **MC)
    fits = {}
    for name, fit, start, fixed in (
        ("OU mixture, rates free", joint.fit_markov, ou, ()),
        ("OU mixture, rates 8 and 0.35", joint.fit_markov, held, ("k1", "k2")),
        ("OU mixture + fast factor (k0 = 50)", joint.fit_fast, fast, ()),
    ):
        t0 = time.perf_counter()
        f = fit(thinned, vixs, fv, start, fixed, **kw)
        secs = time.perf_counter() - t0
        fits[name] = (f.model, *score(f.model, spx, vixs))
        smile_err = np.mean([e for _, e in fits[name][1]])
        print(f"  {name:<36} {describe(f.model)}  ({secs:.0f}s, {f.evals} evals)")
        print(
            f"  {'':<36} SPX RMSE {smile_err:.2f}"
            f" ({' '.join(f'{e:.2f}' for _, e in fits[name][1])})  VIX RMSE"
            f" {' '.join(f'{e:5.1f}' for e in fits[name][3])}"
        )
    term = [min(smiles, key=lambda s: abs(s.T * 365 - d)) for d in DAYS]
    market = np.array([atm_skew(s, s.iv) for s in term])
    skews = {n: skew_term(f[0], term) for n, f in fits.items()}
    print("  ATM skew  days   " + " ".join(f"{s.T * 365:6.0f}" for s in term))
    print(f"  {'market':<36} " + " ".join(f"{x:6.3f}" for x in market))
    for n, x in skews.items():
        print(f"  {n:<36} " + " ".join(f"{v:6.3f}" for v in x))
    rows.append((close, spx, vixs, fits, term, market, skews))

close, spx, vixs, fits, term, market, skews = rows[-1]
fig, axes = plt.subplots(2, 4, figsize=(16, 7.6), dpi=150)
for ax, s, i in zip(axes[0], spx, range(4), strict=True):
    ok = surface.delta_band(s, DELTA)
    k = s.k[ok]
    ax.fill_between(k, 100 * s.iv_bid[ok], 100 * s.iv_ask[ok], color=BAND, lw=0, label="bid-ask")
    ax.plot(k[::4], 100 * s.iv[ok][::4], ".", color=INK, ms=2.5, label="market mid")
    for n, c in COLORS.items():
        ax.plot(k, 100 * fits[n][1][i][0][ok], color=c, lw=1.3, label=n)
    ax.set_title(f"SPX {s.T * 365:.0f} days", loc="left", fontsize=10)
    ax.set_xlabel("log(K / F)")
    ax.xaxis.set_major_locator(plt.MaxNLocator(5))
axes[0, 0].set_ylabel("implied vol (%)")
axes[0, 0].legend(frameon=False, fontsize=7.5, loc="lower left")
for ax, s, i in zip(axes[1], vixs, range(3), strict=False):
    ok = joint.vix_band(s, BAND_VIX)
    K = s.K[ok]
    ax.fill_between(K, 100 * s.bid[ok], 100 * s.ask[ok], color=BAND, lw=0)
    ax.plot(K, 100 * s.mid[ok], ".", color=INK, ms=2.5)
    for n, c in COLORS.items():
        f = fits[n][2][i]
        ax.plot(K, 100 * f.iv, color=c, lw=1.3)
        ax.axvline(f.future, color=c, lw=0.8, ls=":")
    ax.axvline(s.F, color=INK, lw=1.0, ls="--")
    ax.set_title(f"VIX {s.expiry.day:%d %b}, {s.T * 365:.0f} days", loc="left", fontsize=10)
    ax.set_xlabel("VIX strike (futures dotted, market dashed)")
axes[1, 0].set_ylabel("Black implied vol of VIX (%)")
ax = axes[1, 3]
days = np.array([s.T * 365 for s in term])
ax.loglog(days, market, "o", color=INK, ms=3.5, label="market")
for n, c in COLORS.items():
    ax.loglog(days, skews[n], color=c, lw=1.3)
for s in spx:
    ax.axvline(s.T * 365, color=BAND, lw=4, zorder=0)
ax.set_ylim(0.03, 3.0)
ax.set_title("SPX ATM skew (fitted expiries shaded)", loc="left", fontsize=10)
ax.set_xlabel("days to expiry")
ax.legend(frameon=False, fontsize=7.5)
for ax in axes.ravel():
    ax.grid(color=GRID, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle(
    f"SPX and VIX on {close.day} {close:%B %Y}: a fast skew factor on top of the OU mixture",
    x=0.01,
    ha="left",
    fontsize=11,
)
fig.tight_layout()
fig.savefig(docs / "spx_vix_fast.png")
