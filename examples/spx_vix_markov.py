import json
import time
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vollab import bergomi2f as bf
from vollab import chains, joint, rates, surface, varswap, vix, vixopt
from vollab import rbergomi2 as r2

INK, BAND, GRID = "#52514e", "#d9d8d3", "#e3e2de"
COLORS = {
    "one-factor Bergomi": "#eb6834",
    "two-factor Bergomi": "#1f9e6e",
    "mixed two-factor Bergomi": "#8a5cc2",
    "OU mixture": "#c08a1e",
    "two-factor rough Bergomi": "#2a78d6",
}
STYLE = {"two-factor rough Bergomi": (0, (4, 2)), "OU mixture": (0, (6, 2, 1, 2))}
docs = Path(__file__).resolve().parent.parent / "docs" / "img"
DELTA = (0.05, 0.95)
BAND_VIX = (0.8, 2.5)
MC = dict(n_steps=96, n_paths=20_000, seed=0)
PRICE = dict(n_steps=128, n_paths=200_000, seed=1)
ONE_FACTOR = ("theta", "k2", "rho12", "b")
RHO3_MIN = 0.1
SKEW = dict(n_steps=128, n_paths=100_000, seed=2)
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


def score(m, spx, vixs):
    out = []
    for s in spx:
        ok = surface.delta_band(s, DELTA)
        mod = bf if isinstance(m, bf.Model) else r2
        iv = mod.smile(m, s.K / s.F, s.T, **PRICE).iv
        out.append((iv, joint.rmse(iv[ok], s.iv[ok])))
    kw = {} if isinstance(m, bf.Model) else dict(n_qmc=2**15)
    fits = [joint.vix_fit(m, s, BAND_VIX, **kw) for s in vixs]
    vix_err = [
        joint.rmse(f.iv, s.mid[joint.vix_band(s, BAND_VIX)])
        for f, s in zip(fits, vixs, strict=True)
    ]
    return out, fits, vix_err


def model_iv(m, K, T):
    mod = bf if isinstance(m, bf.Model) else r2
    return mod.smooth_iv(m, K, T, **SKEW)


def atm_skew(s, iv):
    ok = surface.delta_band(s, (0.25, 0.75))
    return -np.polyfit(s.k[ok], iv[ok], 2)[1]


def skew_term(m, term):
    return np.array([atm_skew(s, model_iv(m, s.K / s.F, s.T)) for s in term])


def describe(m):
    if isinstance(m, bf.OUMixture):
        return (
            f"nu {m.nu:.2f} eta {m.eta:.2f} rho {m.rho:+.2f} chi {m.chi:.2f} k1 {m.k1:.2f}"
            f" k2 {m.k2:.3f} rho1 {m.rho1:+.3f} rho2 {m.rho2:+.3f}"
        )
    if isinstance(m, bf.Model):
        mix = (
            f"omega2 {m.omega2:.2f} gamma {m.gamma:.3f} " if isinstance(m, bf.MixedBergomi) else ""
        )
        return (
            f"omega {m.omega:.2f} {mix}theta {m.theta:.3f} k1 {m.k1:.2f} k2 {m.k2:.3f}"
            f" rho12 {m.rho12:+.2f} rho1 {m.rho1:+.3f} rho2 {m.rho2:+.3f}"
        )
    return (
        f"H {m.H:.3f} nu {m.nu:.2f} eta {m.eta:.2f} rho {m.rho:+.2f} chi {m.chi:.2f}"
        f" rho1 {m.rho1:+.3f} rho2 {m.rho2:+.3f}"
    )


rows = []
for spx_path, vix_path in chains.close_pairs("_SPX", "_VIX"):
    close, spx, vixs, fv, smiles = session(spx_path, vix_path)
    print(
        f"{close:%Y-%m-%d %H:%M} New York: SPX {', '.join(f'{s.T * 365:.0f}' for s in spx)} days,"
        f" VIX {', '.join(f'{s.T * 365:.0f}' for s in vixs)} days"
    )
    thinned = [thin(s) for s in spx]
    one = bf.TwoFactorBergomi(fv, 2.5, 0.0, 10.0, 0.4, 0.0, -0.8, 0.0)
    two = bf.TwoFactorBergomi(fv, 2.5, 0.3, 10.0, 0.4, 0.0, -0.8, -0.5)
    mixed = bf.MixedBergomi(fv, 6.0, 1.5, 0.5, 0.3, 10.0, 0.4, 0.0, -0.8, -0.5)
    ou = bf.OUMixture(fv, nu=3.0, eta=1.0, rho=0.3, chi=0.5, k1=10.0, k2=0.4, rho1=-0.8, rho2=-0.2)
    rough = r2.RoughTwoFactor(fv, nu=3.0, eta=1.0, rho=0.3, chi=0.5, H=0.1, rho1=-0.8, rho2=-0.2)
    fits = {}
    markov = dict(rho3_min=RHO3_MIN)
    for name, fit, start, fixed, kw in (
        ("one-factor Bergomi", joint.fit_markov, one, ONE_FACTOR, markov),
        ("two-factor Bergomi", joint.fit_markov, two, (), markov),
        ("mixed two-factor Bergomi", joint.fit_markov, mixed, (), markov),
        ("OU mixture", joint.fit_markov, ou, (), markov),
        ("two-factor rough Bergomi", joint.fit_rough2, rough, (), {}),
    ):
        t0 = time.perf_counter()
        f = fit(thinned, vixs, fv, start, fixed, band=BAND_VIX, **kw, **MC)
        m = f.model
        secs = time.perf_counter() - t0
        fits[name] = (m, *score(m, spx, vixs))
        smile_err = np.mean([e for _, e in fits[name][1]])
        miss = [v.future - s.F for v, s in zip(fits[name][2], vixs, strict=True)]
        print(
            f"  {name:<26} {describe(m)}"
            f"  curve x{' '.join(f'{c:.3f}' for c in f.factors)}  ({secs:.0f}s, {f.evals} evals)"
        )
        print(
            f"  {'':<26} SPX RMSE {smile_err:.2f}"
            f" ({' '.join(f'{e:.2f}' for _, e in fits[name][1])})  VIX RMSE"
            f" {' '.join(f'{e:5.1f}' for e in fits[name][3])}  futures"
            f" {' '.join(f'{x:+.2f}' for x in miss)}"
        )
    term = [min(smiles, key=lambda s: abs(s.T * 365 - d)) for d in DAYS]
    market = np.array([atm_skew(s, s.iv) for s in term])
    skews = {n: skew_term(f[0], term) for n, f in fits.items()}
    print("  ATM skew  days   " + " ".join(f"{s.T * 365:6.0f}" for s in term))
    print(f"  {'market':<26} " + " ".join(f"{x:6.3f}" for x in market))
    for n, x in skews.items():
        print(f"  {n:<26} " + " ".join(f"{v:6.3f}" for v in x))
    rows.append((close, spx, vixs, fits, term, market, skews))

close, spx, vixs, fits, term, market, skews = rows[-1]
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
axes[0, 0].legend(frameon=False, fontsize=7.5, loc="lower left")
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
days = np.array([s.T * 365 for s in term])
ax.loglog(days, market, "o", color=INK, ms=3.5, label="market")
for n, c in COLORS.items():
    ax.loglog(days, skews[n], color=c, lw=1.3, ls=STYLE.get(n, "-"))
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
    f"SPX and VIX on {close.day} {close:%B %Y}: classical and rough Bergomi fitted jointly to both",
    x=0.01,
    ha="left",
    fontsize=11,
)
fig.tight_layout()
fig.savefig(docs / "spx_vix_markov.png")
