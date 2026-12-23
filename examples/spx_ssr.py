import json
import time
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vollab import chains, history, joint, rates, ssr, surface, varswap, vix, vixopt
from vollab import nfactor as nf

INK, BAND, GRID = "#52514e", "#d9d8d3", "#e3e2de"
COLORS = {"fast factor (k0 = 50)": "#2a78d6", "two factors (8, 0.35)": "#1f9e6e"}
docs = Path(__file__).resolve().parent.parent / "docs" / "img"
INDICES = {"VIX9D": 9, "VIX": 30, "VIX3M": 93, "VIX6M": 184, "VIX1Y": 365}
WINDOWS = (1, 2, 5)
DAYS = np.array([2, 5, 9, 14, 21, 30, 45, 60, 93, 135, 184, 270, 365])
FIT = dict(band=(0.8, 2.5), rho3_min=0.1, n_steps=96, n_paths=20_000, seed=0)
SSR = dict(n_steps=256, n_paths=50_000)
SEEDS = range(8)
ARRAYS = ("K", "iv", "iv_bid", "iv_ask", "call_bid", "call_ask")


def smiles_at(path):
    close = chains.last_trade(path)
    payload = json.loads(path.read_text())
    chain = replace(chains.parse_cboe(payload), time=close)
    curve = rates.bill_curve(close.date(), max_age=np.inf)
    return close, payload, curve, surface.surface(chain, rate=curve)


def session(spx_path, vix_path):
    close, payload, curve, smiles = smiles_at(spx_path)
    minutes, W = vix.total_variance(vix.strips(payload), close, curve, vix.monthly)
    fv = varswap.ForwardVariance(np.asarray(minutes) / vix.MINUTES_PER_YEAR, np.asarray(W))
    spx = [min(smiles, key=lambda s: abs(s.T * 365 - d)) for d in (14, 42, 70, 105)]
    vxo = vix.strips(json.loads(vix_path.read_text()))
    vixs = []
    for e in sorted((e for e in vxo if e.root == "VIX"), key=lambda e: e.settle)[:3]:
        r = float(curve(e.minutes(close) / vix.MINUTES_PER_YEAR))
        vixs.append(vixopt.smile(vxo[e], e, close, r))
    return close, [replace(s, **{a: getattr(s, a)[::4] for a in ARRAYS}) for s in spx], vixs, fv


closes = {}
for p in chains.snapshots("_SPX"):
    t = chains.last_trade(p)
    if t.hour >= 16:
        closes[t.date()] = p
days = np.array(list(INDICES.values()))
T = days / 365
skews = np.array([ssr.skew_at(smiles_at(p)[3], T) for p in closes.values()])
end = np.datetime64(max(closes), "D")
print(f"SPX ATM skew on {len(closes)} closes, {min(closes)} to {max(closes)}")
print("  days      " + " ".join(f"{d:7d}" for d in INDICES.values()))
for d, s in zip(closes, skews, strict=True):
    print(f"  {d}  " + " ".join(f"{x:7.3f}" for x in s))
skew = skews.mean(axis=0)

spot = history.fetch_history("SPX")
betas = {}
print("spot-vol beta d(index) / d ln SPX (index in vol units), window ending", end)
for years in WINDOWS:
    start = end - np.timedelta64(365 * years, "D")
    row = []
    for name in INDICES:
        s = history.fetch_history(name)
        row.append(ssr.beta(history.Series(s.date, s.close / 100.0), spot, start, end))
    betas[years] = row
    print(
        f"  {years}y  "
        + "  ".join(f"{n} {b.beta:+.3f} ({b.se:.3f})" for n, b in zip(INDICES, row, strict=True))
    )
print("market SSR = beta / mean skew")
for years, row in betas.items():
    R = np.array([b.beta for b in row]) / skew
    se = np.array([b.se for b in row]) / np.abs(skew)
    print(f"  {years}y  " + "  ".join(f"{r:.2f} ({e:.2f})" for r, e in zip(R, se, strict=True)))

fits = {}
for spx_path, vix_path in chains.close_pairs("_SPX", "_VIX"):
    close, spx, vixs, fv = session(spx_path, vix_path)
    start = nf.FastMixture(
        fv, nu=3.0, eta=1.0, rho=0.3, chi=0.5, nu0=4.0, k0=50.0, k1=8.0, k2=0.35,
        rho0=-0.7, rho1=-0.5, rho2=-0.2,
    )  # fmt: skip
    for name, m0, fixed in (
        ("fast factor (k0 = 50)", start, ()),
        ("two factors (8, 0.35)", replace(start, nu0=0.0, rho0=0.0), ("nu0", "rho0")),
    ):
        t0 = time.perf_counter()
        m = joint.fit_fast(spx, vixs, fv, m0, fixed, **FIT).model
        t1 = time.perf_counter()
        runs = np.array([nf.ssr(m, T, seed=sd, **SSR)[1:3] for sd in SEEDS])
        beta_m, skew_m = runs.mean(axis=0)
        beta_e, skew_e = runs.std(axis=0, ddof=1) / np.sqrt(len(SEEDS))
        R = beta_m / skew_m
        R_e = np.abs(R) * np.hypot(beta_e / beta_m, skew_e / skew_m)
        first = nf.ssr_first_order(m, DAYS / 365)
        fits[close.date(), name] = (beta_m, beta_e, skew_m, skew_e, R, R_e, first)
        print(
            f"{close:%Y-%m-%d} {name}: nu {m.nu:.2f} eta {m.eta:.2f} rho {m.rho:+.2f}"
            f" chi {m.chi:.2f} nu0 {m.nu0:.2f} rho0 {m.rho0:+.2f} rho1 {m.rho1:+.2f}"
            f" rho2 {m.rho2:+.2f}  (fit {t1 - t0:.0f}s, SSR {time.perf_counter() - t1:.0f}s)"
        )
        print("  days        " + " ".join(f"{d:15d}" for d in INDICES.values()))
        for label, x, e in (("skew", skew_m, skew_e), ("beta", beta_m, beta_e), ("SSR", R, R_e)):
            cells = (f"{v:7.3f} ({u:.3f})" for v, u in zip(x, e, strict=True))
            print(f"  {label:<11} " + " ".join(cells))
        at = nf.ssr_first_order(m, T)
        print(f"  {'first order':<11} " + " ".join(f"{v:15.3f}" for v in at))

fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=150)
for s in skews:
    axes[0].plot(days, -s, "-", color=BAND, lw=1.0)
axes[0].plot(days, -skew, "o", color=INK, ms=4, label=f"SPX, mean of {len(skews)} closes")
for years, mk in ((2, "o"), (5, "s")):
    b = np.array([x.beta for x in betas[years]])
    e = np.array([x.se for x in betas[years]])
    face = INK if years == 2 else "white"
    kw = dict(fmt=mk, color=INK, mfc=face, ms=4, capsize=2)
    axes[1].errorbar(days, -b, 2 * e, label=f"Cboe index on SPX, {years} years", **kw)
    axes[2].errorbar(days, b / skew, 2 * e / np.abs(skew), label=f"market, {years}-year beta", **kw)
latest = max(d for d, _ in fits)
for j, ((d, name), (beta_m, beta_e, skew_m, skew_e, R, R_e, first)) in enumerate(fits.items()):
    ls = "-" if d == latest else "--"
    kw = dict(fmt=ls, color=COLORS[name], lw=1.2, capsize=2, label=f"{name}, {d:%d %b}")
    axes[0].errorbar(days, -skew_m, 2 * skew_e, **kw)
    axes[1].errorbar(days, -beta_m, 2 * beta_e, **kw)
    ok = np.abs(skew_m) > 4 * skew_e
    nudge = 1.0 + 0.04 * (j - 1.5)
    axes[2].errorbar(nudge * days[ok], R[ok], 2 * R_e[ok], fmt="o", ms=3.5, color=COLORS[name],
                     mfc=COLORS[name] if d == latest else "white", capsize=2)  # fmt: skip
    axes[2].plot(DAYS, first, ls, color=COLORS[name], lw=1.0, label=f"{name}, {d:%d %b}")
axes[2].axhline(2.0, color=INK, lw=0.8, ls=":")
axes[2].text(6, 2.03, "Markov short end", fontsize=7.5, color=INK)
axes[2].set_ylim(0.6, 3.6)
titles = (
    "ATM skew, -d sigma / d ln K",
    "spot-vol beta, -d sigma / d ln S",
    f"SSR: lines first order, dots exact MC (hollow before {latest:%d %b})",
)
for ax, title in zip(axes, titles, strict=True):
    ax.set_xscale("log")
    ax.set_xticks([2, 9, 30, 93, 184, 365], ["2", "9", "30", "93", "184", "365"])
    ax.minorticks_off()
    ax.set_title(title, loc="left", fontsize=10)
    ax.set_xlabel("days to expiry")
    ax.grid(color=GRID, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=7)
fig.suptitle(
    f"Skew-stickiness ratio of SPX against two fitted Markov models (betas to {end}, 2 se bars)",
    x=0.01,
    ha="left",
    fontsize=11,
)
fig.tight_layout()
fig.savefig(docs / "spx_ssr.png")
