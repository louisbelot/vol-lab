import time
from dataclasses import astuple, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullLocator

from vollab import calib, chains, essvi, heston, levy, rates, surface, svi, varswap
from vollab import rough_heston as rh

COLORS = {
    "market": "#52514e",
    "Bates": "#eb6834",
    "rough flat": "#8a4fc7",
    "rough strip xi": "#c9a227",
    "rough xi": "#2a78d6",
    "rough xi + jumps": "#2f9e6e",
}
BAND, GRID, INK = "#c9c8c2", "#e3e2de", "#52514e"
docs = Path(__file__).resolve().parent.parent / "docs" / "img"
DELTA = (0.05, 0.95)

chain = chains.load_snapshot(chains.snapshots("SPY")[-1])
curve = rates.bill_curve(chain.time.date(), max_age=np.inf)
smiles = sorted(surface.surface(chain, rate=curve, american=True), key=lambda s: s.T)
stamp = chain.time.strftime("%Y-%m-%d %H:%M UTC")
picked = []
for d in (9, 13, 20, 27, 34, 47, 69, 104):
    i = min(range(len(smiles)), key=lambda i: abs(smiles[i].T * 365 - d))
    if i not in picked:
        picked.append(i)
short = [smiles[i] for i in picked]
ext = essvi.fit(smiles, [svi.fit_smile(s, no_butterfly=True) for s in smiles])
strip = varswap.from_surface(ext.w, [s.T for s in short])
atm = rh.atm_curve(short)


def rmse(m, s):
    ok = surface.delta_band(s, DELTA)
    wt = surface.vol_weights(s)[ok]
    err = np.nan_to_num(calib.model_vols(m, s.F, s.K[ok], s.T)) - s.iv[ok]
    return 100 * np.sqrt(np.sum(wt * err**2) / wt.sum())


def cost(m):
    return sum(rmse(m, s) ** 2 for s in short)


def bates():
    h = heston.calibrate(short, delta=DELTA)
    lo, hi = heston.BOUNDS
    tries = [
        calib.fit(
            lambda x: levy.Bates(*x),
            [*astuple(h), *j],
            ([*lo, 0.0, -0.6, 0.01], [*hi, 20.0, 0.2, 0.6]),
            short,
            DELTA,
        )
        for j in [(0.5, -0.1, 0.1), (0.1, -0.3, 0.1), (2.0, -0.05, 0.05)]
    ]
    return min(tries, key=cost)


def rough_flat():
    return calib.fit(
        lambda x: rh.RoughHeston(*x, n_steps=100),
        [atm.xi[0], 0.5, atm.xi[-1], 0.5, -0.7, 0.1],
        ([1e-4, 0.01, 1e-4, 0.01, -0.999, 0.01], [1.0, 10.0, 1.0, 3.0, 0.999, 0.49]),
        short,
        DELTA,
    )


def rough_strip():
    return calib.fit(
        lambda x: rh.RoughHestonXi(strip, *x, n_steps=100),
        [1.0, 0.5, -0.7, 0.1],
        ([0.0, 0.01, -0.999, 0.01], [30.0, 5.0, 0.999, 0.49]),
        short,
        DELTA,
    )


makers = {
    "Bates": bates,
    "rough flat": rough_flat,
    "rough strip xi": rough_strip,
    "rough xi": lambda: rh.calibrate_xi(short, delta=DELTA),
    "rough xi + jumps": lambda: rh.calibrate_xi(short, jumps=(0.3, -0.2, 0.2), delta=DELTA),
}
fits = {}
for name, make in makers.items():
    t0 = time.perf_counter()
    m = make()
    core = m.model if isinstance(m, levy.Jumps) else m
    shown = {k: v for k, v in core.__dict__.items() if k not in ("n_steps", "xi")}
    if core is not m:
        shown |= dict(jump_rate=m.lam, jump_mu=m.mu, jump_delta=m.delta)
    fields = ", ".join(f"{k}={v:.4g}" for k, v in shown.items())
    print(f"{name:17s} {time.perf_counter() - t0:6.1f}s  {fields}")
    if isinstance(m, levy.Jumps):
        m = replace(m, model=replace(m.model, n_steps=200))
    elif hasattr(m, "n_steps"):
        m = replace(m, n_steps=200)
    fits[name] = m

xi_fit = fits["rough xi"].xi.xi
j = fits["rough xi + jumps"]
xi_jump = j.model.xi.xi + levy.jump_variance(j.lam, j.mu, j.delta)
print("\nforward variance as vol (%) on each interval")
print("to day   strip    ATM  rough xi  + jumps")
for s, a, b, c, d in zip(short, strip.xi, atm.xi, xi_fit, xi_jump, strict=True):
    print(
        f"{s.T * 365:6.0f}  {100 * np.sqrt(a):6.2f} {100 * np.sqrt(b):6.2f}"
        f"  {100 * np.sqrt(c):8.2f} {100 * np.sqrt(d):8.2f}"
    )

print("\nspread-weighted vol RMSE (points) between 5 and 95 delta")
print("days   n  " + " ".join(f"{name:>16s}" for name in fits))
for s in short:
    n = surface.delta_band(s, DELTA).sum()
    print(f"{s.T * 365:4.0f} {n:3d}  " + " ".join(f"{rmse(m, s):16.2f}" for m in fits.values()))

near = [
    s for s in smiles if 5 / 365 <= s.T <= 0.3 and surface.delta_band(s, (0.25, 0.75)).sum() >= 5
]
Ts = np.array([s.T for s in near])


def skew(s, iv):
    ok = surface.delta_band(s, (0.25, 0.75))
    return -np.polyfit(s.k[ok], iv[ok], 2)[1]


shown = ["Bates", "rough flat", "rough xi", "rough xi + jumps"]
skews = {"market": np.array([skew(s, s.iv) for s in near])}
for name in shown:
    m = fits[name]
    skews[name] = np.array([skew(s, calib.model_vols(m, s.F, s.K, s.T)) for s in near])
print("\nATM skew -d(vol)/d(ln K), quadratic fit between 25 and 75 delta")
print("days              " + " ".join(f"{T * 365:6.0f}" for T in Ts[::2]))
for name, v in skews.items():
    print(f"{name:17s} " + " ".join(f"{x:6.3f}" for x in v[::2]))

fig, axes = plt.subplots(2, 2, figsize=(11, 8), dpi=150)
ax = axes[0, 0]
for name, v in skews.items():
    style = dict(ls="none", marker="o", ms=3.5) if name == "market" else dict(lw=1.6)
    ax.plot(365 * Ts, v, color=COLORS[name], label=name, **style)
ax.set_xscale("log")
ax.set_yscale("log")
ax.yaxis.set_major_locator(FixedLocator([0.5, 0.7, 1.0, 1.5, 2.0]))
ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
ax.yaxis.set_minor_locator(NullLocator())
ax.xaxis.set_major_locator(FixedLocator([5, 10, 20, 50, 100]))
ax.xaxis.set_major_formatter(FormatStrFormatter("%d"))
ax.xaxis.set_minor_locator(NullLocator())
ax.set_xlabel("days to expiry")
ax.set_ylabel("ATM skew  -d vol / d ln K")
ax.set_title("ATM skew term structure (log-log)", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=9)

ax = axes[0, 1]
edges = 365 * np.r_[0.0, strip.T]
for label, xi, color in (
    ("variance swap strip", strip.xi, COLORS["rough strip xi"]),
    ("ATM implied", atm.xi, COLORS["market"]),
    ("fitted, rough xi", xi_fit, COLORS["rough xi"]),
    ("fitted, rough xi + jumps (with jump part)", xi_jump, COLORS["rough xi + jumps"]),
):
    ax.stairs(100 * np.sqrt(xi), edges, baseline=None, color=color, lw=1.6, label=label)
ax.set_xlabel("days")
ax.set_ylabel("forward vol sqrt(xi) (%)")
ax.set_title("forward variance curves", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8, loc="upper right")

for ax, s in zip(axes[1], [short[0], short[-1]], strict=True):
    lo = max(s.k.min(), -1.1 * np.sqrt(s.T) - 0.08)
    hi = min(s.k.max(), 0.5 * np.sqrt(s.T) + 0.03)
    keep = (s.k >= lo) & (s.k <= hi)
    k = np.linspace(lo, hi, 121)
    ax.fill_between(
        s.k[keep],
        100 * np.nan_to_num(s.iv_bid[keep]),
        100 * s.iv_ask[keep],
        color=BAND,
        lw=0,
        label="bid/ask",
    )
    for name in shown:
        vols = calib.model_vols(fits[name], s.F, s.F * np.exp(k), s.T)
        ax.plot(k, 100 * vols, color=COLORS[name], lw=1.4, label=name)
    ax.plot(s.k[keep], 100 * s.iv[keep], ".", color=INK, ms=2, label="mid")
    ax.set_title(f"{str(s.expiry)[:10]} ({round(s.T * 365)}d)", loc="left", fontsize=10)
    ax.set_xlabel("ln(K / F)")
    ax.set_ylabel("implied vol (%)")
    ax.set_ylim(0.9 * 100 * np.nanmin(s.iv[keep]), 1.05 * 100 * np.nanmax(s.iv_ask[keep]))
for ax in axes.flat:
    ax.grid(True, color=GRID, lw=0.6, which="both")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
handles = dict(zip(*axes[1, 0].get_legend_handles_labels()[::-1], strict=True))
axes[1, 0].legend(
    [handles["mid"], handles["bid/ask"]], ["mid", "bid/ask"], frameon=False, fontsize=9
)
fig.suptitle(
    f"SPY ({stamp}): rough Heston on a forward variance curve, {len(short)} expiries "
    f"from {short[0].T * 365:.0f} to {short[-1].T * 365:.0f} days",
    x=0.01,
    ha="left",
    fontsize=11,
    color=INK,
)
fig.tight_layout()
fig.savefig(docs / "spy_rough_xi.png")
print("wrote docs/img/spy_rough_xi.png")
