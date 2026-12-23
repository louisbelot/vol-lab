from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import skew

from vollab import har, history, levy, varswap
from vollab import realized as rz
from vollab.heston import Heston

BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#3a9a5b"
GRID, INK, GREY = "#e3e2de", "#52514e", "#a8a7a2"
docs = Path(__file__).resolve().parent.parent / "docs" / "img"
H, A = 21, 252.0
F, T = 100.0, 30 / 365

h = Heston(v0=0.04, kappa=2.0, theta=0.05, xi=0.6, rho=-0.7)
true = h.integrated_variance(T) / T


def heston_strip(K):
    Q = varswap.otm_strip(lambda k, kind: h.price(F, k, T, kind=kind), K, F)
    return varswap.strip(K, Q, F, T)


print(f"Heston 30-day variance swap {1e4 * true:.2f} var pts, strip from 0 to 400")
print("  dK    error    dK^2 / (6 T F^2)")
steps = np.array([10.0, 5.0, 2.5, 1.0, 0.5, 0.25])
errors = []
for dK in steps:
    errors.append(heston_strip(np.arange(dK, 400.0, dK)) - true)
    print(f"{dK:5.2f}  {1e4 * errors[-1]:7.3f}  {1e4 * dK**2 / (6 * T * F**2):7.3f}")
print("strike range at dK = 0.5, error net of the dK bias:")
widths = np.array([5.0, 10.0, 15.0, 20.0, 30.0, 40.0])
cut = []
for wd in widths:
    cut.append(heston_strip(np.arange(F - wd, F + wd + 0.25, 0.5)) - true - 0.25 / (6 * T * F**2))
    print(f"  {F - wd:.0f} to {F + wd:.0f}: {1e4 * cut[-1]:9.4f} var pts")

m = levy.Merton(sigma=0.15, lam=1.0, mu=-0.1, delta=0.1)
K = np.arange(0.25, 400.0, 0.25)
est = varswap.strip(K, varswap.otm_strip(lambda k, kind: m.price(F, k, T, kind=kind), K, F), F, T)
est -= 0.0625 / (6 * T * F**2)
log_contract = m.sigma**2 + 2 * m.lam * (np.exp(m.mu + 0.5 * m.delta**2) - 1 - m.mu)
qv = m.sigma**2 + m.lam * (m.mu**2 + m.delta**2)
print(
    f"Merton: strip {1e4 * est:.3f}, log contract {1e4 * log_contract:.3f}, "
    f"expected quadratic variation {1e4 * qv:.3f} var pts"
)

bars = rz.fetch_bars("^GSPC", "1990-01-01")
vix = history.fetch_history("VIX")
d, i, j = np.intersect1d(bars.date, vix.date, return_indices=True)
c, iv = bars.close[i], (vix.close[j] / 100.0) ** 2
r = np.r_[np.nan, np.log(c[1:] / c[:-1])]
rv = A * har.ahead(r * r, H)
lv = A * har.ahead(varswap.log_variance(r), H)
vrp = iv - rv
ok = np.isfinite(vrp)
print(f"\nSPX and VIX, {d[0]} to {d[-1]}, VIX^2 against the next {H} days")
print(
    f"VIX^2 {1e4 * iv[ok].mean():.0f}, realized {1e4 * rv[ok].mean():.0f}, "
    f"premium mean {1e4 * vrp[ok].mean():.0f} median {1e4 * np.median(vrp[ok]):.0f} var pts, "
    f"positive on {np.mean(vrp[ok] > 0):.1%} of days"
)
entry = np.flatnonzero(ok)[::H]
pnl = vrp[entry] / (2.0 * np.sqrt(iv[entry]))
print(
    f"short a {H}-day variance swap every {H} days, vega notional ({len(entry)} trades): "
    f"mean {100 * pnl.mean():.2f} vol pts, sd {100 * pnl.std():.2f}, skew {skew(pnl):.1f}, "
    f"Sharpe {pnl.mean() / pnl.std() * np.sqrt(A / H):.2f}"
)
worst = np.argsort(pnl)[:4]
print("worst entries: " + ", ".join(f"{d[entry[k]]} ({100 * pnl[k]:.1f})" for k in worst))
gap = rv - lv
g = np.flatnonzero(np.isfinite(gap))
print(
    f"squared returns minus log-contract variance: mean {1e4 * gap[g].mean():.2f} var pts, "
    f"largest {1e4 * gap[g].max():.0f} ({d[g[gap[g].argmax()]]}), "
    f"lowest {1e4 * gap[g].min():.0f} ({d[g[gap[g].argmin()]]})"
)

premia = {
    "lagged": iv - A * har.trailing(r * r, H),
    "HAR": iv - A * har.forecast(r * r, H),
}
horizons = [21, 63, 126, 252]
eras = [("1990-01-01", "2008-01-01"), ("2008-01-01", "2027-01-01"), ("1990-01-01", "2027-01-01")]
tstats = {}
print("\nfuture SPX log return (annualized) on the ex-ante premium (per 100 var pts), NW lags h-1")
for name, x in premia.items():
    for lo, hi in eras:
        sel = (d >= np.datetime64(lo)) & (d < np.datetime64(hi))
        era = f"{lo[:4]}-{int(hi[:4]) - 1}"
        row = []
        for hz in horizons:
            R = np.full(len(c), np.nan)
            R[:-hz] = np.log(c[hz:] / c[:-hz]) * A / hz
            use = sel & np.isfinite(R) & np.isfinite(x)
            f = har.ols(np.column_stack([np.ones(use.sum()), 100 * x[use]]), R[use], hac=hz - 1)
            t = f.beta[1] / f.se[1]
            tstats[name, era, hz] = t
            row.append(f"{hz:3d}d {f.beta[1]:6.3f} (t {t:5.2f}, R^2 {f.r2:.3f})")
        print(f"{name:<7} {era}: " + "  ".join(row))

fig = plt.figure(figsize=(11, 8.2))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05])

a = fig.add_subplot(gs[0, 0])
a.loglog(steps, 1e4 * np.array(errors), "o", color=BLUE, ms=5, label="strip minus true")
fine = np.geomspace(steps[-1], steps[0], 50)
a.loglog(fine, 1e4 * fine**2 / (6 * T * F**2), color=INK, lw=0.8, label=r"$\Delta K^2 / (6 T F^2)$")
a.set_xlabel("strike spacing (F = 100)")
a.set_ylabel("error, var pts")
a.set_title("30-day Heston variance swap from a strike strip", fontsize=10)
a.legend(frameon=False, fontsize=8, loc="upper left")

a = fig.add_subplot(gs[0, 1])
x = np.arange(len(horizons))
for k, (era, col) in enumerate([("1990-2007", ORANGE), ("2008-2026", BLUE)]):
    t = [tstats["lagged", era, hz] for hz in horizons]
    a.bar(x + (k - 0.5) * 0.36, t, 0.36, color=col, label=era)
a.axhline(1.96, color=INK, lw=0.6, ls="--")
a.axhline(0.0, color=INK, lw=0.6)
a.set_xticks(x, [f"{hz} days" for hz in horizons])
a.set_ylabel("Newey-West t-stat")
a.set_title("future SPX returns on VIX^2 minus last month's realized", fontsize=10)
a.legend(frameon=False, fontsize=8, loc="lower left")

a = fig.add_subplot(gs[1, :])
a.plot(d[entry], 100 * np.cumsum(pnl), color=BLUE, lw=1.0)
a.set_xlim(d[entry][0], d[entry][-1])
a.set_ylabel("cumulative vol points")
a.set_title(
    f"short one {H}-day SPX variance swap at VIX^2 every {H} days, vega notional", fontsize=10
)

for a in fig.axes:
    a.grid(color=GRID, lw=0.6)
    a.set_axisbelow(True)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(docs / "spx_vrp.png", dpi=130)
