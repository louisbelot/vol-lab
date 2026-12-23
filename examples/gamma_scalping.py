from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from vollab import chains, history, rates, scalp, surface, svi, varswap
from vollab.chains import NEW_YORK

BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#3a9a5b"
BAND, GRID, INK = "#d9d8d3", "#e3e2de", "#52514e"
docs = Path(__file__).resolve().parent.parent / "docs" / "img"
N, COST = 21, 0.0002

dates, spx, vix = history.align(history.fetch_history("SPX"), history.fetch_history("VIX"))
S = scalp.windows(spx, N)
entry = dates[: S.shape[1]]
iv = vix[: S.shape[1]] / 100.0
rv = scalp.realized_vol(S)
print(f"{len(dates)} days, {dates[0]} to {dates[-1]}, {S.shape[1]} straddles of {N} days")
print(
    f"mean VIX {100 * iv.mean():.2f}, mean realized {100 * rv.mean():.2f}, "
    f"VIX above realized on {np.mean(iv > rv):.1%} of entries"
)
print(f"mean VIX^2 - RV^2: {1e4 * np.mean(iv**2 - rv**2):.1f} variance points")

snap = chains.load_snapshot(chains.snapshots("SPY")[-1])
curve = rates.bill_curve(snap.time.date())
smiles = sorted(surface.surface(snap, rate=curve, american=True), key=lambda s: s.T)
fits = [svi.fit_smile(s, no_butterfly=True) for s in smiles]
Ts = np.array([s.T for s in smiles])
T30 = 30 / 365
atm = np.sqrt(np.interp(T30, Ts, [float(f.w(0.0)) for f in fits]) / T30)
vs = np.sqrt(np.interp(T30, Ts, [varswap.total_variance(f.w) for f in fits]) / T30)
day = np.datetime64(snap.time.astimezone(NEW_YORK).date(), "D")
vix_then = vix[np.searchsorted(dates, day, side="right") - 1] / 100.0
haircut = atm / vs
print(
    f"SPY {snap.time:%Y-%m-%d %H:%M} UTC: 30d ATM {100 * atm:.2f}, 30d var swap {100 * vs:.2f}, "
    f"VIX close {100 * vix_then:.2f}, ATM / var swap = {haircut:.3f}"
)


def summary(name, s):
    v = s.pnl / s.vega
    print(
        f"{name:<24} mean {100 * v.mean():6.2f}  median {100 * np.median(v):6.2f}  "
        f"sd {100 * v.std():5.2f}  win {np.mean(v > 0):5.1%}  "
        f"of premium {np.mean(s.pnl / s.premium):+6.1%}"
    )
    return v


print("\ndelta-hedged daily, P&L in vol points (P&L / entry vega)")
at_vix = scalp.scalp(S, iv)
at_atm = scalp.scalp(S, iv * haircut)
v_vix = summary("priced at VIX", at_vix)
v_atm = summary(f"priced at {haircut:.3f} VIX", at_atm)
even = brentq(lambda h: scalp.scalp(S, iv * h).pnl.mean(), 0.5, 1.0, xtol=1e-4)
print(f"break-even pricing vol: {even:.3f} VIX")
worst, best = np.argmin(v_atm), np.argmax(v_atm)
print(f"worst entry {entry[worst]} ({100 * v_atm[worst]:.1f})", end=", ")
print(f"best {entry[best]} ({100 * v_atm[best]:.1f})")
resid = (at_atm.pnl - at_atm.gamma_pnl) / at_atm.vega
print(
    f"gamma formula: corr {np.corrcoef(at_atm.pnl, at_atm.gamma_pnl)[0, 1]:.4f}, "
    f"residual sd {100 * resid.std():.2f} vol points"
)

print("\nhedge vol, priced at the ATM estimate")
vix_path = scalp.windows(vix / 100.0 * haircut, N)[:-1]
for name, sh in [("entry implied", None), ("current VIX", vix_path), ("realized (oracle)", rv)]:
    v = summary(name, scalp.scalp(S, iv * haircut, sigma_hedge=sh))
print(
    f"oracle minus implied: corr {np.corrcoef(v - v_atm, rv - iv * haircut)[0, 1]:.2f} with "
    f"realized - implied, {np.corrcoef(v - v_atm, np.abs(np.log(S[-1] / S[0])))[0, 1]:.2f} "
    "with the size of the move"
)

print(f"\nrebalancing with {1e4 * COST:.0f} bp per unit traded, priced at the ATM estimate")
ref = at_atm.pnl
policies = [("daily", {}), ("every 2 days", {"every": 2}), ("every 5 days", {"every": 5})]
policies += [(f"band {b:.2f}", {"band": b}) for b in (0.05, 0.1, 0.2)]
policies += [(f"WW, risk {g:g}", {"risk_aversion": g / S[0]}) for g in (1000, 100, 10)]
rows = []
print(f"{'policy':<18} trades  cost(vp)  track(vp)  mean(vp)  sd(vp)")
for name, kw in policies:
    s = scalp.scalp(S, iv * haircut, cost=COST, **kw)
    v = s.pnl / s.vega
    track = np.std((s.pnl + s.cost - ref) / s.vega)
    c = np.mean(s.cost / s.vega)
    rows.append((name, 100 * c, 100 * track))
    print(
        f"{name:<18} {s.trades.mean():6.1f}  {100 * c:8.3f}  {100 * track:9.3f}  "
        f"{100 * v.mean():8.2f}  {100 * v.std():6.2f}"
    )

monthly = slice(None, None, N)
year = entry[monthly].astype("datetime64[Y]").astype(int) + 1970
by_year = {y: v_atm[monthly][year == y].sum() for y in np.unique(year)}
print("\nnon-overlapping monthly straddles, vol points summed by year (ATM estimate)")
print(" ".join(f"{y}:{100 * p:+.0f}" for y, p in by_year.items()))

fig, ax = plt.subplots(2, 2, figsize=(11, 8.2))

a = ax[0, 0]
a.scatter(100 * iv, 100 * rv, s=2, color=BLUE, alpha=0.25, lw=0)
lim = [5, 100]
a.plot(lim, lim, color=INK, lw=0.8)
a.set_xscale("log")
a.set_yscale("log")
a.set_xlim(lim)
a.set_ylim(3, 120)
ticks = [5, 10, 20, 40, 80]
a.set_xticks(ticks, [str(t) for t in ticks])
a.set_yticks(ticks, [str(t) for t in ticks])
a.minorticks_off()
a.set_xlabel("VIX at entry")
a.set_ylabel(f"realized vol over the next {N} days")
a.set_title(f"VIX above realized on {np.mean(iv > rv):.0%} of days", fontsize=10)

a = ax[0, 1]
t = entry[monthly].astype("datetime64[D]")
a.plot(t, 100 * np.cumsum(v_vix[monthly]), color=ORANGE, lw=1.2, label="priced at VIX")
a.plot(t, 100 * np.cumsum(v_atm[monthly]), color=BLUE, lw=1.2, label=f"priced at {haircut:.2f} VIX")
a.axhline(0, color=INK, lw=0.6)
a.set_ylabel("cumulative P&L, vol points")
a.set_title("long a 21 day ATM straddle each month, hedged daily", fontsize=10)
a.legend(frameon=False, fontsize=9, loc="lower left")

a = ax[1, 0]
x, y = 100 * at_atm.gamma_pnl / at_atm.vega, 100 * at_atm.pnl / at_atm.vega
a.scatter(x, y, s=2, color=BLUE, alpha=0.25, lw=0)
lo, hi = np.percentile(np.r_[x, y], [0.05, 99.95])
a.plot([lo, hi], [lo, hi], color=INK, lw=0.8)
a.set_xlim(lo, hi)
a.set_ylim(lo, hi)
a.set_xlabel("sum of 1/2 gamma S^2 (R^2 - sigma^2 dt), vol points")
a.set_ylabel("hedged P&L, vol points")
a.set_title("daily closes: P&L against the gamma formula", fontsize=10)

a = ax[1, 1]
families = [("every", BLUE, 4), ("daily", BLUE, 4), ("band", ORANGE, 4), ("WW", GREEN, -11)]
for prefix, color, dy in families:
    pts = [r for r in rows if r[0].startswith(prefix)]
    a.plot([r[1] for r in pts], [r[2] for r in pts], color=color, lw=0.8, marker="o", ms=5)
    for name, c, tr in pts:
        a.annotate(name, (c, tr), xytext=(6, dy), textcoords="offset points", fontsize=8, color=INK)
a.set_xlabel(f"mean cost at {1e4 * COST:.0f} bp, vol points")
a.set_ylabel("tracking error against daily, vol points")
a.set_title("rebalancing rules: cost against hedging noise", fontsize=10)
a.set_xlim(0, 1.25 * max(r[1] for r in rows))
a.set_ylim(-0.1 * max(r[2] for r in rows), 1.2 * max(r[2] for r in rows))

for a in ax.flat:
    a.grid(color=GRID, lw=0.6)
    a.tick_params(colors=INK, labelsize=9)
    for sp in a.spines.values():
        sp.set_color(BAND)
fig.suptitle(f"Gamma scalping SPX, {dates[0]} to {dates[-1]}", fontsize=12)
fig.tight_layout()
fig.savefig(docs / "gamma_scalping.png", dpi=130)
