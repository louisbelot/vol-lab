import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vollab import chains, correlation, earnings, har, history, rates, realized, vix
from vollab.chains import NEW_YORK

BLUE, ORANGE, GREEN, GREY = "#2a78d6", "#eb6834", "#3a9a5b", "#a8a7a2"
GRID, INK = "#e3e2de", "#52514e"
docs = Path(__file__).resolve().parent.parent / "docs" / "img"
DAYS, H, R2_MIN = 91, 63, 0.8
RECENT = np.datetime64("2021-01-04")
TARGET = DAYS / 365.0

holdings = correlation.fetch_holdings().top(50)


def snapshot(sym):
    payload = json.loads(chains.snapshots(sym)[-1].read_text())
    now = datetime.fromisoformat(payload["timestamp"]).replace(tzinfo=timezone.utc)
    return payload, now


payload, stamp = snapshot("_SPX")
curve = rates.bill_curve(stamp.astimezone(NEW_YORK).date())
_, T, iv = vix.atm_term(vix.strips(payload), stamp, curve, {"SPX", "SPXW"}, max_days=200)
index_var = correlation.constant_maturity(T, iv * iv * T, TARGET)

horizon = (stamp + timedelta(days=DAYS)).astimezone(NEW_YORK).date()
var, jump, loose = [], [], []
for sym in holdings.ticker:
    payload, now = snapshot(sym)
    roots = {sym, sym.replace(".", "")}
    picked, T, iv = vix.atm_term(vix.strips(payload), now, curve, roots, max_days=200)
    var.append(correlation.constant_maturity(T, iv * iv * T, TARGET))
    near = T <= 100 / 365.0
    days = [e.day for e, keep in zip(picked, near, strict=True) if keep]
    tau = earnings.trading_tau(now, days)
    f = earnings.locate(tau, iv[near] ** 2 * T[near] / tau)
    inside = f.split == 0 or days[f.split - 1] < horizon
    r2 = 1.0 - f.sse / f.sse0
    jump.append(f.J2 / TARGET if inside and r2 >= R2_MIN else 0.0)
    loose.append(f.J2 / TARGET if inside else 0.0)
var, jump, loose = map(np.array, (var, jump, loose))
w = holdings.weight

cor3m = history.fetch_history("COR3M")
rho = correlation.implied(index_var, w, var)
rho_ex = correlation.implied(index_var, w, var, jump)
rho_loose = correlation.implied(index_var, w, var, loose)
avg_vol = np.sum(w * np.sqrt(var))
print(f"{stamp.astimezone(NEW_YORK):%Y-%m-%d %H:%M} New York, {DAYS} day ATM vols, top 50 of SPY")
print(f"SPX {100 * np.sqrt(index_var):.2f}%, weighted single-name vol {100 * avg_vol:.2f}%")
print(f"implied correlation             {100 * rho:6.2f}")
print(f"  ex-earnings, located events   {100 * rho_ex:6.2f}  ({np.sum(jump > 0)} names)")
print(f"  ex-earnings, every fit        {100 * rho_loose:6.2f}  ({np.sum(loose > 0)} names)")
print(f"Cboe COR3M close {cor3m.date[-1]}   {cor3m.close[-1]:6.2f}")

spx = realized.fetch_bars("^GSPC", start="1990-01-01")
start = np.datetime64("2010-01-04")
d = spx.date[spx.date >= start]
close = np.full((len(d), len(w)), np.nan)
for j, sym in enumerate(holdings.ticker):
    b = realized.fetch_bars(sym.replace(".", "-"), start="2010-01-01")
    _, a, k = np.intersect1d(d, b.date, return_indices=True)
    close[a, j] = b.close[k]
R = np.diff(np.log(close), axis=0)
r_index = np.diff(np.log(spx.close[spx.date >= start]))
roll = correlation.rolling(R, r_index, w, H)

fwd_equi = np.full(len(d), np.nan)
fwd_pair = np.full(len(d), np.nan)
t = roll.end - H
fwd_equi[t], fwd_pair[t] = roll.equi, roll.pair
last = slice(len(R) - 252, len(R))
basket = R[last] @ w
print("\nlast 252 sessions, realized")
print(
    f"SPX vol {100 * np.sqrt(252 * np.mean(r_index[last] ** 2)):.2f}%, top 50 basket vol"
    f" {100 * np.sqrt(252 * np.mean(basket**2)):.2f}%"
)
eq_spx = correlation.equicorrelation(R[last], r_index[last], w)
eq_basket = correlation.equicorrelation(R[last], basket, w)
print(
    f"equicorrelation against SPX {100 * eq_spx:.2f}, against the basket {100 * eq_basket:.2f},"
    f" weighted pairwise {100 * correlation.pairwise(R[last], w):.2f}"
)

dates, i, j = np.intersect1d(d, cor3m.date, return_indices=True)
implied = cor3m.close[j] / 100.0
equi, pair = fwd_equi[i], fwd_pair[i]
use = np.isfinite(equi)

print(f"\nCOR3M against SPX equicorrelation over the next {H} sessions, today's top 50 basket")
print("period       implied  realized  premium  share > 0")
for lo, hi in (("2010", "2016"), ("2016", "2021"), ("2021", "2024"), ("2024", "2027")):
    sel = use & (dates >= np.datetime64(lo)) & (dates < np.datetime64(hi))
    prem = implied[sel] - equi[sel]
    print(
        f"{lo}-{int(hi) - 1}    {100 * implied[sel].mean():6.2f}   {100 * equi[sel].mean():6.2f}"
        f"    {100 * prem.mean():5.2f}     {np.mean(prem > 0):.2f}"
    )

recent = use & (dates >= RECENT)
print(f"\nfrom {RECENT} to {dates[use][-1]}, Newey-West with {H} lags")
print("measure                 implied  realized  premium (se)   share > 0")
for name, real in (("SPX equicorrelation", equi), ("weighted pairwise", pair)):
    prem = implied[recent] - real[recent]
    f = har.ols(np.ones((recent.sum(), 1)), prem, hac=H)
    print(
        f"{name:22s}  {100 * implied[recent].mean():6.2f}   {100 * real[recent].mean():6.2f}"
        f"    {100 * f.beta[0]:5.2f} ({100 * f.se[0]:4.2f})    {np.mean(prem > 0):5.2f}"
    )

fig, (ax, bx) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True, height_ratios=[2, 1])
keep = dates >= RECENT
x = dates[keep].astype(object)
implied, equi, pair = implied[keep], equi[keep], pair[keep]
ax.plot(x, 100 * implied, color=BLUE, lw=1.0, label="Cboe COR3M (implied, 3 months)")
ax.plot(
    x, 100 * equi, color=ORANGE, lw=1.0, label=f"realized, SPX equicorrelation, next {H} sessions"
)
ax.plot(x, 100 * pair, color=GREEN, lw=0.8, alpha=0.8, label="realized, weighted pairwise")
ax.set_ylabel("correlation x 100")
ax.legend(frameon=False, fontsize=9, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
prem = 100 * (implied - equi)
bx.fill_between(x, 0, prem, where=prem >= 0, color=BLUE, alpha=0.5, lw=0)
bx.fill_between(x, 0, prem, where=prem < 0, color=ORANGE, alpha=0.6, lw=0)
bx.axhline(0.0, color=GREY, lw=0.8)
bx.set_ylabel("implied minus realized")
for a in (ax, bx):
    a.grid(color=GRID, lw=0.8)
    a.set_axisbelow(True)
fig.suptitle("Implied correlation against the correlation that followed, top 50 of SPY", color=INK)
fig.tight_layout()
fig.savefig(docs / "dispersion.png", dpi=130)
