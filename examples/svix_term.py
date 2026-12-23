import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vollab import chains, har, history, rates, svix, vix
from vollab.chains import NEW_YORK

BLUE, ORANGE, GREEN, PURPLE = "#2a78d6", "#eb6834", "#3a9a5b", "#7d5ba6"
GRID, INK, GREY = "#e3e2de", "#52514e", "#a8a7a2"
docs = Path(__file__).resolve().parent.parent / "docs" / "img"
A = 252.0
INDICES = {"VIX9D": 9, "VIX": 30, "VIX3M": 93, "VIX6M": 184, "VIX1Y": 365}

payload = json.loads(chains.snapshots("_SPX")[-1].read_text())
now = datetime.fromisoformat(payload["data"]["last_trade_time"]).replace(second=0, tzinfo=NEW_YORK)
S = float(payload["data"]["current_price"])
curve = rates.bill_curve(now.date(), max_age=np.inf)
strips = vix.strips(payload)

rows = []
for e in vix.monthly(list(strips)):
    n = e.minutes(now)
    if n < 7 * 1440:
        continue
    T = n / vix.MINUTES_PER_YEAR
    R = float(curve(T))
    try:
        t = vix.term(strips[e], n, R)
    except ValueError:
        continue
    D = np.exp(-R * T)
    s2 = svix.strip(t.K, t.Q, t.F, T, D)
    rows.append((e.day, T, t.variance, s2, svix.premium_bound(s2, S, t.F, D), len(t.K)))

print(f"SPX {S:.2f} at {now:%Y-%m-%d %H:%M} New York, monthly expiries")
print("expiry        days  strikes   VIX     SVIX    VIX^2-SVIX^2  Martin bound")
for day, T, v2, s2, lb, nk in rows:
    print(
        f"{day}  {365 * T:5.0f}  {nk:7d}  {100 * np.sqrt(v2):6.2f}  {100 * np.sqrt(s2):6.2f}"
        f"  {1e4 * (v2 - s2):10.1f}  {100 * lb:9.2f}%"
    )

spx = history.fetch_history("SPX")
r = np.r_[np.nan, np.log(spx.close[1:] / spx.close[:-1])]
start = np.datetime64("2011-01-04")
print(f"\nimplied against realized SPX variance, common sample from {start}")
print("index   days  h   implied  realized  premium var pts (NW se)  short Sharpe")
term = []
for name, days in INDICES.items():
    ix = history.fetch_history(name)
    h = round(days * A / 365)
    rv = A * har.ahead(r * r, h)
    d, j, k = np.intersect1d(ix.date, spx.date, return_indices=True)
    iv = (ix.close[j] / 100.0) ** 2
    prem = iv - rv[k]
    use = (d >= start) & np.isfinite(prem)
    f = har.ols(np.ones((use.sum(), 1)), prem[use], hac=h)
    entry = np.flatnonzero(use)[::h]
    pnl = prem[entry] / (2.0 * np.sqrt(iv[entry]))
    sharpe = pnl.mean() / pnl.std() * np.sqrt(A / h)
    term.append((days, iv[use].mean(), rv[k][use].mean(), f.beta[0], f.se[0], sharpe))
    print(
        f"{name:6s} {days:4d} {h:3d}   {100 * np.sqrt(iv[use].mean()):6.2f}   "
        f"{100 * np.sqrt(rv[k][use].mean()):6.2f}    {1e4 * f.beta[0]:6.1f} ({1e4 * f.se[0]:4.1f})"
        f"         {sharpe:5.2f}"
    )

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK, "axes.labelcolor": INK})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

days = np.array([365 * row[1] for row in rows])
v2, s2, lb = (np.array([row[i] for row in rows]) for i in (2, 3, 4))
ax1.plot(days, 100 * np.sqrt(v2), "o-", color=BLUE, ms=4, lw=1.6, label="VIX-style (log contract)")
ax1.plot(days, 100 * np.sqrt(s2), "o-", color=ORANGE, ms=4, lw=1.6, label="SVIX (simple variance)")
ax1.set_xscale("log")
ax1.set_xticks([7, 30, 90, 365, 730, 1825], ["1w", "1m", "3m", "1y", "2y", "5y"])
ax1.set_xlabel("time to expiry")
ax1.set_ylabel("vol (%)")
ax1b = ax1.twinx()
ax1b.plot(days, 100 * lb, "s--", color=GREEN, ms=3.5, lw=1.2, label="Martin bound (rhs)")
ax1b.set_ylabel("equity premium lower bound (% a year)", color=GREEN)
ax1b.tick_params(axis="y", colors=GREEN)
ax1b.set_ylim(0, 1.15 * 100 * lb.max())
lines = ax1.get_legend_handles_labels()
lines2 = ax1b.get_legend_handles_labels()
ax1.legend(
    lines[0] + lines2[0], lines[1] + lines2[1], frameon=False, fontsize=8.5, loc="lower right"
)
ax1.set_title(f"SPX strips on {now:%d %b %Y}")

td = np.array([t[0] for t in term])
ax2.plot(
    td,
    [100 * np.sqrt(t[1]) for t in term],
    "o-",
    color=BLUE,
    lw=1.6,
    label="implied (mean of VIX^2)",
)
ax2.plot(
    td,
    [100 * np.sqrt(t[2]) for t in term],
    "o-",
    color=GREY,
    lw=1.6,
    label="realized over the horizon",
)
ax2.set_xscale("log")
ax2.set_xticks(td, ["9D", "30D", "3M", "6M", "1Y"])
ax2.set_xlabel("Cboe index horizon")
ax2.set_ylabel("vol (%)")
ax2c = ax2.twinx()
pm = np.array([1e4 * t[3] for t in term])
pse = np.array([1e4 * t[4] for t in term])
ax2c.errorbar(
    td, pm, yerr=2 * pse, fmt="s", color=PURPLE, ms=4, capsize=2, label="premium, 2 NW se (rhs)"
)
ax2c.set_ylabel("variance premium (var pts)", color=PURPLE)
ax2c.tick_params(axis="y", colors=PURPLE)
ax2c.set_ylim(0, 1.3 * (pm + 2 * pse).max())
lines = ax2.get_legend_handles_labels()
lines2 = ax2c.get_legend_handles_labels()
ax2.legend(
    lines[0] + lines2[0], lines[1] + lines2[1], frameon=False, fontsize=8.5, loc="upper left"
)
ax2.set_title("Premium by horizon, 2011 to 2026")

for ax in (ax1, ax2):
    ax.grid(color=GRID, lw=0.8)
    ax.spines[["top"]].set_visible(False)
for ax in (ax1b, ax2c):
    ax.spines[["top"]].set_visible(False)
fig.tight_layout()
fig.savefig(docs / "svix_term.png", dpi=150)
