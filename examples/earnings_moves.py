import json
import os
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vollab import chains, correlation, earnings, rates, realized, vix
from vollab.chains import NEW_YORK

BLUE, ORANGE, GREY, INK, GRID = "#2a78d6", "#eb6834", "#a8a7a2", "#52514e", "#e3e2de"
docs = Path(__file__).resolve().parent.parent / "docs" / "img"
R2_MIN = 0.8

holdings = correlation.fetch_holdings().top(50)
rows = []
for sym in holdings.ticker:
    payload = json.loads(chains.snapshots(sym)[-1].read_text())
    now = datetime.fromisoformat(payload["timestamp"]).replace(tzinfo=timezone.utc)
    curve = rates.bill_curve(now.astimezone(NEW_YORK).date())
    roots = {sym, sym.replace(".", "")}
    picked, T, iv = vix.atm_term(vix.strips(payload), now, curve, roots, max_days=100)
    days = [e.day for e in picked]
    tau = earnings.trading_tau(now, days)
    v = iv * iv * T / tau
    f = earnings.locate(tau, v)
    rows.append((sym, now, days, tau, v, f, 1.0 - f.sse / f.sse0))

print(f"options snapshot {rows[0][1].astimezone(NEW_YORK):%Y-%m-%d %H:%M} New York")
print("event located where the term structure jumps (R^2 of the fit with a jump against flat)")
print("name    after         before        ex-event vol  jump sd  normal move    R^2")
located = []
for sym, _, days, _, _, f, r2 in sorted(rows, key=lambda r: r[2][r[5].split]):
    if r2 < R2_MIN or f.J2 == 0.0:
        continue
    located.append((sym, days, f))
    prev = days[f.split - 1].isoformat() if f.split else "*"
    print(
        f"{sym:6s}  {prev:12s}  {days[f.split]}    {100 * f.sigma:6.1f}%"
        f"   {100 * np.sqrt(f.J2):6.2f}%     {100 * f.move:5.2f}%   {r2:5.3f}"
    )
print(f"{len(located)} of {len(rows)} names with R^2 >= {R2_MIN}")
print("* before the first expiry: a falling term structure would fit the same way")

if os.environ.get("SEC_USER_AGENT"):
    print("\nimplied move against past reaction-day moves (8-K item 2.02 acceptance times)")
    print("name    implied   mean |move| last 12   median   max   quarters above implied")
    for sym, _, f in located:
        stamps = earnings.announcements(sym)
        bars = realized.fetch_bars(sym.replace(".", "-"), start="2010-01-01")
        m = earnings.reaction_moves(stamps, bars.date, bars.close)
        a = np.abs(m.ret[-12:])
        print(
            f"{sym:6s}  {100 * f.move:5.2f}%   {100 * a.mean():5.2f}%            "
            f"{100 * np.median(a):5.2f}%  {100 * a.max():5.2f}%   {np.sum(a > f.move)} of {len(a)}"
        )
else:
    print("\nset SEC_USER_AGENT (name and email, as SEC asks) to compare with past reaction moves")

show = sorted(located, key=lambda x: -x[2].J2)[:4]
fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
for ax, (sym, _, f) in zip(axes.flat, show, strict=False):
    tau, v = next((r[3], r[4]) for r in rows if r[0] == sym)
    n = tau * earnings.TRADING_YEAR
    grid = np.linspace(n[0] * 0.8, n[-1], 400)
    after = np.where(grid >= 0.5 * (n[f.split] + (n[f.split - 1] if f.split else 0.0)), 1.0, 0.0)
    fit = np.sqrt(f.sigma2 + f.J2 * after / (grid / earnings.TRADING_YEAR))
    ax.plot(grid, 100 * fit, color=BLUE, lw=1.6, label="flat vol plus one jump")
    ax.scatter(n, 100 * np.sqrt(v), s=22, color=ORANGE, zorder=3, label="ATM implied, trading time")
    ax.axhline(100 * f.sigma, color=GREY, lw=1.0, ls="--", label="ex-event vol")
    ax.set_title(
        f"{sym}: jump sd {100 * np.sqrt(f.J2):.1f}%, normal move {100 * f.move:.1f}%",
        fontsize=10,
        color=INK,
    )
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
for ax in axes[1]:
    ax.set_xlabel("trading days to expiry")
for ax in axes[:, 0]:
    ax.set_ylabel("implied vol (%)")
axes[0, 0].legend(frameon=False, fontsize=8)
fig.suptitle(
    f"Earnings jumps read off the term structure, {rows[0][1].astimezone(NEW_YORK):%d %b %Y}",
    color=INK,
)
fig.tight_layout()
fig.savefig(docs / "earnings_term.png", dpi=130)
