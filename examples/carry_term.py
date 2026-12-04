import sys
from datetime import date, datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vollab import carry as cy
from vollab import dividends as dv
from vollab import surface
from vollab.chains import NEW_YORK, SECONDS_PER_YEAR, load_snapshot, session_close
from vollab.history import Payouts, fetch_dividends, project_dividends
from vollab.rates import bill_curve

NAMES = sys.argv[1:] or ["KO", "XOM", "JNJ", "PG", "CVX", "PM", "MRK", "ABBV"]
KNOTS = (0.0, 0.25, 0.5)
TURN = (date(2026, 12, 23), date(2026, 12, 31))
N = 150
SESSION = np.datetime64("2026-11-13")
BLUE, ORANGE, GREEN, RED, GRID, INK = (
    "#2a78d6",
    "#eb6834",
    "#3a9a5b",
    "#c0392b",
    "#e3e2de",
    "#52514e",
)
COLORS = ["#2a78d6", "#eb6834", "#3a9a5b", "#c0392b", "#8e5bb5", "#b0892b", "#2fa3a3", "#777777"]
docs = Path(__file__).resolve().parent.parent / "docs"


def snapshot(pattern):
    return load_snapshot(sorted(Path("data/cboe").glob(pattern))[-1])


def years(days, now):
    out = []
    for d in days:
        d = d.astype(object)
        opens = datetime(d.year, d.month, d.day, 9, 30, tzinfo=NEW_YORK).astimezone(timezone.utc)
        out.append((np.datetime64(opens.replace(tzinfo=None), "s") - now).astype(float))
    return np.array(out) / SECONDS_PER_YEAR


def schedule(symbol, now, days):
    paid = fetch_dividends(symbol)
    day = now.astype("datetime64[D]")
    known = Payouts(paid.date[paid.date <= day], paid.amount[paid.date <= day])
    ahead = project_dividends(known, day, now + np.timedelta64(days, "D"))
    realized = dict(zip(paid.date[paid.date > day], paid.amount[paid.date > day], strict=True))
    return ahead, realized


def bp(x):
    return 1e4 * np.asarray(x)


def box_curve(pattern):
    spx = snapshot(pattern)
    spx = spx.select(spx.root == "SPXW")
    boxes = []
    for e in spx.expiries():
        c = spx.select(spx.expiry == e)
        T = float(c.T[0])
        if T < 14 / 365:
            continue
        c = c.select((c.bid > 0) & (c.ask > c.bid))
        calls, puts = c.select(c.is_call), c.select(~c.is_call)
        K, ic, ip = np.intersect1d(calls.strike, puts.strike, return_indices=True)
        spread = calls.ask[ic] - calls.bid[ic] + puts.ask[ip] - puts.bid[ip]
        box = cy.box_rate(K, calls.mid[ic], puts.mid[ip], T, spread**-2.0)
        boxes.append((T, box.r, box.sd_r))
    T, r, sd = np.array(boxes).T
    now = np.datetime64(spx.time.replace(tzinfo=None), "s")
    turn = [(session_close(d) - now).astype(float) / SECONDS_PER_YEAR for d in TURN]
    steps = cy.fit_forward_curve(T, r, sd, [0.0, *turn, 0.25, 0.5])
    return spx, steps, cy.fit_nelson_siegel(T, r, sd), T, r, sd


spx, curve, smooth, T_box, r_box, sd_box = box_curve("_SPX_20261113T19*.json")
bills = bill_curve(spx.time.date(), max_age=float("inf"))
print(f"SPXW box rates at {spx.time:%Y-%m-%d %H:%M} UTC, {len(T_box)} expiries")
for label, c in (("step forwards", curve), ("Nelson-Siegel", smooth)):
    print(f"  {label}: chi2 {np.sum(((c(T_box) - r_box) / sd_box) ** 2):.0f}")
print(
    "  forwards from",
    ", ".join(f"{365 * k:.0f}d {100 * f:.2f}%" for k, f in zip(curve.knots, curve.f, strict=True)),
)
print("  T     box     +-      NS     bills   basis")
for d in (21, 30, 60, 91, 182, 300):
    T = d / 365
    print(
        f"{d:4d}d  {100 * curve(T):6.3f}  {bp(curve.sd(T)[0]):4.1f}bp  {100 * smooth(T):6.3f}  "
        f"{100 * float(bills(T)):6.3f}  {bp(curve(T) - bills(T)):5.1f}bp"
    )

rows = {}
for name in NAMES:
    chain = snapshot(f"{name}_20261113*.json")
    now = np.datetime64(chain.time.replace(tzinfo=None), "s")
    S = chain.spot
    slices = cy.chain_slices(chain, 7 / 365, 1.2)
    ahead, realized = schedule(name, now, 450)
    t_div = years(ahead.date, now)
    out = cy.fit_chain(
        S,
        slices,
        curve,
        t_div,
        ahead.amount,
        0.25 * ahead.amount,
        KNOTS,
        sd_S=0.002 * S,
        n=N,
        max_iter=10,
    )
    f = out.fit
    on_bills = cy.fit_forwards(
        S,
        out.T,
        out.F,
        out.sd,
        bills,
        t_div,
        ahead.amount,
        0.25 * ahead.amount,
        KNOTS,
        sd_S=0.002 * S,
    )
    rows[name] = (f, on_bills, ahead, realized)
    print(
        f"\n{name} spot {S:.2f}, implied {f.S:.3f} +- {f.sd_S:.3f}, {f.n} expiries, "
        f"chi2 {f.chi2:.1f}, {out.iterations} passes"
    )
    print(
        "  borrow from",
        ", ".join(
            f"{12 * k:.0f}m {bp(b):+.0f} +- {bp(s):.0f}bp (bills {bp(b2):+.0f})"
            for k, b, s, b2 in zip(f.knots, f.b, f.sd_b, on_bills.b, strict=True)
        ),
    )
    for d, D0, D, s in zip(ahead.date, ahead.amount, f.D, f.sd_D, strict=False):
        seen = realized.get(d)
        paid = f"  paid {seen:.3f}" if seen is not None else ""
        print(f"  ex {d}  projected {D0:.3f}  implied {D:.3f} +- {s:.3f}{paid}")

spy = snapshot("SPY_20261118*.json")
now = np.datetime64(spy.time.replace(tzinfo=None), "s")
spy_bills = bill_curve(spy.time.date(), max_age=float("inf"))
_, spy_box, *_ = box_curve("_SPX_20261118*.json")
slices = cy.chain_slices(spy, 7 / 365, 2.2)
ahead, _ = schedule("SPY", now, 850)
t_div = years(ahead.date, now)
D0 = ahead.amount
spy_fit = cy.fit_chain(
    spy.spot, slices, spy_box, t_div, D0, 0.1 * D0, KNOTS, sd_S=0.01 * spy.spot, max_iter=10
)
g = spy_fit.fit
g_bills = cy.fit_forwards(
    spy.spot,
    spy_fit.T,
    spy_fit.F,
    spy_fit.sd,
    spy_bills,
    t_div,
    D0,
    0.1 * D0,
    KNOTS,
    sd_S=0.01 * spy.spot,
)
print(
    f"\nSPY quoted {spy.spot:.2f} after hours, close {spy.close:.2f}, "
    f"implied {g.S:.3f} +- {g.sd_S:.3f}, chi2 {g.chi2:.1f} on {g.n} expiries"
)
divs = g.dividends()
flat, discrete = [], []
for s in slices:
    r = float(spy_box(s.T))
    F_old = surface.american_forward(g.S, s.K, s.call, s.put, s.T, r)
    F_new = surface.american_forward(g.S, s.K, s.call, s.put, s.T, r, divs=divs)
    flat.append(r - np.log(F_old / g.S) / s.T)
    discrete.append(dv.implied_carry(F_new, g.S, s.T, r, divs))
    print(
        f"  {365 * s.T:5.0f}d  yield {bp(flat[-1]):6.1f}bp  borrow {bp(discrete[-1]):+6.1f}bp  "
        f"F gap {F_new - F_old:+.3f}"
    )
for label, fit in (("box rates", g), ("bills", g_bills)):
    terms = zip(fit.b, fit.sd_b, strict=True)
    print(f"  borrow on {label}:", ", ".join(f"{bp(b):+.1f} +- {bp(s):.1f}bp" for b, s in terms))

fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=150)
ax = axes[0, 0]
grid = np.linspace(T_box.min(), T_box.max(), 300)
ax.errorbar(
    365 * T_box,
    100 * r_box,
    yerr=100 * sd_box,
    fmt="o",
    ms=3,
    color=BLUE,
    lw=0.8,
    capsize=0,
    label="SPXW box rate per expiry",
)
ax.plot(365 * grid, 100 * curve(grid), color=BLUE, lw=1.6, label="step forwards, turn 23 to 31 Dec")
ax.plot(365 * grid, 100 * smooth(grid), color=GREEN, lw=1.2, ls="--", label="Nelson-Siegel")
ax.plot(365 * grid, 100 * bills(grid), color=ORANGE, lw=1.6, label="Treasury bills")
ax.set_xscale("log")
ticks = [14, 30, 60, 100, 200, 300]
ax.set_xticks(ticks, [str(t) for t in ticks])
ax.minorticks_off()
ax.set_xlabel("days to expiry")
ax.set_ylabel("zero rate (%)")
ax.set_title("option-implied financing against bills, 13 Nov 2026", loc="left", fontsize=10)
ax.set_ylim(3.6, 6.0)
ax.legend(frameon=False, fontsize=8, loc="upper left")

ax = axes[0, 1]
T_spy = np.array([s.T for s in slices])
ax.plot(365 * T_spy, bp(flat), "o-", color=ORANGE, ms=4, lw=1.2, label="flat yield (old)")
ax.plot(
    365 * T_spy, bp(discrete), "o-", color=BLUE, ms=4, lw=1.2, label="borrow, discrete dividends"
)
grid = np.linspace(T_spy.min(), T_spy.max(), 300)
ax.plot(365 * grid, bp(g.borrow(grid)), color=BLUE, lw=0.9, ls="--", label="fitted borrow curve")
for t in t_div[t_div < T_spy.max()]:
    ax.axvline(365 * t, color=GRID, lw=1.0, zorder=0)
ax.axhline(0.0, color=INK, lw=0.8, alpha=0.6)
ax.set_xlabel("days to expiry (grey: projected ex-dates)")
ax.set_ylabel("carry (bp a year)")
ax.set_title(
    "SPY, 17 Nov close, box-rate discounting: where the dividend goes", loc="left", fontsize=10
)
ax.legend(frameon=False, fontsize=8)

ax = axes[1, 0]
for (name, (f, _, ahead, _)), c in zip(rows.items(), COLORS, strict=False):
    days = (ahead.date[: len(f.D)] - SESSION).astype(int)
    ax.errorbar(
        days + 2 * list(rows).index(name),
        f.D / ahead.amount[: len(f.D)],
        yerr=f.sd_D / ahead.amount[: len(f.D)],
        fmt="o",
        ms=3.5,
        color=c,
        lw=0.9,
        capsize=0,
        label=name,
    )
ax.axhline(1.0, color=INK, lw=0.8, alpha=0.6)
ax.set_xlabel("days from 13 Nov to the projected ex-date")
ax.set_ylabel("implied / projected dividend")
ax.set_title("per-ex-date dividends from one joint fit per name", loc="left", fontsize=10)
ax.set_ylim(0.5, 1.5)
ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper left")

ax = axes[1, 1]
x = np.arange(len(rows))
front = [f.b[0] for f, *_ in rows.values()]
front_sd = [f.sd_b[0] for f, *_ in rows.values()]
front_bills = [fb.b[0] for _, fb, *_ in rows.values()]
ax.bar(x - 0.2, bp(front), 0.4, yerr=bp(front_sd), color=BLUE, label="discounting at box rates")
ax.bar(x + 0.2, bp(front_bills), 0.4, color=ORANGE, label="discounting at bills")
ax.axhline(0.0, color=INK, lw=0.8, alpha=0.6)
ax.set_xticks(x, list(rows))
ax.set_ylabel("borrow, first 3 months (bp a year)")
ax.set_title("the rate basis lands in the borrow if bills are used", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8)
for ax in axes.ravel():
    ax.grid(True, color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
fig.tight_layout()
fig.savefig(docs / "carry.png")
print("wrote docs/carry.png")
