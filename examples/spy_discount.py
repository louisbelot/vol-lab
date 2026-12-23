from dataclasses import replace
from datetime import date, datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vollab import carry as cy
from vollab import core, surface, svi
from vollab.chains import NEW_YORK, SECONDS_PER_YEAR, load_snapshot, session_close
from vollab.history import Payouts, fetch_dividends, project_dividends
from vollab.rates import bill_curve

TURN = (date(2026, 12, 23), date(2026, 12, 31))
BACKEND = "cpp" if core.available() else "numpy"
BLUE, ORANGE, GREEN, GRID, INK = "#2a78d6", "#eb6834", "#3a9a5b", "#e3e2de", "#52514e"
docs = Path(__file__).resolve().parent.parent / "docs" / "img"


def snapshot(pattern):
    return load_snapshot(sorted(Path("data/cboe").glob(pattern))[-1])


spx = snapshot("_SPX_20261118*.json")
spy = snapshot("SPY_20261118*.json")
now = np.datetime64(spy.time.replace(tzinfo=None), "s")

T_box, r_box, sd_box = cy.box_rates(spx)
turn = [(session_close(d) - now).astype(float) / SECONDS_PER_YEAR for d in TURN]
box = cy.fit_forward_curve(T_box, r_box, sd_box, [0.0, *turn, 0.25, 0.5])
bills = bill_curve(spy.time.date(), max_age=float("inf"))

paid = fetch_dividends("SPY")
day = now.astype("datetime64[D]")
ahead = project_dividends(
    Payouts(paid.date[paid.date <= day], paid.amount[paid.date <= day]),
    day,
    now + np.timedelta64(850, "D"),
)
opens = [datetime(*d.astype(object).timetuple()[:3], 9, 30, tzinfo=NEW_YORK) for d in ahead.date]
t_div = (
    np.array(
        [(np.datetime64(o.astimezone(timezone.utc).replace(tzinfo=None), "s") - now) for o in opens]
    ).astype(float)
    / SECONDS_PER_YEAR
)
slices = cy.chain_slices(spy, 7 / 365, 2.2)
fit = cy.fit_chain(
    spy.spot,
    slices,
    box,
    t_div,
    ahead.amount,
    0.1 * ahead.amount,
    (0.0, 0.25, 0.5),
    sd_S=0.01 * spy.spot,
    max_iter=10,
    backend=BACKEND,
).fit
divs = fit.dividends()
chain = replace(spy, spot=fit.S)
print(f"SPY quoted {spy.spot:.2f}, close {spy.close:.2f}, implied spot {fit.S:.3f}")

variants = {
    "bills, flat yield": dict(rate=bills, divs=None),
    "box, flat yield": dict(rate=box, divs=None),
    "box, discrete dividends": dict(rate=box, divs=divs),
}
T_of = dict(zip(chain.expiry, chain.T, strict=True))
quoted = {s.T for s in slices}
smiles = {name: [] for name in variants}
for e in [e for e in chain.expiries() if T_of[e] in quoted]:
    T = float(T_of[e])
    for name, v in variants.items():
        s = surface.smile(
            chain, e, r=float(v["rate"](T)), american=True, divs=v["divs"], backend=BACKEND
        )
        smiles[name].append(s)


def atm(s):
    return float(np.sqrt(np.interp(0.0, s.k, s.w) / s.T))


def wing(s, z):
    return float(np.sqrt(np.interp(z * np.sqrt(s.T) * atm(s), s.k, s.w) / s.T))


def svi_rmse(s):
    p = svi.fit_smile(s, no_butterfly=True)
    model = np.sqrt(p.w(s.k) / s.T)
    return float(np.sqrt(np.mean((model - s.iv) ** 2)))


days = np.array([365 * s.T for s in smiles["bills, flat yield"]])
table = {
    name: np.array([[atm(s), wing(s, -1.0), wing(s, 1.0), s.F, svi_rmse(s)] for s in rows])
    for name, rows in smiles.items()
}
base = table["bills, flat yield"]
print(f"\n{'days':>5} {'F bills':>9} {'dF box':>7} {'dF divs':>8}   ATM vol and moves (vol pts)")
for i, d in enumerate(days):
    b, x, y = base[i], table["box, flat yield"][i], table["box, discrete dividends"][i]
    print(
        f"{d:5.0f} {b[3]:9.3f} {x[3] - b[3]:+7.3f} {y[3] - x[3]:+8.3f}   "
        f"{100 * b[0]:5.2f}  box {100 * (x[0] - b[0]):+.3f}  divs {100 * (y[0] - x[0]):+.3f}  "
        f"put wing {100 * (y[1] - b[1]):+.3f}  call wing {100 * (y[2] - b[2]):+.3f}"
    )
for name, t in table.items():
    print(f"SVI rmse, {name}: median {100 * np.median(t[:, 4]):.3f} vol pts")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150)
ax = axes[0]
x, y = table["box, flat yield"], table["box, discrete dividends"]
ax.plot(
    days,
    100 * (x[:, 0] - base[:, 0]),
    "o-",
    color=ORANGE,
    ms=3.5,
    lw=1.2,
    label="ATM: box rates instead of bills",
)
ax.plot(
    days,
    100 * (y[:, 0] - x[:, 0]),
    "o-",
    color=BLUE,
    ms=3.5,
    lw=1.2,
    label="ATM: discrete dividends instead of a yield",
)
ax.plot(
    days,
    100 * (y[:, 1] - x[:, 1]),
    "s--",
    color=BLUE,
    ms=3,
    lw=0.9,
    alpha=0.7,
    label="1 sd put wing: discrete dividends",
)
for t in divs.t[divs.t < days.max() / 365]:
    ax.axvline(365 * t, color=GRID, lw=1.0, zorder=0)
ax.axhline(0.0, color=INK, lw=0.8, alpha=0.6)
ax.set_xscale("log")
ticks = [7, 14, 30, 60, 100, 200, 400, 800]
ax.set_xticks(ticks, [str(t) for t in ticks])
ax.minorticks_off()
ax.set_xlabel("days to expiry (grey: ex-dates)")
ax.set_ylabel("implied vol change (vol points)")
ax.set_title(
    "SPY 17 Nov close: what the discount curve and dividends move", loc="left", fontsize=10
)
ax.legend(frameon=False, fontsize=8)

ax = axes[1]
ax.plot(
    days,
    1e4 * (x[:, 3] / base[:, 3] - 1.0),
    "o-",
    color=ORANGE,
    ms=3.5,
    lw=1.2,
    label="box rates instead of bills",
)
ax.plot(
    days,
    1e4 * (y[:, 3] / x[:, 3] - 1.0),
    "o-",
    color=BLUE,
    ms=3.5,
    lw=1.2,
    label="discrete dividends instead of a yield",
)
for t in divs.t[divs.t < days.max() / 365]:
    ax.axvline(365 * t, color=GRID, lw=1.0, zorder=0)
ax.axhline(0.0, color=INK, lw=0.8, alpha=0.6)
ax.set_xscale("log")
ax.set_xticks(ticks, [str(t) for t in ticks])
ax.minorticks_off()
ax.set_xlabel("days to expiry")
ax.set_ylabel("forward change (bp of F)")
ax.set_title("de-Americanized forward", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(docs / "spy_discount.png")
