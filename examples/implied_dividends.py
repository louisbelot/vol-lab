import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vollab import dividends as dv
from vollab.chains import NEW_YORK, SECONDS_PER_YEAR, fetch_cboe
from vollab.history import fetch_dividends, project_dividends
from vollab.rates import bill_curve
from vollab.surface import american_forward, parity_forward

SYMBOLS = sys.argv[1:] or ["XOM", "KO"]
MAX_DAYS = 400
N = 300
M = 8
BLUE, ORANGE, GREEN, RED, GRID, INK = (
    "#2a78d6",
    "#eb6834",
    "#3a9a5b",
    "#c0392b",
    "#e3e2de",
    "#52514e",
)
docs = Path(__file__).resolve().parent.parent / "docs" / "img"


def ex_instant(day: np.datetime64) -> np.datetime64:
    d = day.astype(object)
    opens = datetime(d.year, d.month, d.day, 9, 30, tzinfo=NEW_YORK).astimezone(timezone.utc)
    return np.datetime64(opens.replace(tzinfo=None), "s")


def quotes(chain, expiry):
    c = chain.select(chain.expiry == expiry)
    c = c.select((c.bid > 0) & (c.ask > c.bid) & (c.ask - c.bid < 0.3 * c.mid))
    calls, puts = c.select(c.is_call), c.select(~c.is_call)
    K, ic, ip = np.intersect1d(calls.strike, puts.strike, return_indices=True)
    spread = calls.ask[ic] - calls.bid[ic] + puts.ask[ip] - puts.bid[ip]
    return K, calls.mid[ic], puts.mid[ip], spread


paid_last = {}


def study(symbol: str) -> list[dict]:
    chain = fetch_cboe(symbol)
    now = np.datetime64(chain.time.replace(tzinfo=None), "s")
    curve = bill_curve(chain.time.date())
    paid = fetch_dividends(symbol)
    paid_last[symbol] = paid.amount[-1]
    horizon = now + np.timedelta64(MAX_DAYS, "D")
    ahead = project_dividends(paid, now.astype("datetime64[D]"), horizon)
    t_ex = np.array([(ex_instant(d) - now).astype(float) / SECONDS_PER_YEAR for d in ahead.date])
    divs = dv.Dividends.of(t_ex, ahead.amount)
    S = chain.spot
    print(f"\n{symbol} spot {S:.2f} at {chain.time:%Y-%m-%d %H:%M} UTC")
    listed = ", ".join(f"{d} {a:.2f}" for d, a in zip(ahead.date, ahead.amount, strict=True))
    print("projected ex-dates", listed)

    rows = []
    for expiry in chain.expiries():
        T = (expiry - now).astype(float) / SECONDS_PER_YEAR
        if T < 3 / 365 or T > MAX_DAYS / 365:
            continue
        K, call, put, spread = quotes(chain, expiry)
        if len(K) < 6:
            continue
        r = float(curve(T))
        i = dv.near_forward(call, put, M)
        K, call, put, w = K[i], call[i], put[i], spread[i] ** -2.0
        before = divs.before(T)
        borrow = dv.implied_borrow(S, K, call, put, T, r, divs, N, w)
        F = dv.forward(S, T, r, divs, borrow)
        sd_F = np.exp(r * T) / np.sqrt(12.0 * w.sum())
        row = dict(
            expiry=str(expiry)[:10],
            days=T * 365,
            r=r,
            n_div=len(before.t),
            F=F,
            F_euro=parity_forward(K, call, put, np.exp(-r * T)),
            F_yield=american_forward(S, K, call, put, T, r),
            borrow=borrow,
            sd_borrow=sd_F / (F * T),
        )
        if len(before.t):
            row["scale"] = dv.implied_dividend(S, K, call, put, T, r, divs, 0.0, N, w)
            grown = np.sum(before.D * np.exp(r * (T - before.t)))
            row["sd_scale"] = sd_F / grown
        rows.append(row)
        div = f"dividends x {row['scale']:.3f} +- {row['sd_scale']:.3f}" if "scale" in row else ""
        print(
            f"{row['expiry']} {row['days']:5.0f}d divs {row['n_div']} "
            f"F {row['F']:8.3f} euro {row['F_euro'] - row['F']:+.3f} "
            f"yield {row['F_yield'] - row['F']:+.3f} "
            f"borrow {1e4 * borrow:+6.1f} +- {1e4 * row['sd_borrow']:5.1f}bp  {div}"
        )
    return rows


results = {s: study(s) for s in SYMBOLS}

S0, T0, r0, sigma0 = 100.0, 3.0, 0.05, 0.2
paper = dv.Dividends.of([1.0, 2.0], 2.0)
K = np.linspace(60.0, 160.0, 51)
exact = dv.european(S0, K, T0, r0, sigma0, paper)
scaled = sigma0 * S0 / (S0 - paper.pv(T0, r0))
models = {
    "escrowed spot": dv.escrowed(S0, K, T0, r0, sigma0, paper),
    "escrowed, vol x S / (S - PV)": dv.escrowed(S0, K, T0, r0, scaled, paper),
    "Bos-Vandermark": dv.bos_vandermark(S0, K, T0, r0, sigma0, paper),
    "lattice, n = 400": dv.price(S0, K, T0, r0, sigma0, paper, american=False),
}
print(f"\nEuropean calls, S {S0:g}, T {T0:g}, r {r0:g}, sigma {sigma0:g}, 2.00 at t = 1 and 2")
for name, px in models.items():
    err = px - exact
    print(f"{name:26s} max error {np.max(np.abs(err)):.4f}  ATM {err[20]:+.4f}")

fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), dpi=150)
ax = axes[0]
for (name, px), c in zip(models.items(), (RED, ORANGE, GREEN, BLUE), strict=True):
    ax.plot(K, 100 * (px - exact), "-", color=c, lw=1.6, label=name)
ax.axhline(0.0, color=INK, lw=0.9, alpha=0.6)
ax.set_xlabel("strike")
ax.set_ylabel("call price minus exact (cents)")
ax.set_title("3y European call, 2.00 paid at 1y and 2y", loc="left", fontsize=10)
ax.set_ylim(-42, 32)
ax.legend(frameon=False, fontsize=8, loc="lower center", ncol=2)

for (symbol, rows), c in zip(results.items(), (BLUE, ORANGE), strict=False):
    days = np.array([row["days"] for row in rows])
    axes[1].errorbar(
        days,
        [1e4 * row["borrow"] for row in rows],
        yerr=[1e4 * row["sd_borrow"] for row in rows],
        fmt="o",
        ms=4,
        color=c,
        capsize=2,
        lw=1,
        label=symbol,
    )
    with_div = [row for row in rows if "scale" in row]
    axes[2].errorbar(
        [row["days"] for row in with_div],
        [row["scale"] for row in with_div],
        yerr=[row["sd_scale"] for row in with_div],
        fmt="o",
        ms=4,
        color=c,
        capsize=2,
        lw=1,
        label=f"{symbol} (last paid {paid_last[symbol]:.2f})",
    )
axes[1].axhline(0.0, color=INK, lw=0.9, alpha=0.6)
axes[1].set_ylim(-300, 500)
axes[1].set_xlabel("days to expiry")
axes[1].set_ylabel("implied borrow (bp a year)")
axes[1].set_title("borrow that makes call and put vols agree", loc="left", fontsize=10)
axes[1].legend(frameon=False, fontsize=8)
axes[2].axhline(1.0, color=INK, lw=0.9, alpha=0.6)
axes[2].set_ylim(0.0, 2.0)
axes[2].set_xlabel("days to expiry")
axes[2].set_ylabel("implied dividends / projected")
axes[2].set_title("scale on every dividend before expiry, zero borrow", loc="left", fontsize=10)
axes[2].legend(frameon=False, fontsize=8)
for ax in axes:
    ax.grid(True, color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
stamp = fetch_cboe(SYMBOLS[0]).time
fig.suptitle(
    f"discrete dividends: model error, and implied carry from American quotes ({stamp:%Y-%m-%d})",
    x=0.01,
    ha="left",
    fontsize=11,
    color=INK,
)
fig.tight_layout()
fig.savefig(docs / "dividends.png")
print("wrote docs/img/dividends.png")
