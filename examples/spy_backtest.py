from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vollab import backtest as bt
from vollab import chains, rates
from vollab.realized import fetch_bars

snaps = [chains.load_snapshot(p) for p in chains.snapshots("SPY")]
quotes = bt.last_per_session(bt.quote_events(snaps, root="SPY"))
bars = fetch_bars("SPY", start="2026-09-01")
start, end = quotes[0].time, quotes[-1].time
closes = [e for e in bt.close_events(bars.date, bars.close) if start < e.time < end]
events = bt.timeline(quotes, closes)
r = float(rates.bill_curve(snaps[0].time.date())(30 / 365))

print(f"{len(quotes)} sessions with quotes, {len(closes)} closes, r = {r:.4f}")
print("entries:", " ".join(str(bt.session_day(e.time)) for e in quotes[:-1]))


def vols(entry, opened):
    m = bt.Market(entry, r)
    implied = np.mean([m.vol(f.key, f.mid) for f in opened])
    first = np.datetime64(bt.session_day(entry.time))
    last = min(opened[0].key[0].astype("datetime64[D]"), np.datetime64(bt.session_day(end)))
    px = bars.close[(bars.date >= first) & (bars.date <= last)]
    if last > bars.date[-1]:
        px = np.r_[px, quotes[-1].spot]
    return implied, np.sqrt(252 * np.mean(np.diff(np.log(px)) ** 2))


strategies = {
    "straddle 7d": bt.straddle(7),
    "straddle 30d": bt.straddle(30),
    "strangle 25d 30d": bt.strangle(30),
    "put 25d 30d": bt.put(30),
}
cols = ("gamma", "theta", "vega", "residual", "financing", "cost")


def trade(entry, pick, **kw):
    tail = [e for e in events if e.time >= entry.time]
    return bt.run(tail, bt.once(entry.time, pick), r=r, stock_cost=0.5e-4, **kw)


def report(name, pick, **kw):
    print(f"\n{name}  (per contract set, dollars; gain/S in bp)")
    print(
        "entry       expiry      K           iv    rv   prem  total  "
        + "  ".join(f"{c:>8}" for c in cols)
    )
    rows = []
    for entry in quotes[:-1]:
        res = trade(entry, pick, **kw)
        a = res.attribution()
        opened = [f for f in res.fills if f.time == entry.time]
        prem = -sum(f.qty * f.px for f in opened) * bt.MULT
        strikes = "/".join(f"{f.key[2]:g}" for f in opened)
        expiry = str(opened[0].key[0].astype("datetime64[D]"))
        a["residual"] += a.pop("delta")
        implied, realized = vols(entry, opened)
        print(
            f"{bt.session_day(entry.time)}  {expiry}  {strikes:<10} {implied:5.3f} {realized:5.3f}"
            f" {prem:5.0f} {res.total:6.0f}  " + "  ".join(f"{a[c]:8.0f}" for c in cols)
        )
        rows.append((res.total, prem, entry.spot, a, implied, realized))
    total = np.array([x[0] for x in rows])
    bp = 1e4 * total / (bt.MULT * np.array([x[2] for x in rows]))
    print(
        f"mean {total.mean():.0f}, median {np.median(total):.0f}, "
        f"wins {(total > 0).sum()}/{len(total)}, mean gain/S {bp.mean():.1f} bp, "
        f"sum {total.sum():.0f} on premium {sum(x[1] for x in rows):.0f}"
    )
    return rows


results = {name: report(name, pick) for name, pick in strategies.items()}
report("straddle 30d unhedged", bt.straddle(30), hedge=False)
report("straddle 30d at mid", bt.straddle(30), fill=0.0)

print("\nrolling books: sell one contract set every session, one netted hedge")
books = {}
for name in ("straddle 7d", "straddle 30d"):
    res = bt.run(events, bt.every(strategies[name]), r=r, stock_cost=0.5e-4)
    a = res.attribution()
    books[name] = res
    print(
        f"{name:<14} total {res.total:8.0f}  "
        + "  ".join(f"{k} {v:7.0f}" for k, v in a.items())
        + f"  min equity {res.equity.min():8.0f}"
    )

BLUE, ORANGE, PURPLE, GRID, INK = "#2a78d6", "#eb6834", "#7d5ba6", "#e3e2de", "#52514e"
docs = Path(__file__).resolve().parent.parent / "docs" / "img"
when = np.array([e.time for e in events]).astype("datetime64[m]").astype("O")
spot = np.array([e.spot for e in events])
entries = [w for w, e in zip(when, events, strict=True) if e.chain is not None][:-1]

fig, axes = plt.subplots(
    3, 1, figsize=(8.5, 8), dpi=150, sharex=True, gridspec_kw={"height_ratios": [1, 1.4, 1.4]}
)
axes[0].plot(when, spot, color=INK, lw=1.4)
axes[0].plot(
    entries,
    [spot[list(when).index(w)] for w in entries],
    "o",
    color=BLUE,
    ms=5,
    label="entry (quoted session)",
)
axes[0].set_ylabel("SPY")
axes[0].legend(loc="lower left", frameon=False, fontsize=8)
for ax, name in zip(axes[1:], books, strict=True):
    res = books[name]
    c = {k: np.cumsum(v) / 1e3 for k, v in res.pnl.items()}
    other = c["delta"] + c["vega"] + c["residual"] + c["financing"] + c["cost"]
    ax.plot(when, c["gamma"], color=ORANGE, lw=1.4, label="gamma")
    ax.plot(when, c["theta"], color=BLUE, lw=1.4, label="theta")
    ax.plot(when, other, color=PURPLE, lw=1.4, label="vega, costs, rest")
    ax.plot(when, res.equity / 1e3, color=INK, lw=2.2, label="total")
    ax.axhline(0.0, color=INK, lw=0.6)
    ax.set_ylabel("cumulative P&L, $k")
    ax.set_title(
        f"short ATM {name.split()[1]} straddle, one per session, hedged daily",
        loc="left",
        fontsize=10,
    )
    ax.legend(loc="lower left", frameon=False, fontsize=8, ncol=4)
for ax in axes:
    ax.grid(True, color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
fig.autofmt_xdate()
fig.tight_layout()
fig.savefig(docs / "spy_backtest.png")
