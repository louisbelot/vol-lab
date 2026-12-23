import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vollab import chains, rates, vix, vixopt
from vollab.chains import NEW_YORK

BLUE, ORANGE, GREEN, GREY = "#2a78d6", "#eb6834", "#2e9e6a", "#8a8984"
BAND, GRID, INK = "#d9d8d3", "#e3e2de", "#52514e"
QUOTE_URL = "https://cdn-api.cboe.com/api/global/delayed_quotes/quotes/_{}.json"
docs = Path(__file__).resolve().parent.parent / "docs" / "img"

published = {n: json.loads(chains.http_get(QUOTE_URL.format(n)))["data"] for n in vix.INDICES}
close = datetime.fromisoformat(published["VIX"]["last_trade_time"]).replace(
    second=0, tzinfo=NEW_YORK
)
spx = vix.strips(json.loads(chains.snapshots("_SPX")[-1].read_text()))
vxo = vix.strips(json.loads(chains.snapshots("_VIX")[-1].read_text()))
curve = rates.bill_curve(close.date(), max_age=np.inf)
vx = vixopt.settlements(close.date())

print(f"Cboe indices at {close:%Y-%m-%d %H:%M} New York, rebuilt from SPX quotes")
print(f"{'index':>6} {'days':>5} {'near':>11} {'next':>11} {'ours':>7} {'Cboe':>7}")
ours = {}
for name, (days, _) in vix.INDICES.items():
    v = vix.vol_index(spx, close, curve, name)
    ours[name] = v.value
    e1, e2 = v.expiries
    print(
        f"{name:>6} {days:5d} {e1.day:%Y-%m-%d} {e2.day:%Y-%m-%d} "
        f"{v.value:7.3f} {published[name]['close']:7.2f}"
    )

minutes, W = vix.total_variance(spx, close, curve, vix.monthly)
rows = []
for e in sorted((e for e in vxo if e.root == "VIX"), key=lambda e: e.settle):
    n = e.minutes(close)
    r = float(curve(n / vix.MINUTES_PER_YEAR))
    t = vix.term(vxo[e], n, r)
    lo, hi = vixopt.second_moment_band(vxo[e], t)
    rows.append(
        (
            e,
            n / 1440,
            vx[e.day],
            t.F,
            np.sqrt(vixopt.second_moment(t)),
            np.sqrt(lo),
            np.sqrt(hi),
            np.sqrt(vixopt.forward_vix2(minutes, W, n)),
            vixopt.vol_of_vol(t),
        )
    )

print()
print("VIX futures and the second moment of VIX at expiry, two ways")
print(
    f"{'expiry':>10} {'days':>5} {'VX':>8} {'parity':>8} | "
    f"{'sqrt E[VIX^2] VIX opts bid / mid / ask':>39} | {'SPX':>6} | {'vol of vol':>10}"
)
for e, d, f, F, m, lo, hi, s, vov in rows:
    print(
        f"{e.day:%Y-%m-%d} {d:5.1f} {f:8.3f} {F:8.3f} | "
        f"{lo:21.2f} / {m:5.2f} / {hi:5.2f} | {s:6.2f} | {vov:10.2f}"
    )

fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), dpi=150)
ax = axes[0]
d = np.array([r[1] for r in rows])
ax.fill_between(d, [r[5] for r in rows], [r[6] for r in rows], color=BAND, alpha=0.7, lw=0)
ax.plot(
    d,
    [r[4] for r in rows],
    "o-",
    color=ORANGE,
    ms=4,
    lw=1.4,
    label="sqrt E[VIX_T^2] from VIX options (bid to ask band)",
)
ax.plot(
    d,
    [r[7] for r in rows],
    "s-",
    color=BLUE,
    ms=4,
    lw=1.4,
    label="sqrt E[VIX_T^2] from the SPX strip",
)
ax.plot(d, [r[2] for r in rows], "D-", color=GREEN, ms=4, lw=1.4, label="VX futures settlement")
ax.plot(d, [r[3] for r in rows], "x", color=INK, ms=6, label="VIX option put-call parity")
idx_days = [days for days, _ in vix.INDICES.values()]
ax.plot(
    idx_days,
    [published[n]["close"] for n in vix.INDICES],
    "o",
    mfc="none",
    mec=GREY,
    ms=9,
    mew=1.4,
    label="Cboe VIX9D to VIX1Y close",
)
ax.plot(idx_days, list(ours.values()), ".", color=INK, ms=5, label="same indices, rebuilt here")
ax.set_xlabel("days")
ax.set_ylabel("vol points")
ax.set_title("VIX term structure on the close", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=7.5, loc="upper left", ncol=2)
ax.set_ylim(20.5, 32.5)

ax = axes[1]
for e, color in zip(
    [rows[0][0], rows[1][0], rows[2][0], rows[4][0]], [ORANGE, BLUE, GREEN, GREY], strict=True
):
    n = e.minutes(close)
    s = vixopt.smile(vxo[e], e, close, float(curve(n / vix.MINUTES_PER_YEAR)))
    x = s.K / s.F
    ax.fill_between(x, s.bid, s.ask, color=color, alpha=0.18, lw=0)
    ax.plot(x, s.mid, color=color, lw=1.5, label=f"{e.day:%d %b %Y}, F = {s.F:.2f}")
ax.set_xlim(0.55, 4.2)
ax.set_xlabel("K / F")
ax.set_ylabel("Black-76 implied vol of VIX")
ax.set_title("VIX smiles, mid with the bid-ask band", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8, loc="upper left")

for ax in axes:
    ax.grid(color=GRID, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(docs / "vix_term.png")
