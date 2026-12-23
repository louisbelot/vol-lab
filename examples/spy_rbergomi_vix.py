import json
import time
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vollab import backtest, chains, joint, rates, surface, svi, vix, vixopt
from vollab import rbcurve as rc
from vollab import rbergomi as rb
from vollab import vixmodel as vm

ORANGE, BLUE, BAND, GRID, INK = "#eb6834", "#2a78d6", "#d9d8d3", "#e3e2de", "#52514e"
docs = Path(__file__).resolve().parent.parent / "docs" / "img"
DELTA = (0.05, 0.95)
BAND_VIX = (0.8, 2.5)
MC = dict(n_steps=128, n_paths=40_000, seed=0)


def quoted(s):
    return np.sum(np.isfinite(svi.smile_weights(s)) & np.isfinite(s.w))


def expiries(chain):
    curve = rates.bill_curve(chain.time.date(), max_age=np.inf)
    smiles = sorted(surface.surface(chain, rate=curve, american=True), key=lambda s: s.T)
    smiles = [s for s in smiles if 2 / 365 < s.T < 1.0 and quoted(s) >= 8]
    picked = []
    for d in (7, 14, 21, 30, 45, 60, 90):
        i = min(range(len(smiles)), key=lambda i: abs(smiles[i].T * 365 - d))
        if i not in picked:
            picked.append(i)
    return [smiles[i] for i in picked]


_, vix_path = chains.close_pairs("_SPX", "_VIX")[0]
close = chains.last_trade(vix_path)
snaps = [chains.load_snapshot(p) for p in chains.snapshots("SPY")]
e = next(
    e
    for e in backtest.last_per_session(backtest.quote_events(snaps, root="SPY"))
    if backtest.session_day(e.time) == close.date()
)
short = expiries(e.chain)
horizon = short[-1].T
fut = []
for d, F in vixopt.settlements(close.date()).items():
    T = (datetime(d.year, d.month, d.day, 14, 30) - e.time) / timedelta(days=365)
    if 0.0 < T and T + vm.WINDOW <= horizon:
        fut.append((T, F / 100))
curve = rates.bill_curve(close.date(), max_age=np.inf)
vxo = vix.strips(json.loads(vix_path.read_text()))
vixs = []
for x in sorted((x for x in vxo if x.root == "VIX"), key=lambda x: x.settle):
    s = vixopt.smile(vxo[x], x, close, float(curve(x.minutes(close) / vix.MINUTES_PER_YEAR)))
    if s.T + vm.WINDOW <= horizon:
        vixs.append(s)
print(
    f"SPY {close.date()}: {len(short)} expiries to {horizon * 365:.0f} days, {len(fut)} VX futures,"
    f" VIX options {', '.join(f'{s.T * 365:.0f}' for s in vixs)} days"
)


def score(m):
    smile = []
    for i, (K, T, iv, sc) in enumerate(rb.quotes(short, DELTA)):
        kw = dict(MC, n_paths=200_000, seed=100 + i)
        v = rb.smile(m, K, T, estimator="mixed", antithetic=True, backend="cpp", **kw).iv
        smile.append(100 * np.sqrt(np.sum((sc * (np.nan_to_num(v) - iv)) ** 2)))
    miss = [100 * (vm.rough_future(m, T, n_qmc=2**15).price - F) for T, F in fut]
    law = [vm.law(m, s.T, n_qmc=2**15) for s in vixs]
    smiles = [
        w.smile(s.K[joint.vix_band(s, BAND_VIX)] / 100, s.T) for w, s in zip(law, vixs, strict=True)
    ]
    err = [
        joint.rmse(v, s.mid[joint.vix_band(s, BAND_VIX)]) for v, s in zip(smiles, vixs, strict=True)
    ]
    return np.mean(smile), np.array(miss), np.array(err), law, smiles


fits = {}
for name, used, w in (("smiles + VX", (), 1.0), ("smiles + VX + VIX options", tuple(vixs), 1.0)):
    t0 = time.perf_counter()
    f = rc.calibrate([rc.Session(short, tuple(fut), vix=used)], vix_weight=w, band=BAND_VIX, **MC)
    m = f.model(0)
    fits[name] = (m, *score(m))
    spy, miss, err = fits[name][1:4]
    print(
        f"  {name:<26} H {m.H:.3f} eta {m.eta:.2f} rho {m.rho:+.3f}  SPY RMSE {spy:.3f}"
        f"  VX miss {' '.join(f'{x:+.2f}' for x in miss)}"
        f"  VIX RMSE {' '.join(f'{x:.1f}' for x in err)}  ({time.perf_counter() - t0:.0f}s,"
        f" {f.njev} Jacobians)"
    )

colors = dict(zip(fits, (ORANGE, BLUE), strict=True))
fig, axes = plt.subplots(1, len(vixs) + 1, figsize=(4.3 * (len(vixs) + 1), 4.0), dpi=150)
for ax, s, i in zip(axes, vixs, range(len(vixs)), strict=False):
    ok = joint.vix_band(s, BAND_VIX)
    K = s.K[ok]
    ax.fill_between(K, 100 * s.bid[ok], 100 * s.ask[ok], color=BAND, lw=0, label="bid-ask")
    ax.plot(K, 100 * s.mid[ok], ".", color=INK, ms=3, label="market mid")
    for n, c in colors.items():
        ax.plot(K, 100 * fits[n][5][i], color=c, lw=1.4, label=n)
        ax.axvline(100 * fits[n][4][i].future, color=c, lw=0.8, ls=":")
    ax.axvline(s.F, color=INK, lw=1.0, ls="--")
    ax.set_title(f"VIX {s.expiry.day:%d %b}, {s.T * 365:.0f} days", loc="left", fontsize=10)
    ax.set_xlabel("VIX strike (futures dotted, market dashed)")
axes[0].set_ylabel("Black implied vol of VIX (%)")
axes[0].legend(frameon=False, fontsize=7.5, loc="upper left")
ax = axes[-1]
edges = np.r_[0.0, [s.T * 365 for s in short]]
for n, c in colors.items():
    ax.stairs(100 * np.sqrt(fits[n][0].xi.xi), edges, baseline=None, color=c, lw=1.5, label=n)
ax.set_xlabel("days")
ax.set_ylabel("forward vol sqrt(xi) (%)")
ax.set_title("fitted forward variance curve", loc="left", fontsize=10)
for ax in axes:
    ax.grid(color=GRID, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle(
    f"rough Bergomi on SPY, {close.day} {close:%B %Y}: VIX options added to the curve fit",
    x=0.01,
    ha="left",
    fontsize=11,
)
fig.tight_layout()
fig.savefig(docs / "spy_rbergomi_vix.png")
