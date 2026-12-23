import time
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vollab import backtest, chains, rates, surface, svi, vixopt
from vollab import rbcurve as rc
from vollab import rbergomi as rb
from vollab import vixmodel as vm

BLUE, ORANGE, GREEN, PURPLE, GRID, INK = (
    "#2a78d6",
    "#eb6834",
    "#2f9e6a",
    "#8a5cc2",
    "#e3e2de",
    "#52514e",
)
docs = Path(__file__).resolve().parent.parent / "docs" / "img"
DELTA = (0.05, 0.95)
MC = dict(n_steps=128, n_paths=40_000, seed=0)
SMOOTH = 0.25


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


def futures(e, short):
    out = []
    for d, F in vixopt.settlements(backtest.session_day(e.time)).items():
        T = (datetime(d.year, d.month, d.day, 14, 30) - e.time) / timedelta(days=365)
        if 0.0 < T and T + vm.WINDOW <= short[-1].T:
            out.append((T, F / 100))
    return tuple(out)


def rmse(m, short):
    out = []
    for i, (K, T, iv, sc) in enumerate(rb.quotes(short, DELTA)):
        kw = dict(MC, n_paths=200_000, seed=100 + i)
        v = rb.smile(m, K, T, estimator="mixed", antithetic=True, backend="cpp", **kw).iv
        out.append(100 * np.sqrt(np.sum((sc * (np.nan_to_num(v) - iv)) ** 2)))
    return np.array(out)


def miss(m, fut):
    return np.array([100 * (vm.rough_future(m, T).price - F) for T, F in fut])


def line(name, m, err, ferr, secs):
    return (
        f"  {name:<22} H {m.H:.3f} eta {m.eta:.2f} rho {m.rho:+.3f}  smile {err.mean():.3f}"
        f"  futures {' '.join(f'{x:+5.2f}' for x in ferr)}  ({secs:4.1f}s)"
    )


snaps = [chains.load_snapshot(p) for p in chains.snapshots("SPY")]
sessions = backtest.last_per_session(backtest.quote_events(snaps, root="SPY"))
rows = []
for e in sessions:
    short = expiries(e.chain)
    fut = futures(e, short)
    print(f"{backtest.session_day(e.time)}  {len(fut)} VX futures, smile vs futures in VIX points")
    fits = {}
    for name, used, smooth in (
        ("smiles", (), 0.0),
        ("smiles + VX", fut, 0.0),
        ("smiles + VX, smooth", fut, SMOOTH),
    ):
        t0 = time.perf_counter()
        f = rc.calibrate([rc.Session(short, used)], smooth=smooth, **MC)
        m = f.model(0)
        fits[name] = (m, rmse(m, short), miss(m, fut))
        print(line(name, m, *fits[name][1:], time.perf_counter() - t0))
    rows.append((e, short, fut, fits))

t0 = time.perf_counter()
joint = rc.calibrate([rc.Session(short, fut) for _, short, fut, _ in rows], smooth=SMOOTH, **MC)
t_joint = time.perf_counter() - t0
print(
    f"\njoint over {len(rows)} sessions, {3 + sum(len(c.T) for c in joint.curves)} parameters:"
    f" H {joint.H:.3f} eta {joint.eta:.2f} rho {joint.rho:+.3f}"
    f" ({t_joint:.0f}s, {joint.nfev} evals, {joint.njev} Jacobians)"
)
for i, (e, short, fut, fits) in enumerate(rows):
    m = joint.model(i)
    fits["joint"] = (m, rmse(m, short), miss(m, fut))
    print(
        f"  {backtest.session_day(e.time)}  smile {fits['joint'][1].mean():.3f}"
        f"  futures {' '.join(f'{x:+5.2f}' for x in fits['joint'][2])}"
    )

names = ("smiles", "smiles + VX", "smiles + VX, smooth", "joint")
print("\nmean over sessions   smile RMSE   mean |futures miss|")
for n in names:
    s = np.mean([r[3][n][1].mean() for r in rows])
    f = np.mean([np.abs(r[3][n][2]).mean() for r in rows])
    print(f"  {n:<20} {s:8.3f}   {f:8.2f}")

colors = dict(zip(names, (ORANGE, BLUE, GREEN, PURPLE), strict=True))
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), dpi=150)
e, short, fut, fits = rows[-1]
day = backtest.session_day(e.time)
ax = axes[0]
edges = np.r_[0.0, [s.T * 365 for s in short]]
for n in names:
    xi = fits[n][0].xi.xi
    ax.stairs(100 * np.sqrt(xi), edges, baseline=None, color=colors[n], lw=1.5, label=n)
for T, _ in fut:
    ax.axvspan(T * 365, (T + vm.WINDOW) * 365, color=GRID, alpha=0.35, lw=0, zorder=0)
ax.set_xlabel("days (shaded: VX futures windows)")
ax.set_ylabel("forward vol sqrt(xi) (%)")
ax.set_title(f"forward variance curve, {day}", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=7.5)

days = [f"{backtest.session_day(r[0].time):%m-%d}" for r in rows]
x = np.arange(len(rows))
for ax, k, label, title in (
    (axes[1], 2, "mean futures miss, model - settle (VIX pts)", "VX futures"),
    (axes[2], 1, "mean RMSE, 5 to 95 delta (vol pts)", "SPY smiles, fresh paths"),
):
    for j, n in enumerate(names):
        y = [r[3][n][k].mean() for r in rows]
        ax.bar(x + (j - 1.5) * 0.2, y, 0.2, color=colors[n], label=n)
    ax.set_xticks(x, days, fontsize=8)
    ax.set_ylabel(label)
    ax.set_title(f"{title}, eight sessions", loc="left", fontsize=10)
axes[1].axhline(0.0, color=INK, lw=0.8)
axes[2].legend(frameon=False, fontsize=7.5)

for ax in axes:
    ax.grid(True, color=GRID, lw=0.6, axis="y")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
fig.suptitle(
    "rough Bergomi on SPY with VX futures in the fit: per session, smoothed, "
    "and H, eta, rho shared across sessions",
    x=0.01,
    ha="left",
    fontsize=11,
    color=INK,
)
fig.tight_layout()
fig.savefig(docs / "spy_rbergomi_joint.png")
print("wrote docs/img/spy_rbergomi_joint.png")
