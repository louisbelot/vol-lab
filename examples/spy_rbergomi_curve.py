import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vollab import backtest, chains, essvi, rates, surface, svi, varswap
from vollab import rbergomi as rb

BLUE, ORANGE, GRID, INK = "#2a78d6", "#eb6834", "#e3e2de", "#52514e"
docs = Path(__file__).resolve().parent.parent / "docs" / "img"
DELTA = (0.05, 0.95)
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
    return smiles, [smiles[i] for i in picked]


def rmse(m, short):
    out = []
    for i, (K, T, iv, sc) in enumerate(rb.quotes(short, DELTA)):
        kw = dict(MC, n_paths=200_000, seed=100 + i)
        v = rb.smile(m, K, T, estimator="mixed", antithetic=True, backend="cpp", **kw).iv
        out.append(100 * np.sqrt(np.sum((sc * (np.nan_to_num(v) - iv)) ** 2)))
    return np.array(out)


snaps = [chains.load_snapshot(p) for p in chains.snapshots("SPY")]
sessions = backtest.last_per_session(backtest.quote_events(snaps, root="SPY"))
rows = []
for e in sessions:
    smiles, short = expiries(e.chain)
    ext = essvi.fit(smiles, [svi.fit_smile(s, no_butterfly=True) for s in smiles])
    strip = varswap.from_surface(ext.w, [s.T for s in short])
    t0 = time.perf_counter()
    fixed = rb.calibrate(short, strip, backend="cpp", **MC)
    t_fixed = time.perf_counter() - t0
    t0 = time.perf_counter()
    free = rb.calibrate_curve(short, **MC)
    t_free = time.perf_counter() - t0
    rows.append((e, short, strip, fixed, free, rmse(fixed, short), rmse(free.model, short)))
    r = rows[-1]
    print(
        f"{backtest.session_day(e.time)}  strip H {fixed.H:.3f} eta {fixed.eta:.2f}"
        f" rho {fixed.rho:+.3f} rmse {r[5].mean():.3f} ({t_fixed:4.1f}s)  free H {free.model.H:.3f}"
        f" eta {free.model.eta:.2f} rho {free.model.rho:+.3f} rmse {r[6].mean():.3f}"
        f" ({t_free:4.1f}s, {free.nfev} evals)"
    )

e, short, strip, fixed, free, err_fixed, err_free = rows[-1]
day = backtest.session_day(e.time)
t0 = time.perf_counter()
fd = rb.calibrate_curve(short, jac="fd", **MC)
t_fd = time.perf_counter() - t0
t0 = time.perf_counter()
rb.calibrate_curve(short, **MC)
t_pw = time.perf_counter() - t0
gap = np.max(
    np.abs(
        np.r_[fd.model.H, fd.model.eta, fd.model.rho, fd.model.xi.xi]
        - np.r_[free.model.H, free.model.eta, free.model.rho, free.model.xi.xi]
    )
)
print(
    f"\n{day}, {3 + len(short)} parameters: pathwise Jacobian {t_pw:.1f}s, "
    f"finite differences {t_fd:.1f}s, largest parameter gap {gap:.1e}"
)
print("days      " + " ".join(f"{s.T * 365:6.1f}" for s in short))
print("strip vol " + " ".join(f"{100 * np.sqrt(x):6.2f}" for x in strip.xi))
print("fit vol   " + " ".join(f"{100 * np.sqrt(x):6.2f}" for x in free.model.xi.xi))
print("rmse strip" + " ".join(f"{x:6.3f}" for x in err_fixed))
print("rmse free " + " ".join(f"{x:6.3f}" for x in err_free))

fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), dpi=150)
ax = axes[0]
edges = np.r_[0.0, [s.T * 365 for s in short]]
for xi, color, name in (
    (strip.xi, ORANGE, "variance swap strip"),
    (free.model.xi.xi, BLUE, "fitted"),
):
    ax.stairs(100 * np.sqrt(xi), edges, baseline=None, color=color, lw=1.6, label=name)
ax.set_xlabel("days")
ax.set_ylabel("forward vol sqrt(xi) (%)")
ax.set_title(f"forward variance curve, {day}", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8)

ax = axes[1]
x = np.arange(len(short))
ax.bar(x - 0.2, err_fixed, 0.4, color=ORANGE, label="xi from the strip")
ax.bar(x + 0.2, err_free, 0.4, color=BLUE, label="xi fitted")
ax.set_xticks(x, [f"{round(s.T * 365)}d" for s in short])
ax.set_ylabel("weighted RMSE, 5 to 95 delta (vol pts)")
ax.set_title(f"fit by expiry, {day}", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8)

ax = axes[2]
days = [f"{backtest.session_day(r[0].time):%m-%d}" for r in rows]
ax.plot(days, [r[5].mean() for r in rows], "o-", color=ORANGE, ms=4, label="xi from the strip")
ax.plot(days, [r[6].mean() for r in rows], "o-", color=BLUE, ms=4, label="xi fitted")
ax.set_ylim(0, None)
ax.set_ylabel("mean RMSE over expiries (vol pts)")
ax.set_title("eight SPY sessions", loc="left", fontsize=10)
ax.tick_params(axis="x", labelsize=8)
ax.legend(frameon=False, fontsize=8)

for ax in axes:
    ax.grid(True, color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
fig.suptitle(
    "rough Bergomi on SPY, one week to three months: forward variance from the strip or fitted",
    x=0.01,
    ha="left",
    fontsize=11,
    color=INK,
)
fig.tight_layout()
fig.savefig(docs / "spy_rbergomi_curve.png")
print("wrote docs/img/spy_rbergomi_curve.png")
