import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vollab import asian, barrier, core

BLUE, ORANGE, GREY, GRID, INK = "#2a78d6", "#eb6834", "#8a8984", "#e3e2de", "#52514e"
docs = Path(__file__).resolve().parent.parent / "docs" / "img"
backend = "cpp" if core.available() else "numpy"

kw = dict(S=100.0, K=100.0, H=95.0, T=0.5, r=0.05, sigma=0.3, q=0.02, kind="call")
bar = "down-out"
cont = barrier.price(**kw, barrier=bar)
mons = [4, 8, 16, 32, 64, 128, 252, 504]
exact = [barrier.pde(**kw, barrier=bar, n_mon=m, nx=2000, nt=8 * m).price for m in mons]
shift = [barrier.discrete(**kw, barrier=bar, n_mon=m) for m in mons]
print(f"down-and-out call, S = K = 100, H = 95, T = 0.5, sigma = 0.3: continuous {cont:.4f}")
print(f"{'dates':>6} {'PDE':>8} {'BGK':>8} {'BGK err':>9} {'cont err':>9}")
for m, e, s in zip(mons, exact, shift, strict=True):
    print(f"{m:>6} {e:8.4f} {s:8.4f} {s - e:9.4f} {cont - e:9.4f}")

steps = [2, 4, 8, 16, 32, 64, 128, 256]
n_paths = 400_000
grid_err, grid_se, bridge_err, bridge_se = [], [], [], []
for n in steps:
    for bridge, err, se in ((False, grid_err, grid_se), (True, bridge_err, bridge_se)):
        res = barrier.mc(
            **kw,
            barrier=bar,
            n_steps=n,
            n_paths=n_paths,
            bridge=bridge,
            control=True,
            seed=n,
            backend=backend,
        )
        err.append(res.price - cont)
        se.append(res.stderr)
print(f"\nMonte Carlo minus the continuous price, {n_paths:,} paths, vanilla control")
print(f"{'steps':>6} {'grid':>16} {'bridge':>16}")
for n, ge, gs, be, bs_ in zip(steps, grid_err, grid_se, bridge_err, bridge_se, strict=True):
    print(f"{n:>6} {ge:9.4f} ({gs:.4f}) {be:9.4f} ({bs_:.4f})")

linetsky = [
    (2.0, 2.0, 1.0, 0.02, 0.10, 0.0559860415),
    (2.0, 2.0, 1.0, 0.18, 0.30, 0.2183875466),
    (2.0, 2.0, 2.0, 0.0125, 0.25, 0.1722687410),
    (1.9, 2.0, 1.0, 0.05, 0.50, 0.1931737903),
    (2.0, 2.0, 1.0, 0.05, 0.50, 0.2464156905),
    (2.1, 2.0, 1.0, 0.05, 0.50, 0.3062203648),
    (2.0, 2.0, 2.0, 0.05, 0.50, 0.3500952190),
]
print("\ncontinuous arithmetic Asian calls against Linetsky (2004)")
print(
    f"{'S':>4} {'r':>6} {'sigma':>5} {'T':>3} {'Linetsky':>12} {'Vecer err':>10} {'ms':>5}"
    f" {'lognormal err':>13}"
)
for S, K, T, r, sigma, ref in linetsky:
    t0 = time.perf_counter()
    v = asian.vecer(S, K, T, r, sigma, nz=1600, nt=800).price
    ms = 1e3 * (time.perf_counter() - t0)
    ln = asian.lognormal(S, K, T, r, sigma)
    print(
        f"{S:4.1f} {r:6.4f} {sigma:5.2f} {T:3.0f} {ref:12.10f} {v - ref:10.1e} {ms:5.0f}"
        f" {ln - ref:13.6f}"
    )

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
ax = axes[0]
ax.axhline(cont, color=GREY, lw=1.0, ls="--", label=f"continuous, {cont:.3f}")
ax.plot(mons, exact, "o-", color=BLUE, lw=1.5, ms=4, label="discrete, PDE")
ax.plot(mons, shift, "D", color=ORANGE, ms=4, mfc="none", label="BGK shifted barrier")
ax.set_xscale("log", base=2)
ax.set_xticks(mons, [str(m) for m in mons])
ax.set_xlabel("monitoring dates")
ax.set_ylabel("price")
ax.set_title("down-and-out call by monitoring frequency", loc="left", fontsize=10)
ax.legend(frameon=False, loc="upper right")

ax = axes[1]
for err, se, color, marker, label in (
    (grid_err, grid_se, GREY, "s", "check the grid only"),
    (bridge_err, bridge_se, BLUE, "o", "Brownian bridge crossing"),
):
    e, s = np.array(err), 2 * np.array(se)
    ax.fill_between(steps, e - s, e + s, color=color, alpha=0.15, lw=0)
    ax.plot(steps, e, marker=marker, color=color, lw=1.5, ms=4, label=label)
ax.axhline(0.0, color=INK, lw=0.8)
ax.set_xscale("log", base=2)
ax.set_xticks(steps, [str(n) for n in steps])
ax.set_xlabel("time steps")
ax.set_ylabel("Monte Carlo minus continuous price")
ax.set_title("pricing the continuous barrier by simulation", loc="left", fontsize=10)
ax.legend(frameon=False, loc="upper right")
for ax in axes:
    ax.grid(True, color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
fig.suptitle(
    "S = K = 100, H = 95, T = 0.5, sigma = 0.3, r = 5%, q = 2%; shaded band is 2 standard errors",
    x=0.01,
    ha="left",
    fontsize=11,
    color=INK,
)
fig.tight_layout()
fig.savefig(docs / "barrier.png")
print("wrote docs/img/barrier.png")
