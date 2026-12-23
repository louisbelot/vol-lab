import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vollab import heston_mc
from vollab.heston import Heston
from vollab.mc import estimate

BLUE, ORANGE, GREY, GRID, INK = "#2a78d6", "#eb6834", "#8a8984", "#e3e2de", "#52514e"
docs = Path(__file__).resolve().parent.parent / "docs" / "img"

h, T, K = Heston(v0=0.04, kappa=0.5, theta=0.04, xi=1.0, rho=-0.9), 10.0, 100.0
exact = h.price(100.0, K, T, N=4096)[0]
steps = [1, 2, 4, 8, 16, 32]
schemes = {"Euler": ("euler", False), "QE": ("qe", False), "QE-M": ("qe", True)}
n_paths = 1_000_000
print(f"Andersen case I, K = {K:.0f}, exact {exact:.4f}, {n_paths} paths")
print("1/dt  " + "".join(f"{s:>22}" for s in schemes) + "   (bias e = exact - MC, stderr)")

bias = {s: [] for s in schemes}
se = {s: [] for s in schemes}
secs = {s: 0.0 for s in schemes}
for n in steps:
    row = f"{n:>4}  "
    for name, (scheme, mart) in schemes.items():
        t0 = time.perf_counter()
        ST, _ = heston_mc.terminal(h, 100.0, T, round(n * T), n_paths, scheme, mart, seed=n)
        secs[name] += time.perf_counter() - t0
        r = estimate(np.maximum(ST - K, 0.0))
        bias[name].append(exact - r.price)
        se[name].append(r.stderr)
        row += f"{exact - r.price:>14.3f} ({r.stderr:.3f})"
    print(row)
print("time   " + "".join(f"{secs[s]:>21.1f}s" for s in schemes))

dt = 1.0 / np.array(steps)
style = {"Euler": (GREY, "s"), "QE": (BLUE, "o"), "QE-M": (ORANGE, "D")}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
for ax, names in zip(axes, (list(schemes), ["QE", "QE-M"]), strict=True):
    for name in names:
        color, marker = style[name]
        b, s = np.array(bias[name]), 2 * np.array(se[name])
        ax.fill_between(dt, b - s, b + s, color=color, alpha=0.15, lw=0)
        ax.plot(dt, b, marker=marker, color=color, lw=1.5, ms=4, label=name)
    ax.axhline(0.0, color=INK, lw=0.8)
    ax.set_xscale("log", base=2)
    ax.set_xticks(dt, [f"1/{n}" if n > 1 else "1" for n in steps])
    ax.set_xlabel("time step (years)")
    ax.grid(True, color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
axes[0].set_ylabel("bias in the call price")
axes[0].set_title("all three schemes", loc="left", fontsize=10)
axes[1].set_title("QE and QE-M, shaded band is 2 standard errors", loc="left", fontsize=10)
axes[0].legend(frameon=False, loc="lower right")
fig.suptitle(
    f"Heston, Andersen's case I (kappa 0.5, xi 1, rho -0.9, T 10), ATM call worth {exact:.3f}: "
    f"exact minus Monte Carlo, {n_paths:,} paths",
    x=0.01,
    ha="left",
    fontsize=11,
    color=INK,
)
fig.tight_layout()
fig.savefig(docs / "heston_qe.png")
print("wrote docs/img/heston_qe.png")
