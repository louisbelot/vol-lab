import time
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullLocator

from vollab import heston_mc as hm
from vollab.heston import Heston

docs = Path(__file__).resolve().parent.parent / "docs" / "img"
INK, GRID = "#52514e", "#e3e2de"
PATHWISE, LR = "#eb6834", "#2f9e6e"
F, T, STEPS = 100.0, 1.0, 64
K = np.array([80.0, 100.0, 120.0])
NAMES = ("F", "v0", "kappa", "xi", "rho", "theta")
ROWS = ("kappa", "xi", "theta")
h = Heston(v0=0.04, kappa=1.5, theta=0.04, xi=0.9, rho=-0.7)


def cos_grad(m, e=1e-5):
    out = [(m.price(F + e, K, T) - m.price(F - e, K, T)) / (2 * e)]
    for name in NAMES[1:]:
        x = getattr(m, name)
        up, dn = replace(m, **{name: x + e}), replace(m, **{name: x - e})
        out.append((up.price(F, K, T) - dn.price(F, K, T)) / (2 * e))
    return np.array(out).T


def cos_diag(m, name, e=1e-3):
    x = getattr(m, name)
    i = NAMES.index(name)
    up, dn = cos_grad(replace(m, **{name: x + e})), cos_grad(replace(m, **{name: x - e}))
    return (up[1, i] - dn[1, i]) / (2 * e)


def diag(m, name, n, method, steps=STEPS):
    r = hm.greeks(m, F, K, T, steps, n, method, mixed=True, second=name, seed=1)
    i = NAMES.index(name)
    return r.hess[1, i], r.hess_se[1, i], r.grad[1, i], r.grad_se[1, i]


def cell(x, se):
    return f"{x:10.2f} ({se:.2f})" if abs(x) < 1e5 else f"{x:10.3g} ({se:.2g})"


n = 400_000
print(f"ATM diagonal Hessian entries, {STEPS} QE steps, {n:,} paths")
print(f"{'xi':>4} {'entry':>12} {'COS':>9}  {'pathwise + kink':>21}  {'likelihood ratio':>21}")
for xi in (0.3, 0.5, 0.9):
    m = replace(h, xi=xi)
    for name in ROWS:
        ref = cos_diag(m, name)
        pw, lr = diag(m, name, n, "preacc"), diag(m, name, n, "lr")
        label = f"d2P/d{name}^2"
        print(f"{xi:4.1f} {label:>12} {ref:9.2f}  {cell(*pw[:2])}  {cell(*lr[:2])}")

m = replace(h, xi=0.5)
t0 = time.perf_counter()
diag(m, "xi", 200_000, "preacc")
t1 = time.perf_counter()
diag(m, "xi", 200_000, "lr")
t2 = time.perf_counter()
print(f"\nwall time at 200,000 paths: preaccumulated row {t1 - t0:.2f} s, lr row {t2 - t1:.2f} s")

print("\nlikelihood ratio standard errors against the step count, xi = 0.9, 200,000 paths")
print(f"{'steps':>5}  " + "  ".join(f"{'d/d' + r:>10} {'d2/d' + r + '2':>12}" for r in ROWS))
m = replace(h, xi=0.9)
for steps in (16, 32, 64, 128, 256):
    cols = [diag(m, name, 200_000, "lr", steps) for name in ROWS]
    print(f"{steps:5d}  " + "  ".join(f"{c[3]:10.4f} {c[1]:12.3f}" for c in cols))

xis = np.array([0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 0.8, 0.9, 1.0])
n = 200_000
se = {(name, method): [] for name in ROWS for method in ("preacc", "lr")}
for xi in xis:
    m = replace(h, xi=xi)
    for name in ROWS:
        for method in ("preacc", "lr"):
            se[name, method].append(diag(m, name, n, method)[1])
print("\nATM standard errors at 200,000 paths, pathwise + kink / likelihood ratio")
print(f"{'xi':>5}  " + "  ".join(f"{r:>21}" for r in ROWS))
for i, xi in enumerate(xis):
    print(
        f"{xi:5.2f}  "
        + "  ".join(f"{se[r, 'preacc'][i]:10.3g} {se[r, 'lr'][i]:10.3g}" for r in ROWS)
    )

fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9), dpi=150)
half = np.sqrt(4 * h.kappa * h.theta)
for ax, name in zip(axes, ROWS, strict=True):
    ax.axvline(half, color=INK, lw=0.9, ls=":")
    ax.plot(xis, se[name, "preacc"], "o-", color=PATHWISE, ms=3.2, lw=1.4, label="pathwise + kink")
    ax.plot(xis, se[name, "lr"], "o-", color=LR, ms=3.2, lw=1.6, label="likelihood ratio")
    ax.set_yscale("log")
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_title(f"d2P/d{name}^2", loc="left", fontsize=10, color=INK)
    ax.set_xlabel("xi")
    ax.grid(True, color=GRID, lw=0.6, which="both")
    ax.tick_params(colors=INK, labelsize=8.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
axes[0].set_ylabel("standard error, ATM, 200,000 paths")
axes[0].legend(frameon=False, fontsize=8.5, loc="upper left")
fig.suptitle(
    "Heston QE, 64 steps, kappa = 1.5, theta = v0 = 0.04: dotted line at xi^2 = 4 kappa theta",
    x=0.01,
    ha="left",
    fontsize=10,
    color=INK,
)
fig.tight_layout()
fig.savefig(docs / "qe_lr.png")
print("wrote docs/img/qe_lr.png")
