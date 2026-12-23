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
PATHWISE, KINK, LR = "#eb6834", "#2a78d6", "#2f9e6e"
F, T, STEPS = 100.0, 1.0, 64
K = np.array([80.0, 100.0, 120.0])
h = Heston(v0=0.04, kappa=1.5, theta=0.04, xi=0.9, rho=-0.7)


def cos_volga(m, e=1e-3):
    up, dn = replace(m, v0=m.v0 + e), replace(m, v0=m.v0 - e)
    return (up.price(F, K, T) - 2 * m.price(F, K, T) + dn.price(F, K, T)) / e**2


def row(m, n, kink):
    r = hm.greeks(m, F, K, T, STEPS, n, "aad", mixed=True, second="v0", seed=1, kink=kink)
    return r.hess[:, 1], r.hess_se[:, 1]


def lr(m, n):
    r = hm.v0_greeks(m, F, K, T, STEPS, n, seed=1)
    return r.dv0dv0, r.dv0dv0_se


def cell(x, se):
    return f"{x:12.2f} ({se:.2f})" if abs(x) < 1e5 else f"{x:12.3g} ({se:.2g})"


n = 800_000
print("d2P/dv0^2 at the money, 64 QE steps, 800,000 paths")
print(f"{'xi':>4}  {'COS':>9}  {'pathwise':>21}  {'pathwise + kink':>21}  {'likelihood ratio':>21}")
for xi in (0.3, 0.5, 0.9):
    m = replace(h, xi=xi)
    ref = cos_volga(m)[1]
    cols = [row(m, n, False), row(m, n, True), lr(m, n)]
    print(f"{xi:4.1f}  {ref:9.2f}  " + "  ".join(cell(x[1], s[1]) for x, s in cols))

m = replace(h, xi=0.5)
t0 = time.perf_counter()
row(m, 200_000, True)
t1 = time.perf_counter()
hm.v0_greeks(m, F, K, T, STEPS, 200_000, seed=1)
t2 = time.perf_counter()
hm.greeks(m, F, K, T, STEPS, 200_000, "aad", mixed=True, seed=1)
t3 = time.perf_counter()
print(
    f"\nwall time at 200,000 paths: tape row {t1 - t0:.2f} s, likelihood ratio {t2 - t1:.2f} s, "
    f"tape gradient {t3 - t2:.2f} s"
)

xis = np.array([0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 0.8, 0.9, 1.0])
n = 200_000
se = {"pathwise": [], "kink": [], "lr": []}
err = {"pathwise": [], "kink": [], "lr": []}
for xi in xis:
    m = replace(h, xi=xi)
    ref = cos_volga(m)[1]
    for key, (x, s) in zip(se, (row(m, n, False), row(m, n, True), lr(m, n)), strict=True):
        se[key].append(s[1])
        err[key].append(abs(x[1] - ref) / s[1])
print("\nATM, 200,000 paths: standard error, and |estimate - COS| in standard errors")
print(f"{'xi':>5}  {'pathwise':>17}  {'pathwise + kink':>17}  {'likelihood ratio':>17}")
for i, xi in enumerate(xis):
    print(f"{xi:5.2f}  " + "  ".join(f"{se[k][i]:9.3g} {err[k][i]:6.1f}" for k in se))

fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
half = np.sqrt(4 * h.kappa * h.theta)
ax.axvline(half, color=INK, lw=0.9, ls=":")
ax.text(half + 0.01, 400, "xi^2 = 4 kappa theta", color=INK, fontsize=8.5)
ax.plot(xis, se["pathwise"], "o-", color=PATHWISE, ms=3.5, lw=1.4, label="pathwise")
ax.plot(xis, se["kink"], "o-", color=KINK, ms=3.5, lw=1.6, label="pathwise + kink term")
ax.plot(xis, se["lr"], "o-", color=LR, ms=3.5, lw=1.6, label="likelihood ratio, first step")
ax.set_yscale("log")
ax.yaxis.set_minor_locator(NullLocator())
ax.set_xlabel("vol of variance xi (kappa = 1.5, theta = v0 = 0.04)")
ax.set_ylabel("standard error, 200,000 paths")
ax.set_title("ATM d2P/dv0^2 under QE, 64 steps: noise of each estimator", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=9, loc="upper left")
ax.grid(True, color=GRID, lw=0.6, which="both")
ax.tick_params(colors=INK)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
fig.tight_layout()
fig.savefig(docs / "v0_volga.png")
print("wrote docs/img/v0_volga.png")
