import time
from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vollab import rbergomi as rb

docs = Path(__file__).resolve().parent.parent / "docs" / "img"
INK, GRID = "#52514e", "#e3e2de"
COLORS = ("#2a78d6", "#2f9e6e", "#eb6834", "#8c4fb8")
m = rb.RoughBergomi(0.235**2, eta=1.9, H=0.07, rho=-0.9)


def best_of(f, n=3):
    out = []
    for _ in range(n):
        t0 = time.perf_counter()
        f()
        out.append(time.perf_counter() - t0)
    return min(out)


def price(steps):
    p = rb.terminal(m, 1.0, steps, n, True, seed=1, backend="cpp", threads=1)
    rb.mixed_otm(p.log_s1, p.qv, m.rho, np.log(K), True, backend="cpp", threads=1)


def grad(steps):
    rb.greeks(m, K, 1.0, steps, n, antithetic=True, seed=1, threads=1)


K = np.exp(np.linspace(-0.3, 0.2, 11))
n = 100_000
print(f"single thread, {n:,} paths (antithetic), {K.size} strikes")
print(f"{'steps':>5} {'inputs':>6} {'pricing':>9} {'gradient':>9} {'ratio':>6} {'bumping':>8}")
for steps in (32, 64, 128, 256, 512, 1024):
    tp, tg = best_of(partial(price, steps)), best_of(partial(grad, steps))
    print(f"{steps:5d} {3 + steps:6d} {tp:8.3f}s {tg:8.3f}s {tg / tp:6.2f} {2 * (3 + steps):8d}")

K = np.exp(np.array([-0.3, -0.15, 0.0, 0.1]))
steps = 64
g = rb.greeks(m, K, 1.0, steps, 2_000_000, antithetic=True, seed=1)
print("\nprice and parameter greeks, T = 1, 64 steps, 2,000,000 paths")
print(f"{'k':>6} {'price':>18} {'d/dH':>18} {'d/deta':>18} {'d/drho':>18}")
for j, k in enumerate(np.log(K)):
    cells = [f"{g.price[j]:.5f} ({g.price_se[j]:.5f})"]
    cells += [f"{g.grad[j, i]:.5f} ({g.grad_se[j, i]:.5f})" for i in range(3)]
    print(f"{k:6.2f} " + " ".join(f"{c:>18}" for c in cells))

profile = g.dxi / g.dxi.mean(axis=1, keepdims=True)
band = 2 * g.dxi_se / g.dxi.mean(axis=1, keepdims=True)
t = (np.arange(steps) + 0.5) / steps
print("\nfirst and last bucket relative to the average bucket")
for j, k in enumerate(np.log(K)):
    print(f"k = {k:5.2f}: {profile[j, 0]:.3f} {profile[j, -1]:.3f} (se {band[j].mean() / 2:.3f})")

fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
ax.axhline(1.0, color=INK, lw=0.9, ls=":", label="Black-Scholes, any strike")
for j, k in enumerate(np.log(K)):
    c = COLORS[j]
    ax.fill_between(t, profile[j] - band[j], profile[j] + band[j], color=c, alpha=0.15, lw=0)
    ax.plot(t, profile[j], color=c, lw=1.5, label=f"log K = {k:+.2f}")
ax.set_xlabel("time of the forward variance bucket (years)")
ax.set_ylabel("dP/dxi(t), relative to the average bucket")
ax.set_title(
    "Where rough Bergomi options load their vega: H = 0.07, eta = 1.9, rho = -0.9, T = 1",
    loc="left",
    fontsize=10,
    color=INK,
)
ax.legend(frameon=False, fontsize=8.5, loc="upper right", bbox_to_anchor=(1.0, 0.95))
ax.grid(True, color=GRID, lw=0.6)
ax.tick_params(colors=INK)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
fig.tight_layout()
fig.savefig(docs / "rbergomi_xi_profile.png")
print("wrote docs/img/rbergomi_xi_profile.png")
