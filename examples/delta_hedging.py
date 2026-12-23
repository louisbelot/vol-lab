from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vollab import bs, hedging

BLUE, ORANGE, GREEN, INK = "#2a78d6", "#eb6834", "#3a9a5b", "#52514e"
GRID = "#e3e2de"
docs = Path(__file__).resolve().parent.parent / "docs" / "img"

S0, K, T, sigma = 100.0, 100.0, 1.0, 0.2
vega = float(bs.greeks(S0, K, T, 0.0, sigma).vega)


def derman_kamal(n):
    return np.sqrt(np.pi / 4) * vega * sigma / np.sqrt(n)


print("hedging a long 1y ATM call at the true vol (20%), 50k paths")
print("   N   mean P&L   sd P&L   sqrt(pi/4) vega sigma / sqrt(N)")
ns = np.array([4, 12, 26, 52, 126, 252, 504, 1008])
sds, pnls = [], {}
for n in ns:
    S = hedging.gbm(S0, 0.08, sigma, T, int(n), 50_000, seed=int(n))
    h = hedging.hedge(S, K, T, 0.0, sigma)
    sds.append(h.pnl.std())
    pnls[int(n)] = h.pnl
    print(f"{n:4d}   {h.pnl.mean():+.4f}   {h.pnl.std():.4f}   {derman_kamal(n):.4f}")

S = hedging.gbm(S0, 0.08, 0.25, T, 252, 5000, seed=1)
h = hedging.hedge(S, K, T, 0.0, sigma)
expected = bs.price(S0, K, T, 0.0, 0.25) - bs.price(S0, K, T, 0.0, sigma)
print(f"\nimplied 20%, realized 25%, daily hedge at implied: mean {h.pnl.mean():.3f}")
print(f"  V(25%) - V(20%) = {expected:.3f}, sd {h.pnl.std():.3f}")
print(f"  corr(P&L, gamma P&L) = {np.corrcoef(h.pnl, h.gamma_pnl)[0, 1]:.4f}")
hr = hedging.hedge(S, K, T, 0.0, sigma, sigma_hedge=0.25)
print(f"  same paths hedged at realized: mean {hr.pnl.mean():.3f}, sd {hr.pnl.std():.3f}")

print("\nshort 1y ATM call, daily hedge, cost per unit traded")
print(" cost   leland vol   P&L at 20%   P&L at leland vol   setup cost")
S = hedging.gbm(S0, 0.0, sigma, T, 252, 50_000, seed=2)
for c in (0.0005, 0.001, 0.002, 0.005):
    sl = hedging.leland_vol(sigma, c, T / 252)
    naive = hedging.hedge(S, K, T, 0.0, sigma, side=-1.0, cost=c).pnl.mean()
    lel = hedging.hedge(S, K, T, 0.0, sl, side=-1.0, cost=c).pnl.mean()
    setup = c * S0 * bs.greeks(S0, K, T, 0.0, sl).delta
    print(f"{c:.4f}   {100 * sl:6.2f}%     {naive:+.3f}       {lel:+.3f}            {setup:.3f}")

fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), dpi=150)
ax = axes[0]
bins = np.linspace(-4.0, 4.0, 121)
for n, color, ls in ((12, ORANGE, "--"), (52, GREEN, "-."), (252, BLUE, "-")):
    ax.hist(pnls[n], bins=bins, density=True, histtype="step", color=color, ls=ls, lw=1.5)
    ax.plot([], [], color=color, ls=ls, lw=1.5, label=f"N = {n}, sd {pnls[n].std():.2f}")
ax.set_xlabel("P&L at expiry")
ax.set_ylabel("density")
ax.set_title("hedged at the true vol, N rebalances", loc="left", fontsize=10)
ax.legend(frameon=False, loc="upper left", fontsize=9)

ax = axes[1]
grid = np.geomspace(ns[0], ns[-1], 50)
ax.plot(grid, derman_kamal(grid), color=INK, lw=1.2, label="sqrt(pi/4) vega sigma / sqrt(N)")
ax.plot(ns, sds, "o", color=BLUE, ms=6, label="simulated sd")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xticks(
    [5, 10, 20, 50, 100, 200, 500, 1000], ["5", "10", "20", "50", "100", "200", "500", "1000"]
)
ax.set_yticks([0.2, 0.5, 1, 2, 4], ["0.2", "0.5", "1", "2", "4"])
ax.minorticks_off()
ax.set_xlabel("rebalances N (log scale)")
ax.set_ylabel("sd of P&L (log scale)")
ax.set_title("hedging error against Derman and Kamal", loc="left", fontsize=10)
ax.legend(frameon=False, loc="upper right", fontsize=9)

ax = axes[2]
ax.plot(h.gamma_pnl, h.pnl, ".", color=BLUE, ms=2, alpha=0.35)
lim = np.array([min(h.gamma_pnl.min(), h.pnl.min()), max(h.gamma_pnl.max(), h.pnl.max())])
ax.plot(lim, lim, color=INK, lw=1.0, label="y = x")
ax.set_xlabel("sum of 0.5 gamma S^2 (R^2 - sigma_i^2 dt)")
ax.set_ylabel("hedged P&L")
ax.set_title("implied 20%, realized 25%, daily hedge", loc="left", fontsize=10)
ax.legend(frameon=False, loc="upper left", fontsize=9)
for ax in axes:
    ax.grid(True, color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
fig.suptitle(
    "Delta-hedging a 1y at-the-money call (S = K = 100, r = 0)",
    x=0.01,
    ha="left",
    fontsize=11,
    color=INK,
)
fig.tight_layout()
fig.savefig(docs / "delta_hedging.png")
print("wrote docs/img/delta_hedging.png")
