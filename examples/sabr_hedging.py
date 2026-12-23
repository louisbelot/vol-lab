from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vollab import bs, sabr
from vollab import vegahedge as vh

BLUE, ORANGE, GREEN, RED, PURPLE = "#2a78d6", "#eb6834", "#3a9a5b", "#c8463d", "#7d5ba6"
GREY, GRID, INK = "#8a8984", "#e3e2de", "#52514e"
docs = Path(__file__).resolve().parent.parent / "docs" / "img"

p = sabr.SABR(alpha=0.2, beta=1.0, rho=-0.6, nu=1.0)
F0, T, n_fine, n_paths = 100.0, 0.25, 252, 4000
options = [
    vh.Option(90.0, T, "put"),
    vh.Option(100.0, 0.5),
    vh.Option(90.0, 0.5, "put"),
    vh.Option(110.0, 0.5),
]
runs = [
    ("BS delta", "bs_delta", (), GREY, ":"),
    ("SABR delta", "model_delta", (), RED, ":"),
    ("Bartlett delta", "mv_delta", (), ORANGE, "--"),
    ("BS vega, 6m", "bs_vega", (1,), BLUE, "--"),
    ("SABR vega, 6m", "model_vega", (1,), GREEN, "-"),
    ("vanna-volga, 6m", "vanna_volga", (2, 1, 3), PURPLE, "-"),
]

F, alpha = sabr.paths(p, F0, T, n_fine, n_paths, seed=2026)
t = np.linspace(0.0, T, n_fine + 1)
full = vh.sabr_book(p, F, alpha, t, options)
print(f"short 3m 90 put worth {full.marks[0].price[0, 0]:.4f} (iv {full.marks[0].iv[0, 0]:.4f})")

F6, _ = sabr.paths(p, F0, 0.5, 256, 400_000, seed=7)
print("\nHagan price vs simulated SABR price at t = 0")
for o in options:
    pay = np.maximum(bs.payoff_sign(o.kind) * (F6[int(256 * o.T / 0.5)] - o.K), 0.0)
    hagan = bs.price(F0, o.K, o.T, 0.0, p.vol(F0, o.K, o.T), kind=o.kind)
    se = pay.std() / np.sqrt(len(pay))
    print(f"{o.T:.2f} {o.K:5.0f} {o.kind:4s} hagan {hagan:.4f}  mc {pay.mean():.4f} ({se:.4f})")

counts = [4, 12, 21, 63, 126, 252]
sd = {name: [] for name, *_ in runs}
daily = {}
for n in counts:
    b = vh.thin(full, n_fine // n)
    for name, strategy, hedges, *_ in runs:
        pl = vh.pnl(b, strategy, hedges, rho_xi=p.rho * p.nu)
        sd[name].append(pl.std())
        if n == 63:
            daily[name] = pl

print("\nsd of hedged P&L by number of rebalances")
print(f"{'':20s}" + "".join(f"{n:>8d}" for n in counts))
for name, *_ in runs:
    print(f"{name:20s}" + "".join(f"{s:8.3f}" for s in sd[name]))

print("\ndaily rebalancing (63 dates)")
print(f"{'':20s}    mean      se      sd   1% q  99% q")
for name, pl in daily.items():
    q1, q99 = np.quantile(pl, [0.01, 0.99])
    se = pl.std() / np.sqrt(len(pl))
    print(f"{name:20s} {pl.mean():+7.3f} {se:7.3f} {pl.std():7.3f} {q1:+6.2f} {q99:+6.2f}")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150)
ax = axes[0]
for name, _, _, color, ls in runs:
    ax.plot(counts, sd[name], ls, color=color, lw=1.6, marker="o", ms=3.5, label=name)
ref = sd["SABR vega, 6m"][2] * np.sqrt(counts[2] / np.array(counts, dtype=float))
ax.plot(counts, ref, color=INK, lw=0.8, alpha=0.6, label="slope -1/2")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xticks(counts, [str(n) for n in counts])
ax.set_yticks([0.2, 0.3, 0.5, 1.0, 2.0], ["0.2", "0.3", "0.5", "1", "2"])
ax.minorticks_off()
ax.set_xlabel("rebalances over 3 months")
ax.set_ylabel("sd of P&L (per 100 of forward)")
ax.set_title("short 3m 90 put, SABR beta = 1, rho = -0.6, nu = 1", loc="left", fontsize=10)
ax.grid(True, which="both", color=GRID, lw=0.6)
ax.legend(frameon=False, fontsize=8, loc="lower left")

ax = axes[1]
bins = np.linspace(-5.0, 3.0, 81)
for name, _, _, color, ls in runs:
    if name in ("BS delta", "Bartlett delta", "BS vega, 6m", "vanna-volga, 6m"):
        ax.hist(daily[name], bins=bins, density=True, histtype="step", color=color, ls=ls, lw=1.5)
        ax.plot([], [], color=color, ls=ls, lw=1.5, label=f"{name}, sd {daily[name].std():.2f}")
ax.set_yscale("log")
ax.set_xlabel("P&L at expiry, daily rebalancing")
ax.set_ylabel("density")
ax.set_title("P&L distributions", loc="left", fontsize=10)
ax.grid(True, color=GRID, lw=0.6)
ax.legend(frameon=False, fontsize=8, loc="upper left")
for a in axes:
    for side in ("top", "right"):
        a.spines[side].set_visible(False)
fig.tight_layout()
fig.savefig(docs / "sabr_hedging.png")
