"""Pricing error against Black-Scholes as the grids get finer. Writes docs/convergence.png."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vollab import bs, pde, trees

args = dict(S=100.0, K=105.0, T=1.0, r=0.04, sigma=0.25, q=0.01, kind="put")
exact = bs.price(**args)

n_tree = np.unique(np.geomspace(10, 2000, 160).astype(int))
n_lr = n_tree[n_tree % 2 == 1]
n_pde = np.unique(np.geomspace(20, 1600, 14).astype(int))

series = [
    ("CRR binomial", "#2a78d6", n_tree, [trees.binomial(**args, n=n) for n in n_tree]),
    ("Trinomial", "#1baf7a", n_tree, [trees.trinomial(**args, n=n) for n in n_tree]),
    ("Leisen-Reimer", "#eb6834", n_lr, [trees.binomial(**args, n=n, method="lr") for n in n_lr]),
    ("Crank-Nicolson", "#eda100", n_pde, [pde.price(**args, nx=n, nt=n).price for n in n_pde]),
]

fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
for label, color, n, v in series:
    err = np.abs(np.array(v) - exact)
    marker = "o" if label == "Crank-Nicolson" else None
    ax.loglog(n, err, color=color, lw=1.6, marker=marker, ms=4, label=label)

ax.set_xlabel("steps n (tree time steps; PDE uses nx = nt = n)")
ax.set_ylabel("|price - Black-Scholes|")
ax.set_title("European put, S = 100, K = 105, T = 1, sigma = 25%", loc="left", fontsize=11)
ax.grid(True, which="major", color="#d9d9d6", lw=0.6)
ax.grid(True, which="minor", color="#ececea", lw=0.4)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.legend(frameon=False, loc="lower left")
fig.tight_layout()

out = Path(__file__).resolve().parent.parent / "docs" / "convergence.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out)
print(f"wrote {out}")
for label, _, n, v in series:
    print(f"{label:15s} n={n[-1]:5d}  error {abs(v[-1] - exact):.2e}")
