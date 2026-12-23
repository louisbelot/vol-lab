from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vollab import rbergomi as rb

m = rb.RoughBergomi(xi=0.235**2, eta=1.9, H=0.07, rho=-0.9)
n_paths = 1_000_000

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, T, n, k in [
    (axes[0], 0.041, 64, np.linspace(-0.4, 0.15, 23)),
    (axes[1], 1.0, 256, np.linspace(-0.6, 0.4, 21)),
]:
    for scheme, style in [("exact", dict(color="0.3", lw=2.5)), ("hybrid", dict(color="#dd8452"))]:
        r = rb.smile(m, np.exp(k), T, n, n_paths, scheme, seed=1 if scheme == "exact" else 2)
        ax.plot(k, r.iv, label=scheme, **style)
        if scheme == "hybrid":
            ax.fill_between(k, r.iv - 2 * r.iv_stderr, r.iv + 2 * r.iv_stderr, alpha=0.3, **style)
        print(f"T={T} {scheme:6s} iv " + " ".join(f"{v:.4f}" for v in r.iv[::2]))
        print(f"T={T} {scheme:6s} se " + " ".join(f"{v:.4f}" for v in r.iv_stderr[::2]))
    ax.set_title(f"T = {T}, {n} steps")
    ax.set_xlabel("log-strike k")
    ax.set_ylabel("implied vol")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)

Ts = np.geomspace(0.002, 1.0, 9)
skew = []
for T in Ts:
    k = np.linspace(-1, 1, 5) * 0.03 * np.sqrt(T)
    iv = rb.smile(m, np.exp(k), T, 64, n_paths, seed=3).iv
    skew.append(-np.polyfit(k, iv, 1)[0])
skew = np.array(skew)
slope, level = np.polyfit(np.log(Ts), np.log(skew), 1)
c = -m.rho * m.eta * np.sqrt(2 * m.H) / (2 * (m.H + 0.5) * (m.H + 1.5))
print("T    " + " ".join(f"{t:.4f}" for t in Ts))
print("skew " + " ".join(f"{s:.4f}" for s in skew))
print("asym " + " ".join(f"{s:.4f}" for s in c * Ts ** (m.H - 0.5)))
print(f"fitted slope {slope:.3f}, H - 1/2 = {m.H - 0.5:.3f}")

ax = axes[2]
ax.loglog(Ts, skew, "o", color="#4c72b0", label="Monte Carlo")
ax.loglog(Ts, np.exp(level) * Ts**slope, color="#4c72b0", lw=1, label=f"fit, slope {slope:.2f}")
ax.loglog(
    Ts, c * Ts ** (m.H - 0.5), "--", color="0.3", label=f"short-time limit, slope {m.H - 0.5:.2f}"
)
ax.set_title("ATM skew")
ax.set_xlabel("T")
ax.set_ylabel(r"$-\partial \sigma / \partial k$ at $k = 0$")
ax.set_xticks([0.002, 0.01, 0.1, 1.0], ["0.002", "0.01", "0.1", "1"])
ax.set_yticks([0.3, 0.5, 1, 2, 5], ["0.3", "0.5", "1", "2", "5"])
ax.minorticks_off()
ax.legend(loc="lower left", frameon=False)
ax.grid(alpha=0.3)

fig.suptitle(r"rough Bergomi, $\xi = 0.235^2$, $\eta = 1.9$, $H = 0.07$, $\rho = -0.9$")
fig.tight_layout()
fig.savefig(Path(__file__).parents[1] / "docs" / "img" / "rbergomi.png", dpi=150)
