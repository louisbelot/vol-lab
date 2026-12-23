import warnings
from functools import cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullLocator

from vollab import calib, rlsv
from vollab import rbergomi as rb
from vollab import rough_heston as rh

warnings.simplefilter("ignore", RuntimeWarning)
docs = Path(__file__).resolve().parent.parent / "docs" / "img"
INK, GRID = "#52514e", "#e3e2de"
COLORS = {"l1": "#2a78d6", "l2": "#eb6834"}
NS = list(range(1, 11))

rough = rh.RoughHeston(0.02, 0.3, 0.02, 0.3, -0.7, 0.1, 2000)
fields = (rough.v0, rough.lam, rough.theta, rough.nu, rough.rho)
paper = {
    "l1": [7.348, 2.050, 0.738, 0.306, 0.140, 0.069, 0.029, 0.019, 0.008, 0.004],
    "l2": [0.894, 0.650, 0.553, 0.427, 0.319, 0.236, 0.174, 0.128, 0.094, 0.070],
}


@cache
def reference(T, N):
    K = np.exp(np.linspace(-1.0, 0.5, 301) * np.sqrt(T))
    return K, calib.model_vols(rough, 1.0, K, T, N)


def worst(T, kernel, N):
    K, want = reference(T, N)
    lift = rh.LiftedHeston(*fields, *kernel, 1600)
    return 100 * np.abs(calib.model_vols(lift, 1.0, K, T, N) / want - 1).max()


T0 = 0.01
smile = {norm: [worst(T0, rh.kernel_fit(rough.H, n, T0, norm), 1024) for n in NS] for norm in paper}
print(f"rough Heston, T = {T0}: largest relative vol error (%), 301 strikes")
print(" n    L1 here   L1 paper   L2 here   L2 paper")
for i, n in enumerate(NS):
    print(
        f"{n:2d}  {smile['l1'][i]:8.3f}  {paper['l1'][i]:8.3f}  "
        f"{smile['l2'][i]:8.3f}  {paper['l2'][i]:8.3f}"
    )

surface_T = np.linspace(0.04, 1.0, 25)
print("\nrough Heston surface, 25 expiries in [0.04, 1], nodes fitted on [0, 1]")
print(" n   L1 worst %   L2 worst %")
for n in (2, 4, 6, 8):
    kernels = [rh.kernel_fit(rough.H, n, 1.0, norm) for norm in paper]
    row = [max(worst(T, kernel, 512) for T in surface_T) for kernel in kernels]
    print(f"{n:2d}  {row[0]:10.3f}  {row[1]:10.3f}")

m = rb.RoughBergomi(0.235**2, 1.9, 0.07, -0.9)
T, n_steps, n_paths, chunk = 0.25, 63, 1_000_000, 200_000
dt = T / n_steps
products = ["put 85", "put 95", "call 100", "call 105", "down-out put 85", "up-out call 110"]
K = np.array([0.85, 0.95, 1.0, 1.05])


def payoffs(drivers, rng):
    x, lo, hi = (np.zeros(chunk) for _ in range(3))
    for v, dw in drivers:
        x = rlsv.move(m.rho, x, v, dw, 1.0, dt, rng.standard_normal(chunk))[0]
        lo, hi = np.minimum(lo, x), np.maximum(hi, x)
    S = np.exp(x)[:, None]
    return np.c_[
        np.maximum(K[:2] - S, 0.0),
        np.maximum(S - K[2:], 0.0),
        np.maximum(1.0 - S[:, 0], 0.0) * (lo > np.log(0.85)),
        np.maximum(S[:, 0] - 1.0, 0.0) * (hi < np.log(1.1)),
    ]


def exact(rng):
    t = np.linspace(0.0, T, n_steps + 1)
    L = np.linalg.cholesky(rb.exact_cov(m.H, t[1:]))
    g = rng.standard_normal((chunk, 2 * n_steps)) @ L.T
    Y = np.c_[np.zeros(chunk), g[:, :n_steps]]
    W = np.diff(g[:, n_steps:], axis=1, prepend=0.0)
    V = m.forward_variance(t) * np.exp(m.eta * Y - 0.5 * m.eta**2 * t ** (2 * m.H))
    return zip(V.T, W.T, strict=False)


def mc(drivers, seed):
    rng = np.random.default_rng(seed)
    P = np.vstack([payoffs(drivers(rng), rng) for _ in range(n_paths // chunk)])
    return P.mean(0), P.std(0) / np.sqrt(len(P))


ref, ref_se = mc(exact, 1)
lift_n = [1, 2, 3, 4, 6, 8]
gaps = {}
print(f"\nrough Bergomi H = {m.H}, eta = {m.eta}, rho = {m.rho}, {T:g}y, daily monitoring")
print("exact Cholesky: " + "  ".join(f"{p} {v:.5f}" for p, v in zip(products, ref, strict=True)))
print("lift minus exact (bp of spot), in brackets the gap over its standard error")
for norm in paper:
    for n in lift_n:
        lf = rlsv.lift(m.H, n, T, norm)
        p, se = mc(lambda rng, lf=lf: rlsv.lifted(m, lf, T, n_steps, chunk, rng), 2)
        gaps[norm, n] = (1e4 * (p - ref), 1e4 * np.hypot(se, ref_se))
        cells = "  ".join(f"{g:6.1f} ({g / s:5.1f})" for g, s in zip(*gaps[norm, n], strict=True))
        print(f"{norm} {n}  {cells}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), dpi=150)
ax = axes[0]
for norm, label in (("l1", "L1-optimal"), ("l2", "L2-optimal")):
    ax.plot(NS, smile[norm], "o-", color=COLORS[norm], ms=3.5, lw=1.6, label=f"{label}, here")
    ax.plot(NS, paper[norm], "s", color=COLORS[norm], ms=7, mfc="none", label=f"{label}, paper")
ax.set_yscale("log")
ax.xaxis.set_major_locator(FixedLocator(NS))
ax.yaxis.set_major_locator(FixedLocator([0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10]))
ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
ax.yaxis.set_minor_locator(NullLocator())
ax.set_xlabel("factors n")
ax.set_ylabel("largest relative vol error (%)")
ax.set_title(
    f"rough Heston smile at T = {T0}, H = {rough.H} (Bayer-Breneis Table 3)",
    loc="left",
    fontsize=10,
)
ax.legend(frameon=False, fontsize=8.5)

ax = axes[1]
for i, style in ((4, "-"), (5, "--")):
    for norm, label in (("l1", "L1"), ("l2", "L2")):
        g = np.array([gaps[norm, n][0][i] for n in lift_n])
        s = np.array([gaps[norm, n][1][i] for n in lift_n])
        ax.plot(lift_n, g, "o" + style, color=COLORS[norm], ms=3.5, lw=1.5)
        ax.fill_between(lift_n, g - 2 * s, g + 2 * s, color=COLORS[norm], alpha=0.12, lw=0)
        ax.plot([], [], style, color=COLORS[norm], label=f"{label}, {products[i]}")
ax.axhline(0.0, color=INK, lw=0.8)
ax.xaxis.set_major_locator(FixedLocator(lift_n))
ax.set_xlabel("factors n")
ax.set_ylabel("lift minus exact (bp of spot), 2 se band")
ax.set_title(f"rough Bergomi barriers, {T:g}y, H = {m.H}, eta = {m.eta}", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8.5, ncol=2)
for ax in axes:
    ax.grid(True, color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
fig.tight_layout()
fig.savefig(docs / "lift_norms.png")
print("wrote docs/img/lift_norms.png")
