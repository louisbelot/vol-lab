from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullLocator

from vollab import calib
from vollab import rough_heston as rh

docs = Path(__file__).resolve().parent.parent / "docs" / "img"
INK, GRID = "#52514e", "#e3e2de"
COLORS = ["#2a78d6", "#eb6834", "#2f9e6e"]
rough = rh.RoughHeston(0.02, 0.3, 0.02, 0.3, -0.7, 0.1)
HORIZON = 2.0
F = 100.0
expiries = {"1 month": 1 / 12, "6 months": 0.5, "2 years": 2.0}
fitted_n = [1, 2, 3, 4, 6, 8]
partition_n = [5, 10, 20, 40, 80, 160]

print(f"relative L2 kernel error on [0, {HORIZON:g}] for H = {rough.H}")
print(" n  fitted   partition   fitted speeds")
fits = {n: rh.kernel_fit(rough.H, n, HORIZON) for n in fitted_n}
for n, (c, x) in fits.items():
    part = rh.kernel_error(rough.H, *rh.lift_weights(rough.H, n), HORIZON)
    speeds = " ".join(f"{v:.3g}" for v in x)
    print(f"{n:2d}  {rh.kernel_error(rough.H, c, x, HORIZON):.4f}   {part:.4f}     {speeds}")

strikes = {}
want = {}
for name, T in expiries.items():
    sd = np.sqrt(rough.v0 * T)
    strikes[name] = F * np.exp(np.linspace(-1.5 * sd, sd, 21))
    want[name] = calib.model_vols(rough, F, strikes[name], T)


def worst(m):
    return {
        name: 100 * np.abs(calib.model_vols(m, F, strikes[name], T) - want[name]).max()
        for name, T in expiries.items()
    }


fields = (rough.v0, rough.lam, rough.theta, rough.nu, rough.rho)
gaps_fit = {n: worst(rh.LiftedHeston(*fields, *fits[n])) for n in fitted_n}
gaps_part = {n: worst(rh.LiftedHeston.from_rough(rough, n)) for n in partition_n}

print("\nlargest vol gap to rough Heston (points), 1.5 sd below to 1 sd above the forward")
print("kernel       n  " + " ".join(f"{name:>9s}" for name in expiries))
for label, gaps in (("fitted", gaps_fit), ("partition", gaps_part)):
    for n, g in gaps.items():
        print(f"{label:10s} {n:3d}  " + " ".join(f"{v:9.3f}" for v in g.values()))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), dpi=150)
ax = axes[0]
ns = np.arange(1, 11)
ax.plot(
    ns,
    [rh.kernel_error(rough.H, *rh.kernel_fit(rough.H, n, HORIZON), HORIZON) for n in ns],
    "o-",
    color=COLORS[0],
    ms=3.5,
    lw=1.6,
    label="L2-optimal nodes",
)
ax.plot(
    ns,
    [rh.kernel_error(rough.H, *rh.lift_weights(rough.H, n), HORIZON) for n in ns],
    "o--",
    color=COLORS[1],
    ms=3.5,
    lw=1.6,
    label="geometric partition",
)
ax.set_yscale("log")
ax.set_xlabel("factors n")
ax.set_ylabel("relative L2 error of the kernel")
ax.set_title(
    f"kernel t^(H-1/2) / Gamma(H+1/2) on [0, {HORIZON:g}y], H = {rough.H}", loc="left", fontsize=10
)
ax.xaxis.set_major_locator(FixedLocator(list(ns)))
ax.yaxis.set_major_locator(FixedLocator([0.05, 0.1, 0.2, 0.5, 1.0]))
ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
ax.yaxis.set_minor_locator(NullLocator())
ax.legend(frameon=False, fontsize=9)

ax = axes[1]
for color, name in zip(COLORS, expiries, strict=True):
    ax.plot(
        fitted_n,
        [gaps_fit[n][name] for n in fitted_n],
        "o-",
        color=color,
        ms=3.5,
        lw=1.6,
        label=f"{name}, L2-optimal",
    )
    ax.plot(
        partition_n,
        [gaps_part[n][name] for n in partition_n],
        "o--",
        color=color,
        ms=3.5,
        lw=1.2,
        alpha=0.7,
        label=f"{name}, partition",
    )
ax.set_xscale("log")
ax.set_yscale("log")
ax.xaxis.set_major_locator(FixedLocator([1, 2, 4, 8, 20, 40, 80, 160]))
ax.xaxis.set_major_formatter(FormatStrFormatter("%d"))
ax.xaxis.set_minor_locator(NullLocator())
ax.yaxis.set_major_locator(FixedLocator([0.01, 0.03, 0.1, 0.3, 1.0, 2.0]))
ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
ax.yaxis.set_minor_locator(NullLocator())
ax.set_xlabel("factors n")
ax.set_ylabel("largest vol gap to rough Heston (points)")
ax.set_title("lifted Heston prices against the Adams solution", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.17))
for ax in axes:
    ax.grid(True, color=GRID, lw=0.6, which="both")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
fig.tight_layout()
fig.savefig(docs / "lift_kernel.png")
print("wrote docs/img/lift_kernel.png")
