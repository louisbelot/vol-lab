import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vollab.hcir import CIR, HCIR
from vollab.heston import Heston
from vollab.hhw import HHW, HullWhite
from vollab.iv import implied_vol

BLUE, ORANGE, GRID, INK, SHADE = "#2a78d6", "#eb6834", "#e3e2de", "#52514e", "#d9d7d2"
docs = Path(__file__).resolve().parent.parent / "docs" / "img"

GO = Heston(v0=0.05, kappa=0.3, theta=0.05, xi=0.6, rho=-0.3)
HW = HullWhite(lam=0.01, eta=0.01)
CURVE = HW.vasicek(r0=0.02, theta=0.02)
RATES = CIR(r0=0.04, lam=0.3, theta=0.05, eta=0.1)
K = np.array([40.0, 60.0, 80.0, 100.0, 120.0, 150.0, 180.0])
T = 10.0
RHOS = np.array([-0.5, -0.3, -0.1, 0.1, 0.3, 0.5, 0.7])
N_PATHS = 400_000


def mc_vols(res, P):
    px = np.array([x.price for x in res])
    se = np.array([x.stderr for x in res])
    r = -np.log(P) / T
    iv = implied_vol(px, 100.0, K, T, r)
    return 100 * iv, 100 * (implied_vol(px + se, 100.0, K, T, r) - iv)


def approx_vols(f):
    try:
        return 100 * f()
    except ValueError:
        return np.full(len(K), np.nan)


def run(name, make, mc, vols):
    out = []
    print(name)
    print(" rho_xr     K    MC (se)       H1 - MC   H2 - MC")
    for i, rho in enumerate(RHOS):
        m = make(rho)
        iv, se = mc(m, i)
        e1 = approx_vols(lambda m=m: vols(m, "h1")) - iv
        e2 = approx_vols(lambda m=m: vols(m, "h2")) - iv
        for k, a, s, x, y in zip(K, iv, se, e1, e2, strict=True):
            print(f"{rho:+7.1f} {k:5.0f}  {a:6.2f} ({s:.2f})   {x:+7.2f}   {y:+7.2f}")
        out.append((np.abs(e1).max(), np.abs(e2).max(), 2 * se.max()))
    return np.array(out)


t0 = time.perf_counter()
P_HW = float(CURVE(T))
hhw = run(
    "Heston-Hull-White, T = 10, implied vols in %",
    lambda rho: HHW(GO, HW, rho_xr=rho),
    lambda m, i: mc_vols(m.mc_price(100.0, K, T, CURVE, 100, N_PATHS, seed=200 + i), P_HW),
    lambda m, a: m.implied_vol(100.0, K, T, P_HW, approx=a),
)
P_CIR = float(RATES.bond(T))
hcir = run(
    "Heston-CIR, T = 10, implied vols in %",
    lambda rho: HCIR(GO, RATES, rho_xr=rho),
    lambda m, i: mc_vols(m.mc_price(100.0, K, T, 100, N_PATHS, seed=300 + i), P_CIR),
    lambda m, a: m.implied_vol(100.0, K, T, approx=a),
)
print(f"{time.perf_counter() - t0:.1f} s")

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK, "axes.labelcolor": INK})
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), sharey=True)
titles = (
    r"Heston-Hull-White, $\eta$ = 1%, $\lambda$ = 0.01",
    r"Heston-CIR, $\eta$ = 0.1, $\lambda$ = 0.3",
)
for ax, data, title in zip(axes, (hhw, hcir), titles, strict=True):
    ax.fill_between(RHOS, 0, data[:, 2], color=SHADE, lw=0, label="MC, 2 se")
    ax.plot(RHOS, data[:, 0], "o-", color=ORANGE, lw=1.8, ms=4, label="H1: E sqrt(v) frozen")
    ax.plot(RHOS, data[:, 1], "o-", color=BLUE, lw=1.8, ms=4, label="H2: Gaussian sqrt(v) state")
    first = RHOS[np.isfinite(data[:, 0])][0]
    ax.text(
        -0.5, 0.55, f"H1 cf does not decay\nfor rho_xr < {first:+.1f}", fontsize=8.5, color=ORANGE
    )
    ax.set_xlabel(r"stock-rate correlation $\rho_{xr}$")
    ax.set_title(title)
    ax.grid(color=GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("worst error vs MC over 7 strikes (vol pts)")
axes[0].legend(frameon=False, fontsize=8.5, loc="upper center")
axes[0].set_ylim(bottom=0)
fig.suptitle(
    "T = 10, Heston v0 = 0.05, kappa = 0.3, theta = 0.05, xi = 0.6, rho = -0.3", fontsize=9.5
)
fig.tight_layout()
fig.savefig(docs / "hybrid_h2.png", dpi=150)
