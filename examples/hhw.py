import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vollab.heston import Heston
from vollab.hhw import HHW, HullWhite, flat_curve
from vollab.iv import implied_vol

BLUE, ORANGE, PURPLE, GREEN, GRID, INK = (
    "#2a78d6",
    "#eb6834",
    "#7d5ba6",
    "#3a9a5b",
    "#e3e2de",
    "#52514e",
)
docs = Path(__file__).resolve().parent.parent / "docs" / "img"

GO = Heston(v0=0.05, kappa=0.3, theta=0.05, xi=0.6, rho=-0.3)
GO_RATES = HullWhite(lam=0.01, eta=0.01)
GO_CURVE = GO_RATES.vasicek(r0=0.02, theta=0.02)
GO_K = np.array([40.0, 60.0, 80.0, 100.0, 120.0, 150.0, 180.0])
GO_MC = {
    0.2: ([40, 80, 100, 120, 180], [26.26, 20.07, 18.43, 17.51, 17.40]),
    0.6: ([40, 80, 100, 120, 180], [26.27, 20.59, 19.11, 18.31, 18.25]),
}

EQ = Heston(v0=0.04, kappa=1.5, theta=0.04, xi=0.5, rho=-0.7)
RATES = HullWhite(lam=0.05, eta=0.01)
R = 0.04
CURVE = flat_curve(R)
MATS = np.linspace(0.25, 30.0, 120)
MC_MATS = np.array([1.0, 3.0, 5.0, 10.0, 20.0, 30.0])
RHOS = (-0.3, 0.0, 0.3, 0.6)


def mc_vols(m, K, T, curve, n_paths=400_000, seed=0):
    res = m.mc_price(100.0, K, T, curve, max(int(20 * T), 40), n_paths, seed=seed)
    px = np.array([x.price for x in res])
    se = np.array([x.stderr for x in res])
    r = -np.log(curve(T)) / T
    iv = implied_vol(px, 100.0, K, T, r)
    return 100 * iv, 100 * (implied_vol(px + se, 100.0, K, T, r) - iv)


def atm(m, T):
    P = float(CURVE(T))
    try:
        return 100 * m.implied_vol(100.0, 100.0 / P, T, P)[0]
    except ValueError:
        return np.nan


t0 = time.perf_counter()
P10 = float(GO_CURVE(10.0))
print("Grzelak and Oosterlee (2011) Table 1, T = 10, implied vols in %")
table = {}
for rho in GO_MC:
    m = HHW(GO, GO_RATES, rho_xr=rho)
    h1 = 100 * m.implied_vol(100.0, GO_K, 10.0, P10)
    mc, se = mc_vols(m, GO_K, 10.0, GO_CURVE, seed=int(10 * rho))
    table[rho] = h1, mc, se
    print(f"rho_xr = {rho:.1f}")
    print("   K    H1-HW    MC (se)     H1-HW - MC")
    for k, a, b, s in zip(GO_K, h1, mc, se, strict=True):
        print(f"{k:5.0f}  {a:6.2f}   {b:6.2f} ({s:.2f})  {a - b:+.2f}")

print()
print("ATM-forward vols in %, Heston with deterministic rates, H1-HW and MC (se)")
heston = [atm(HHW(EQ, HullWhite(RATES.lam, 1e-12)), T) for T in MATS]
curves, mc_atm = {}, {}
for rho in RHOS:
    m = HHW(EQ, RATES, rho_xr=rho)
    curves[rho] = [atm(m, T) for T in MATS]
    for i, T in enumerate(MC_MATS):
        F = 100.0 / float(CURVE(T))
        iv, se = mc_vols(m, np.array([F]), T, CURVE, n_paths=200_000, seed=100 + i)
        mc_atm.setdefault(rho, []).append((iv[0], se[0]))
        h = atm(HHW(EQ, HullWhite(RATES.lam, 1e-12)), T)
        print(
            f"rho_xr={rho:+.1f} T={T:4.0f}: heston {h:.2f}  H1-HW {atm(m, T):6.2f}"
            f"  MC {iv[0]:.2f} ({se[0]:.2f})"
        )
print(f"{time.perf_counter() - t0:.1f} s")

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK, "axes.labelcolor": INK})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

ax1.plot(MATS, heston, color=INK, lw=1.6, ls="--", label="Heston, deterministic rates")
for rho, c in zip(RHOS, (GREEN, BLUE, ORANGE, PURPLE), strict=True):
    ax1.plot(MATS, curves[rho], color=c, lw=1.8, label=rf"H1-HW, $\rho_{{xr}}$ = {rho:+.1f}")
    mv, ms = np.array(mc_atm[rho]).T
    ax1.errorbar(MC_MATS, mv, yerr=2 * ms, fmt="o", ms=4, color=c, mfc="white", capsize=2)
ax1.plot([], [], "o", ms=4, color=INK, mfc="white", label="MC, 2 se")
ax1.set_xlabel("maturity (years)")
ax1.set_ylabel("ATM-forward implied vol (%)")
ax1.set_title(r"ATM term structure, Hull-White $\eta$ = 1%, $\lambda$ = 0.05")
ax1.legend(frameon=False, fontsize=8.5, loc="upper left")

for rho, c in ((0.2, BLUE), (0.6, PURPLE)):
    h1, mc, se = table[rho]
    ax2.plot(GO_K, h1, color=c, lw=1.8, label=rf"H1-HW, $\rho_{{xr}}$ = {rho}")
    ax2.errorbar(
        GO_K, mc, yerr=2 * se, fmt="o", ms=4, color=c, mfc="white", capsize=2, label="our MC, 2 se"
    )
    k, v = GO_MC[rho]
    ax2.plot(k, v, "x", color=c, ms=7, mew=1.6, label="paper's MC")
ax2.set_xlabel("strike (S = 100)")
ax2.set_ylabel("implied vol (%)")
ax2.set_title("Grzelak-Oosterlee Table 1 case, T = 10")
ax2.legend(frameon=False, fontsize=8.5, loc="upper right")

for ax in (ax1, ax2):
    ax.grid(color=GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(docs / "hhw.png", dpi=150)
