import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vollab import chains, rates, sabr, sabr_pde, surface
from vollab.iv import implied_vol
from vollab.sabr import SABR

BLUE, ORANGE, GREEN, INK = "#2a78d6", "#eb6834", "#3a9a5b", "#52514e"
GRID = "#e3e2de"
docs = Path(__file__).resolve().parent.parent / "docs" / "img"


def simulate(p, f, T, n_paths=200_000, n_steps=2000, seed=1):
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    F = np.full(n_paths, f)
    a = np.full(n_paths, p.alpha)
    for _ in range(n_steps):
        z1 = rng.standard_normal(n_paths)
        z2 = p.rho * z1 + np.sqrt(1 - p.rho**2) * rng.standard_normal(n_paths)
        F = np.maximum(F + a * F**p.beta * np.sqrt(dt) * z1, 0.0)
        a *= np.exp(p.nu * np.sqrt(dt) * z2 - 0.5 * p.nu**2 * dt)
    return F


p, f, T = SABR(0.026, 0.5, -0.1, 0.4), 0.0488, 10.0
t0 = time.perf_counter()
d = sabr_pde.solve(p, f, T)
print(f"PDE on 400 nodes x 100 steps: {1e3 * (time.perf_counter() - t0):.0f} ms")
print(f"mass {d.mass:.15f}, forward / f - 1 = {d.forward / f - 1:.1e}, absorbed {d.m[0]:.4f}")
print(f"Hagan density negative below K = {sabr.arbitrage_strike(p, f, T):.5f}")

t0 = time.perf_counter()
FT = simulate(p, f, T)
print(f"simulation: {time.perf_counter() - t0:.0f} s, absorbed {np.mean(FT == 0.0):.4f}")
K_mc = f * np.array([0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0])
put = K_mc < f
pay = np.where(put, np.maximum(K_mc - FT[:, None], 0.0), np.maximum(FT[:, None] - K_mc, 0.0))
iv_mc = np.where(
    put,
    implied_vol(pay.mean(axis=0), f, K_mc, T, 0.0, kind="put"),
    implied_vol(pay.mean(axis=0), f, K_mc, T, 0.0, kind="call"),
)
print("K/f     simulated   PDE    Hagan")
for k, m, q, h in zip(K_mc / f, iv_mc, d.vol(K_mc), p.vol(f, K_mc, T), strict=True):
    print(f"{k:4.2f}    {100 * m:6.2f}  {100 * q:6.2f}  {100 * h:6.2f}")

chain = chains.fetch_cboe("SPY")
curve = rates.bill_curve(chain.time.date())
smiles = sorted(surface.surface(chain, rate=curve, american=True), key=lambda s: s.T)
print(f"\nSPY {chain.time:%Y-%m-%d %H:%M} UTC, {len(smiles)} expiries")
for beta in (1.0, 0.5):
    bad = []
    for s in smiles:
        fit = sabr.calibrate(s, beta)
        k = sabr.arbitrage_strike(fit, s.F, s.T)
        if k > 0.0:
            bad.append((s, k))
    print(f"beta {beta:g}: negative Hagan density on {len(bad)} of {len(smiles)} expiries")
    for s, k in bad:
        print(f"  {str(s.expiry)[:10]}  below {k / s.F:.3f} F, lowest strike {s.K[0] / s.F:.3f} F")

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=150)
ax = axes[0]
K = np.linspace(0.0003, 0.16, 800)
ax.axhline(0.0, color=INK, lw=0.8)
ax.plot(K, p.density(f, K, T), color=ORANGE, lw=1.6, ls="--", label="Hagan's formula")
keep = d.F[1:-1] <= 0.16
ax.plot(d.F[1:-1][keep], d.q[keep], color=BLUE, lw=1.6, label="arbitrage-free PDE")
ax.set_xlabel("F at expiry")
ax.set_ylabel("density")
ax.set_title(f"density, plus {100 * d.m[0]:.1f}% absorbed at F = 0 (PDE)", loc="left", fontsize=10)
ax.legend(frameon=False, loc="upper right")

ax = axes[1]
K = f * np.linspace(0.06, 3.2, 300)
ax.plot(K / f, 100 * p.vol(f, K, T), color=ORANGE, lw=1.6, ls="--", label="Hagan's formula")
ax.plot(K / f, 100 * d.vol(K), color=BLUE, lw=1.6, label="arbitrage-free PDE")
ax.plot(K_mc / f, 100 * iv_mc, "o", color=GREEN, ms=5, label="simulation, 200k paths")
ax.set_xlabel("K / F")
ax.set_ylabel("implied vol (%)")
ax.set_title("implied vol", loc="left", fontsize=10)
ax.legend(frameon=False, loc="upper right")
for ax in axes:
    ax.grid(True, color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
fig.suptitle(
    f"SABR alpha {p.alpha}, beta {p.beta}, rho {p.rho}, nu {p.nu}, F = {f}, T = {T:g}",
    x=0.01,
    ha="left",
    fontsize=11,
    color=INK,
)
fig.tight_layout()
fig.savefig(docs / "sabr_arbfree.png")
print("wrote docs/img/sabr_arbfree.png")
