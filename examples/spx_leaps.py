import time
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np

from vollab import calib, chains, rates, surface
from vollab.heston import Heston
from vollab.hhw import HHW, HullWhite

BLUE, ORANGE, PURPLE, GREEN, GRID, INK = (
    "#2a78d6",
    "#eb6834",
    "#7d5ba6",
    "#3a9a5b",
    "#e3e2de",
    "#52514e",
)
docs = Path(__file__).resolve().parent.parent / "docs" / "img"

DELTA = (0.1, 0.9)
X0 = [0.02, 1.0, 0.04, 0.6, -0.7]
BOUNDS = ([1e-4, 0.05, 1e-3, 0.05, -0.99], [0.2, 10.0, 0.2, 3.0, 0.5])
HW = HullWhite(lam=0.05, eta=0.01)
RHOS = (-0.3, 0.0, 0.3)

path = chains.snapshots("_SPX")[-1]
chain = chains.load_snapshot(path)
day = (chain.time - timedelta(hours=5)).date()
smiles = [s for s in surface.surface(chain) if s.T > 0.9]
bills = rates.bill_curve(day, max_age=np.inf)
print(f"SPX {chain.spot:.2f}, {path.name}, {len(smiles)} expiries past 0.9 years")
print("    T   box rate   52w bill   F / S    strikes in band")
band = [surface.delta_band(s, DELTA) & np.isfinite(surface.vol_weights(s)) for s in smiles]
for s, ok in zip(smiles, band, strict=True):
    print(
        f"{s.T:5.2f}   {100 * -np.log(s.D) / s.T:6.3f}%   {100 * float(bills(bills.T.max())):6.3f}%"
        f"   {s.F / chain.spot:.4f}   {ok.sum():4d}"
    )


def hhw(x, rho):
    m = HHW(Heston(*x), HW, rho_xr=rho)
    return SimpleNamespace(model=m, price=lambda F, K, T, N: m.price(F, K, T, 1.0, approx="h2"))


def rmse(m, s, ok):
    return 100 * np.sqrt(np.mean((calib.model_vols(m, s.F, s.K[ok], s.T) - s.iv[ok]) ** 2))


fits = {}
t0 = time.perf_counter()
fits["Heston"] = calib.fit(lambda x: Heston(*x), X0, BOUNDS, smiles, DELTA)
print(f"Heston fit in {time.perf_counter() - t0:.0f} s")
h = fits["Heston"]
start = [h.v0, h.kappa, h.theta, h.xi, h.rho]
for rho in RHOS:
    t0 = time.perf_counter()
    fits[rho] = calib.fit(lambda x, rho=rho: hhw(x, rho), start, BOUNDS, smiles, DELTA)
    print(f"H2-HW rho_xr = {rho:+.1f} fit in {time.perf_counter() - t0:.0f} s")

print()
print("model              v0      kappa   theta   xi      rho     RMSE by expiry (vol pts)")
errs = {}
for name, m in fits.items():
    h = m if name == "Heston" else m.model.heston
    errs[name] = [rmse(m, s, ok) for s, ok in zip(smiles, band, strict=True)]
    label = name if name == "Heston" else f"H2-HW {name:+.1f}"
    print(
        f"{label:16s} {h.v0:.4f}  {h.kappa:6.3f}  {h.theta:.4f}  {h.xi:.3f}  {h.rho:+.3f}  "
        + " ".join(f"{e:.2f}" for e in errs[name])
    )

T = np.array([s.T for s in smiles])
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK, "axes.labelcolor": INK})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
far = smiles[-3]
ok = band[-3]
K = np.linspace(far.K[ok].min(), far.K[ok].max(), 120)
ax1.fill_between(
    far.K[ok], 100 * far.iv_bid[ok], 100 * far.iv_ask[ok], color=GRID, lw=0, label="bid / ask"
)
ax1.plot(far.K[ok], 100 * far.iv[ok], "o", ms=3, color=INK, mfc="white", label="mid")
colors = dict(zip(fits, (INK, GREEN, BLUE, ORANGE), strict=True))
for name, m in fits.items():
    label = (
        "Heston, deterministic rates"
        if name == "Heston"
        else rf"H2-HW, $\rho_{{xr}}$ = {name:+.1f}"
    )
    ls = "--" if name == "Heston" else "-"
    ax1.plot(
        K,
        100 * calib.model_vols(m, far.F, K, far.T),
        color=colors[name],
        ls=ls,
        lw=1.6,
        label=label,
    )
ax1.set_xlabel("strike")
ax1.set_ylabel("implied vol (%)")
ax1.set_title(f"SPX {far.T:.1f}-year smile, joint fit to {len(smiles)} expiries")
ax1.legend(frameon=False, fontsize=8.5)

for name, e in errs.items():
    ls = "--" if name == "Heston" else "-"
    ax2.plot(T, e, "o" + ls, color=colors[name], lw=1.6, ms=4)
ax2.set_xlabel("maturity (years)")
ax2.set_ylabel("RMSE inside 10-90 delta (vol pts)")
ax2.set_title("fit error by expiry")
ax2.set_ylim(bottom=0)
for ax in (ax1, ax2):
    ax.grid(color=GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(docs / "spx_leaps.png", dpi=150)
