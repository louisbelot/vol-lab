from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter, NullFormatter

from vollab import chains, essvi, rates, ssvi, surface, svi

BLUE, ORANGE, BAND, GRID, INK = "#2a78d6", "#eb6834", "#d9d8d3", "#e3e2de", "#52514e"
docs = Path(__file__).resolve().parent.parent / "docs" / "img"

chain = chains.fetch_cboe("SPY")
curve = rates.bill_curve(chain.time.date())
smiles = sorted(surface.surface(chain, rate=curve, american=True), key=lambda s: s.T)
fits = [svi.fit_smile(s, no_butterfly=True) for s in smiles]
flat = ssvi.fit(smiles, fits)
ext = essvi.fit(smiles, fits)
stamp = chain.time.strftime("%Y-%m-%d %H:%M UTC")


k_check = np.linspace(-6, 6, 6001)
T_check = np.linspace(0.002, 3.0, 1500)
g_min = min(ext.slice(t).g(k_check).min() for t in T_check)
dw_min = np.diff(ext.w(k_check[None, :], T_check[:, None]), axis=0).min()
print(f"spot {chain.spot}, {len(smiles)} expiries, quotes at {stamp}")
print(f"SSVI rho={flat.rho:.4f} eta={flat.eta:.4f} gamma={flat.gamma:.4f}")
print(f"eSSVI min g on [-6, 6] x [0.002, 3]: {g_min:.3e}, min dw between T steps: {dw_min:.3e}")
print("expiry        T      rho     phi    rmse_ssvi rmse_essvi")
rows = []
for s, r, th, ps in zip(smiles, ext.rho, ext.theta, ext.psi, strict=True):
    a, b = essvi.weighted_rmse(s, flat.w), essvi.weighted_rmse(s, ext.w)
    rows.append((a, b))
    print(
        f"{str(s.expiry)[:10]}  {s.T:.3f}  {r:+.3f}  {ps / th:6.2f}  {100 * a:9.2f} {100 * b:10.2f}"
    )
rmse = 100 * np.array(rows)
print(
    f"median weighted vol RMSE: SSVI {np.median(rmse[:, 0]):.2f}, eSSVI {np.median(rmse[:, 1]):.2f}"
)
print(f"eSSVI better on {np.sum(rmse[:, 1] < rmse[:, 0])} of {len(smiles)} expiries")

fig = plt.figure(figsize=(12, 7.5), dpi=150)
grid = fig.add_gridspec(2, 3)
top = [fig.add_subplot(grid[0, i]) for i in range(3)]
bottom = [fig.add_subplot(grid[1, i]) for i in range(3)]

T = ext.T
ax = top[0]
ax.axhline(flat.rho, color=ORANGE, ls="--", lw=1.4, label="SSVI")
ax.plot(T, ext.rho, "o-", color=BLUE, lw=1.6, ms=4, label="eSSVI")
ax.set_xscale("log")
ax.set_xlabel("years to expiry")
ax.set_ylabel("rho")
ax.set_title("correlation by expiry", loc="left", fontsize=10)
ax.legend(frameon=False, loc="upper right", fontsize=9)

ax = top[1]
th = np.geomspace(ext.theta[0], ext.theta[-1], 200)
ax.plot(th, flat.phi(th), "--", color=ORANGE, lw=1.4, label="SSVI power law")
ax.plot(ext.theta, ext.psi / ext.theta, "o-", color=BLUE, lw=1.6, ms=4, label="eSSVI")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("ATM total variance theta")
ax.set_ylabel("phi = psi / theta")
ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_yticks([5, 10, 20, 50])
ax.set_title("ATM curvature", loc="left", fontsize=10)
ax.legend(frameon=False, loc="upper right", fontsize=9)

ax = top[2]
ax.plot(T, rmse[:, 0], "o-", color=ORANGE, lw=1.4, ms=4, label="SSVI")
ax.plot(T, rmse[:, 1], "o-", color=BLUE, lw=1.6, ms=4, label="eSSVI")
ax.set_xscale("log")
ax.set_ylim(bottom=0)
ax.set_xlabel("years to expiry")
ax.set_ylabel("vol points")
ax.set_title("spread-weighted vol RMSE", loc="left", fontsize=10)
ax.legend(frameon=False, loc="upper right", fontsize=9)

for ax, d in zip(bottom, (30, 85, 330), strict=True):
    s = min(smiles, key=lambda s: abs(s.T * 365 - d))
    lo = max(s.k.min(), -1.2 * np.sqrt(s.T) - 0.15)
    keep = s.k >= lo
    k = np.linspace(lo, s.k.max(), 400)
    bid = 100 * np.nan_to_num(s.iv_bid[keep])
    ax.fill_between(s.k[keep], bid, 100 * s.iv_ask[keep], color=BAND, lw=0, label="bid/ask")
    ax.plot(s.k[keep], 100 * s.iv[keep], ".", color=INK, ms=2, label="mid")
    ax.plot(k, 100 * np.sqrt(flat.w(k, s.T) / s.T), "--", color=ORANGE, lw=1.4, label="SSVI")
    ax.plot(k, 100 * np.sqrt(ext.w(k, s.T) / s.T), color=BLUE, lw=1.6, label="eSSVI")
    ax.set_title(f"{str(s.expiry)[:10]} ({round(s.T * 365)}d)", loc="left", fontsize=10)
    ax.set_ylim(0.9 * 100 * np.nanmin(s.iv[keep]), 1.05 * 100 * np.nanmax(s.iv_ask[keep]))
    ax.set_xlabel("ln(K / F)")
bottom[0].set_ylabel("implied vol (%)")
bottom[0].legend(frameon=False, loc="upper right", fontsize=9)

for ax in top + bottom:
    ax.grid(True, color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
fig.suptitle(f"SPY: SSVI against eSSVI ({stamp})", x=0.01, ha="left", fontsize=11, color=INK)
fig.tight_layout()
fig.savefig(docs / "spy_essvi.png")
print("wrote docs/img/spy_essvi.png")
