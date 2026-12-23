from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ndtr

from vollab import chains, rates, surface, svi
from vollab import vannavolga as vv

BLUE, ORANGE, PURPLE, BAND, GRID, INK = (
    "#2a78d6",
    "#eb6834",
    "#7d5ba6",
    "#d9d8d3",
    "#e3e2de",
    "#52514e",
)
docs = Path(__file__).resolve().parent.parent / "docs" / "img"

chain = chains.fetch_cboe("SPY")
curve = rates.bill_curve(chain.time.date())
smiles = surface.surface(chain, rate=curve, american=True)
stamp = chain.time.strftime("%Y-%m-%d %H:%M UTC")


def call_delta(s):
    sd = s.iv * np.sqrt(s.T)
    return ndtr(-s.k / sd + 0.5 * sd)


def rmse(a, b):
    return 100 * np.sqrt(np.nanmean((a - b) ** 2))


print(f"spot {chain.spot}, quotes at {stamp}")
print("pillars at the quotes nearest 25 delta put, ATM forward and 25 delta call")
print("days  K1     K2     K3      vv_in  vv2_in  vv_10_90  vv2_10_90  svi_10_90  vv_nan")
targets = [14, 30, 60, 120]
picked = []
for d in targets:
    i = min(range(len(smiles)), key=lambda i: abs(smiles[i].T * 365 - d))
    if i not in picked:
        picked.append(i)

fig, axes = plt.subplots(1, len(picked), figsize=(4 * len(picked), 4.2), dpi=150)
for ax, i in zip(axes, picked, strict=True):
    s = smiles[i]
    cd = call_delta(s)
    idx = [int(np.argmin(np.abs(cd - x))) for x in (0.75, 0.5, 0.25)]
    pillars, vols = s.K[idx], s.iv[idx]
    exact = vv.implied(s.F, s.K, s.T, pillars, vols)
    second = vv.second_order(s.F, s.K, s.T, pillars, vols)
    fit = svi.fit_smile(s, no_butterfly=True)
    sv = np.sqrt(fit.w(s.k) / s.T)
    inside = (s.K >= pillars[0]) & (s.K <= pillars[2])
    band = (cd >= 0.1) & (cd <= 0.9)
    print(
        f"{round(s.T * 365):4d}  {pillars[0]:5.0f}  {pillars[1]:5.0f}  {pillars[2]:5.0f}  "
        f"{rmse(exact[inside], s.iv[inside]):6.2f}  {rmse(second[inside], s.iv[inside]):6.2f}  "
        f"{rmse(exact[band], s.iv[band]):8.2f}  {rmse(second[band], s.iv[band]):9.2f}  "
        f"{rmse(sv[band], s.iv[band]):9.2f}  {np.isnan(exact[band]).sum():6d}"
    )

    keep = (cd >= 0.03) & (cd <= 0.97)
    k = s.k[keep]
    ax.fill_between(
        k,
        100 * np.nan_to_num(s.iv_bid[keep]),
        100 * s.iv_ask[keep],
        color=BAND,
        lw=0,
        label="bid/ask",
    )
    ax.plot(k, 100 * exact[keep], color=PURPLE, lw=1.6, label="vanna-volga")
    ax.plot(k, 100 * second[keep], "--", color=ORANGE, lw=1.3, label="second-order approx")
    ax.plot(k, 100 * sv[keep], ":", color=BLUE, lw=1.3, label="SVI")
    ax.plot(np.log(pillars / s.F), 100 * vols, "o", color=INK, ms=4, label="pillars")
    low = np.nanmin(np.concatenate([s.iv[keep], exact[keep], second[keep]]))
    ax.set_ylim(0.95 * 100 * low, 1.05 * 100 * np.nanmax(s.iv_ask[keep]))
    ax.set_title(f"{str(s.expiry)[:10]} ({round(s.T * 365)}d)", loc="left", fontsize=10)
    ax.set_xlabel("ln(K / F)")
    ax.grid(True, color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
axes[0].set_ylabel("implied vol (%)")
axes[0].legend(frameon=False, fontsize=8, loc="upper right")
fig.suptitle(
    f"SPY smiles from three quotes with vanna-volga ({stamp}), 3 to 97 delta",
    x=0.01,
    ha="left",
    fontsize=11,
    color=INK,
)
fig.tight_layout()
fig.savefig(docs / "spy_vannavolga.png")
print("wrote docs/img/spy_vannavolga.png")
