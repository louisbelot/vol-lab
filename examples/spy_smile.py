"""SPY implied-vol smiles from the latest CBOE snapshot. Writes docs/spy_smile.png.

Downloads into data/ (gitignored) unless a snapshot under 15 minutes old is cached.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vollab import chains, rates, surface

chain = chains.fetch_cboe("SPY")
curve = rates.bill_curve(chain.time.date())
smiles = surface.surface(chain, rate=curve)

targets = [7, 30, 90, 180, 365, 730]  # days
picked = []
for d in targets:
    s = min(smiles, key=lambda s: abs(s.T * 365 - d))
    if all(s is not p for p in picked):
        picked.append(s)

# one hue, light to dark with maturity
colors = ["#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
for s, color in zip(picked, colors, strict=False):
    keep = (s.k > -0.45) & (s.k < 0.2)
    label = f"{str(s.expiry)[:10]} ({round(s.T * 365)}d)"
    ax.plot(s.k[keep], 100 * s.iv[keep], color=color, lw=1.6, label=label)

ax.axvline(0.0, color="#b4b2a9", lw=0.8)
ax.set_xlabel("log-moneyness ln(K / F)")
ax.set_ylabel("implied vol (%)")
stamp = chain.time.strftime("%Y-%m-%d %H:%M UTC")
ax.set_title(f"SPY smiles from OTM mids, CBOE delayed quotes {stamp}", loc="left", fontsize=11)
ax.grid(True, color="#e3e2de", lw=0.6)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.legend(frameon=False, title="expiry", alignment="left")
fig.tight_layout()

out = Path(__file__).resolve().parent.parent / "docs" / "spy_smile.png"
fig.savefig(out)
print(f"wrote {out}")
print(f"spot {chain.spot}, {len(chain)} quotes, {len(smiles)} expiries over 7 days")
for s in picked:
    atm = np.argmin(np.abs(s.k))
    print(f"{str(s.expiry)[:10]}  T={s.T:.3f}  F={s.F:.2f}  r={curve(s.T):.4f}", end="  ")
    print(f"atm iv={s.iv[atm]:.4f}")
