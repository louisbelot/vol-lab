from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vollab import american, chains, iv, rates, ssvi, surface, svi

BLUE, ORANGE, BAND, GRID, INK = "#2a78d6", "#eb6834", "#d9d8d3", "#e3e2de", "#52514e"
docs = Path(__file__).resolve().parent.parent / "docs" / "img"

chain = chains.fetch_cboe("SPY")
curve = rates.bill_curve(chain.time.date())
smiles = surface.surface(chain, rate=curve, american=True)
plain = [svi.fit_smile(s) for s in smiles]
fits = [svi.fit_smile(s, no_butterfly=True) for s in smiles]
surf = ssvi.fit(smiles, fits)
stamp = chain.time.strftime("%Y-%m-%d %H:%M UTC")


def gaps(e, T):
    c = chain.select(chain.expiry == e)
    c = c.select((c.bid > 0) & (c.ask > c.bid) & ((c.ask - c.bid) < 0.5 * c.mid))
    calls, puts = c.select(c.is_call), c.select(~c.is_call)
    K, ic, ip = np.intersect1d(calls.strike, puts.strike, return_indices=True)
    cm, pm = calls.mid[ic], puts.mid[ip]
    r = float(curve(T))
    F_eu = surface.parity_forward(K, cm, pm, np.exp(-r * T))
    F_am = surface.american_forward(chain.spot, K, cm, pm, T, r)
    near = np.abs(np.log(K / F_eu)) < 0.15 * np.sqrt(T) + 0.03
    K, cm, pm = K[near], cm[near], pm[near]

    def gap(c, p, F):
        return iv.implied_vol(c, F, K, T, r, r, "call") - iv.implied_vol(p, F, K, T, r, r, "put")

    q = r - np.log(F_am / chain.spot) / T
    ce, _ = american.european_equivalent(cm, chain.spot, K, T, r, q, "call")
    pe, _ = american.european_equivalent(pm, chain.spot, K, T, r, q, "put")
    return np.nanmean(np.abs(gap(cm, pm, F_eu))), np.nanmean(np.abs(gap(ce, pe, F_am))), q


k_check = np.linspace(-8, 8, 160001)
print(f"spot {chain.spot}, {len(smiles)} expiries, quotes at {stamp}")
print(f"SSVI rho={surf.rho:.4f} eta={surf.eta:.4f} gamma={surf.gamma:.4f}")
print("expiry        T     gap_eu  gap_am  q        svi_rmse inside  g<0  ssvi_atm")
rows = []
for s, p0, p in zip(smiles, plain, fits, strict=True):
    g_eu, g_am, q = gaps(s.expiry, s.T)
    vol = np.sqrt(p.w(s.k) / s.T)
    rmse = np.sqrt(np.mean((vol - s.iv) ** 2))
    near = np.abs(s.k) < 0.3 * np.sqrt(s.T) + 0.05
    atm = np.sqrt(np.mean((np.sqrt(surf.w(s.k, s.T) / s.T) - s.iv)[near] ** 2))
    rows.append((s.T, g_eu, g_am))
    print(
        f"{str(s.expiry)[:10]}  {s.T:.3f}  {100 * g_eu:6.2f}  {100 * g_am:6.2f}  {q:+.4f}  "
        f"{100 * rmse:8.2f} {svi.inside_spread(s, p).mean():6.2f}  "
        f"{'yes' if p0.g(k_check).min() < 0 else 'no':>4}  {100 * atm:8.2f}"
    )
print(f"min g over all constrained fits: {min(p.g(k_check).min() for p in fits):.2e}")

T, g_eu, g_am = np.array(rows).T
fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
ax.plot(T, 100 * g_eu, "o-", color=ORANGE, lw=2, ms=5, label="quotes treated as European")
ax.plot(T, 100 * g_am, "o-", color=BLUE, lw=2, ms=5, label="de-Americanized")
ax.set_xlabel("years to expiry")
ax.set_ylabel("mean |call vol - put vol| (vol points)")
ax.set_title(f"SPY call/put implied-vol gap at the same strike, {stamp}", loc="left", fontsize=11)
ax.set_ylim(bottom=0)
ax.grid(True, color=GRID, lw=0.6)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.legend(frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(docs / "deamerican.png")

targets = [7, 30, 90, 240, 600, 820]
picked = []
for d in targets:
    i = min(range(len(smiles)), key=lambda i: abs(smiles[i].T * 365 - d))
    if i not in picked:
        picked.append(i)

fig, axes = plt.subplots(2, 3, figsize=(12, 7), dpi=150)
for ax, i in zip(axes.flat, picked, strict=False):
    s, p = smiles[i], fits[i]
    lo = max(s.k.min(), -1.2 * np.sqrt(s.T) - 0.15)
    keep = s.k >= lo
    k = np.linspace(lo, s.k.max(), 400)
    ax.fill_between(
        s.k[keep],
        100 * np.nan_to_num(s.iv_bid[keep]),
        100 * s.iv_ask[keep],
        color=BAND,
        lw=0,
        label="bid/ask",
    )
    ax.plot(k, 100 * np.sqrt(p.w(k) / s.T), color=BLUE, lw=1.6, label="SVI per expiry")
    ax.plot(k, 100 * np.sqrt(surf.w(k, s.T) / s.T), "--", color=ORANGE, lw=1.4, label="SSVI")
    ax.set_title(f"{str(s.expiry)[:10]} ({round(s.T * 365)}d)", loc="left", fontsize=10)
    top = 100 * np.nanmax(s.iv_ask[keep])
    ax.set_ylim(0.9 * 100 * np.nanmin(s.iv[keep]), 1.05 * top)
    ax.grid(True, color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
for ax in axes[1]:
    ax.set_xlabel("ln(K / F)")
for ax in axes[:, 0]:
    ax.set_ylabel("implied vol (%)")
axes[0, 0].legend(frameon=False, loc="upper right", fontsize=9)
fig.suptitle(
    f"SPY smiles, de-Americanized, with butterfly-free SVI and SSVI fits ({stamp})",
    x=0.01,
    ha="left",
    fontsize=11,
    color=INK,
)
fig.tight_layout()
fig.savefig(docs / "spy_svi.png")
print("wrote docs/img/deamerican.png and docs/img/spy_svi.png")
