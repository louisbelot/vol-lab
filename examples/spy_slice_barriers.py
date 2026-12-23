import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ndtr

from vollab import chains, essvi, localvol, rates, slices, surface, svi
from vollab import double_barrier as db
from vollab.iv import implied_vol

ESSVI, SLICES, BS, INK, GRID, BAND = (
    "#eb6834",
    "#2a78d6",
    "#52514e",
    "#52514e",
    "#e3e2de",
    "#c9c8c2",
)
docs = Path(__file__).resolve().parent.parent / "docs" / "img"

chain = chains.load_snapshot(chains.snapshots("SPY")[-1])
curve = rates.bill_curve(chain.time.date(), max_age=np.inf)
smiles = sorted(surface.surface(chain, rate=curve, american=True), key=lambda s: s.T)
smiles = [s for s in smiles if s.T < 0.5]
stamp = chain.time.strftime("%Y-%m-%d %H:%M UTC")
S = chain.spot

t0 = time.perf_counter()
ext = essvi.fit(smiles, [svi.fit_smile(s, no_butterfly=True) for s in smiles])
t1 = time.perf_counter()
sl = slices.fit(smiles)
t2 = time.perf_counter()
grid = np.linspace(-3.0, 3.0, 1201)
print(f"spot {S}, {len(smiles)} expiries under six months, quotes at {stamp}")
print(f"eSSVI fit {t1 - t0:.1f}s, calendar-ordered SVI slices {t2 - t1:.1f}s")
gap = slices.calendar_gap(sl.slices, grid)
print(f"smallest gap between consecutive slices on |k| <= 3: {gap:.2e}")


def vol_rmse(s, w):
    ok = surface.delta_band(s, (0.05, 0.95))
    wt = surface.vol_weights(s)[ok]
    err = np.sqrt(w(s.k[ok]) / s.T) - s.iv[ok]
    return 100 * np.sqrt(np.sum(wt * err**2) / wt.sum())


def inside(s, w):
    ok = surface.delta_band(s, (0.05, 0.95))
    v = np.sqrt(w(s.k[ok]) / s.T)
    return np.mean((v >= np.nan_to_num(s.iv_bid[ok])) & (v <= s.iv_ask[ok]))


print("\nvol RMSE (points) and share inside bid/ask, 5 to 95 delta")
print("days   eSSVI  inside   slices  inside")
for s, p in zip(smiles, sl.slices, strict=True):
    e = vol_rmse(s, lambda k, s=s: ext.w(k, s.T)), inside(s, lambda k, s=s: ext.w(k, s.T))
    f = vol_rmse(s, p.w), inside(s, p.w)
    print(f"{s.T * 365:4.0f}  {e[0]:6.2f}  {e[1]:6.0%}  {f[0]:7.2f}  {f[1]:6.0%}")


def carry(s):
    r = -np.log(s.D) / s.T
    return r, r - np.log(s.F / S) / s.T


def monitoring(s):
    return int(np.busday_count(chain.time.date(), np.datetime64(s.expiry, "D")))


ref = min(smiles, key=lambda s: abs(s.T * 365 - 30))
r, q = carry(ref)
T = ref.T
sd = ref.iv * np.sqrt(T)
cd = ndtr(-ref.k / sd + 0.5 * sd)
idx = [int(np.argmin(np.abs(cd - x))) for x in (0.9, 0.75, 0.5, 0.25)]
lv = {
    "eSSVI": localvol.spot_vol(ext.w, S, r, q),
    "slices": sl.spot_vol(S, r, q),
}
print(f"\nvanillas on {str(ref.expiry)[:10]} ({T * 365:.0f}d) through the local vol PDE (vol %)")
print("   K   delta  market   eSSVI  slices")
for i, d in zip(idx, (0.9, 0.75, 0.5, 0.25), strict=True):
    K = ref.K[i]
    kind = "put" if K < S else "call"
    row = [ref.iv[i]]
    for f in lv.values():
        p = db.pde(S, K, S / 20, 20 * S, T, r, f, q, kind, nx=1600, nt=400).price
        row.append(float(implied_vol(p, S, K, T, r, q, kind)))
    print(f"{K:5.0f}  {d:5.2f}  " + "  ".join(f"{100 * v:6.2f}" for v in row))

picked = []
for d in (9, 20, 30, 47, 69, 104):
    s = min(smiles, key=lambda s: abs(s.T * 365 - d))
    if s not in picked:
        picked.append(s)


def prices(s, L, U):
    r, q = carry(s)
    n = monitoring(s)
    atm = float(np.interp(0.0, s.k, s.iv))
    out = {"BS at ATM vol": db.no_touch(S, *db.bgk(L, U, atm, s.T / n), s.T, r, atm, q)}
    for name, f in (("eSSVI", localvol.spot_vol(ext.w, S, r, q)), ("slices", sl.spot_vol(S, r, q))):
        out[name] = db.pde(S, None, L, U, s.T, r, f, q, n_mon=n, nx=800, nt=24 * n).price
    return {k: v / s.D for k, v in out.items()}


studies = {
    "double no-touch, S(1 -/+ 5%)": (0.95, 1.05),
    "down one-touch at 0.95 S": (0.95, 50.0),
}
results = {}
for title, (lo, hi) in studies.items():
    print(f"\n{title}, daily fixings, undiscounted probability")
    print("days  fixings  BS at ATM vol   eSSVI  slices")
    rows = []
    for s in picked:
        p = prices(s, lo * S, hi * S)
        if hi > 2:
            p = {k: 1.0 - v for k, v in p.items()}
        rows.append(p)
        vals = "  ".join(f"{v:6.4f}" for v in p.values())
        print(f"{s.T * 365:4.0f}  {monitoring(s):7d}  {vals}")
    results[title] = rows

fig, axes = plt.subplots(2, 2, figsize=(11, 8), dpi=150)
ax = axes[0, 0]
keep = surface.delta_band(ref, (0.03, 0.97))
k = np.linspace(ref.k[keep].min(), ref.k[keep].max(), 200)
ax.fill_between(
    ref.k[keep],
    100 * np.nan_to_num(ref.iv_bid[keep]),
    100 * ref.iv_ask[keep],
    color=BAND,
    lw=0,
    label="bid/ask",
)
ax.plot(k, 100 * np.sqrt(ext.w(k, T) / T), color=ESSVI, lw=1.5, label="eSSVI")
j = [s.T for s in smiles].index(T)
ax.plot(k, 100 * np.sqrt(sl.slices[j].w(k) / T), color=SLICES, lw=1.5, label="SVI slice")
ax.plot(ref.k[keep], 100 * ref.iv[keep], ".", color=INK, ms=2, label="mid")
ax.set_xlabel("ln(K / F)")
ax.set_ylabel("implied vol (%)")
ax.set_title(f"{str(ref.expiry)[:10]} ({T * 365:.0f}d) smile", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8)

ax = axes[0, 1]
k = np.linspace(-0.2, 0.08, 200)
for t, style in ((0.5 * T, "--"), (T, "-")):
    ax.plot(
        k,
        100 * np.sqrt(localvol.local_variance(ext.w, k, t)),
        style,
        color=ESSVI,
        lw=1.4,
        label=f"eSSVI, {t * 365:.0f}d",
    )
    ax.plot(
        k,
        100 * np.sqrt(sl.local_variance(k, t)),
        style,
        color=SLICES,
        lw=1.4,
        label=f"slices, {t * 365:.0f}d",
    )
ax.set_xlabel("ln(S / F)")
ax.set_ylabel("local vol (%)")
ax.set_title("local volatility", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8)

days = np.array([s.T * 365 for s in picked])
for ax, (title, rows) in zip(axes[1], results.items(), strict=True):
    for name, color, marker in (
        ("BS at ATM vol", BS, "s"),
        ("eSSVI", ESSVI, "o"),
        ("slices", SLICES, "D"),
    ):
        ax.plot(days, [p[name] for p in rows], marker + "-", color=color, ms=4, lw=1.3, label=name)
    ax.set_xlabel("days to expiry")
    ax.set_ylabel("probability")
    ax.set_title(title, loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
for ax in axes.flat:
    ax.grid(True, color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
fig.suptitle(
    f"SPY ({stamp}): local vol from calendar-ordered SVI slices against eSSVI",
    x=0.01,
    ha="left",
    fontsize=11,
    color=INK,
)
fig.tight_layout()
fig.savefig(docs / "spy_slice_barriers.png")
print("wrote docs/img/spy_slice_barriers.png")
