import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ndtr

from vollab import bs, calib, chains, essvi, heston, heston_mc, localvol, rates, surface, svi
from vollab import double_barrier as db
from vollab import vannavolga as vv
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

chain = chains.fetch_cboe("SPY")
curve = rates.bill_curve(chain.time.date())
smiles = sorted(surface.surface(chain, rate=curve, american=True), key=lambda s: s.T)
stamp = chain.time.strftime("%Y-%m-%d %H:%M UTC")
s = min(smiles, key=lambda s: abs(s.T * 365 - 30))
S, T = chain.spot, s.T
r = -np.log(s.D) / T
q = r - np.log(s.F / S) / T
n_mon = int(np.busday_count(chain.time.date(), np.datetime64(s.expiry, "D")))
dt = T / n_mon

sd = s.iv * np.sqrt(T)
cd = ndtr(-s.k / sd + 0.5 * sd)
idx = [int(np.argmin(np.abs(cd - x))) for x in (0.75, 0.5, 0.25)]
pillars, vols = s.K[idx], s.iv[idx]
atm = vols[1]

print(f"spot {S}, quotes at {stamp}")
print(f"expiry {str(s.expiry)[:10]}, T={T:.4f}, {n_mon} daily fixings, r={r:.4f}, q={q:.4f}")
print(
    "pillars " + ", ".join(f"{K:.0f} at {100 * v:.2f}%" for K, v in zip(pillars, vols, strict=True))
)

t0 = time.perf_counter()
short = [x for x in smiles if x.T < 0.5]
surf = essvi.fit(short, [svi.fit_smile(x, no_butterfly=True) for x in short])
lv = localvol.spot_vol(surf.w, S, r, q)
h = heston.calibrate([s], delta=(0.05, 0.95))
print(f"eSSVI and one-expiry Heston fitted in {time.perf_counter() - t0:.1f}s")
print(f"heston v0={h.v0:.4f} kappa={h.kappa:.2f} theta={h.theta:.4f} xi={h.xi:.2f} rho={h.rho:.2f}")


def iv_of(price, K):
    return float(implied_vol(price, S, K, T, r, q, "put" if K < S else "call"))


print("vanilla check at the pillars (vol %): market, eSSVI, local vol PDE, Heston")
hv = calib.model_vols(h, s.F, pillars, T)
ev = np.sqrt(surf.w(np.log(pillars / s.F), T) / T)
for K, v, evol, hvol in zip(pillars, vols, ev, hv, strict=True):
    kind = "put" if K < S else "call"
    p = db.pde(S, K, S / 5, 5 * S, T, r, lv, q, kind, nx=1200, nt=600).price
    row = [v, evol, iv_of(p, K), hvol]
    print(f"  {K:5.0f}  " + "  ".join(f"{100 * x:6.2f}" for x in row))

N_PATHS, CHUNK, SUB = 400_000, 25_000, 4
t_grid = np.arange(n_mon * SUB + 1) * T / (n_mon * SUB)


def heston_payoffs(L, U, K):
    tot = np.zeros(2)
    for c in range(N_PATHS // CHUNK):
        Fp, _ = heston_mc.paths(h, s.F, T, n_mon * SUB, CHUNK, antithetic=True, seed=100 + c)
        spot = Fp * np.exp(-(r - q) * (T - t_grid))[:, None]
        fix = spot[SUB::SUB]
        alive = ((fix > L) & (fix < U)).all(axis=0)
        y = np.exp(-r * T) * (alive if K is None else alive * np.maximum(Fp[-1] - K, 0.0))
        tot += y.sum(), (y * y).sum()
    m = tot[0] / N_PATHS
    return m, np.sqrt(tot[1] / N_PATHS - m * m) / np.sqrt(N_PATHS)


def models(L, U, K):
    def fn(x, v):
        Ls, Us = db.bgk(L, U, v, dt)
        if K is None:
            return db.no_touch(x, Ls, Us, T, r, v, q)
        return db.price(x, K, Ls, Us, T, r, v, q)

    survival = np.exp(r * T) * db.no_touch(S, *db.bgk(L, U, atm, dt), T, r, atm, q)
    lv_price = db.pde(S, K, L, U, T, r, lv, q, n_mon=n_mon, nx=800, nt=24 * n_mon).price
    hm, hse = heston_payoffs(L, U, K)
    return dict(
        bs=fn(S, atm),
        vv=vv.exotic(fn, S, T, r, q, pillars, vols),
        vvp=vv.exotic(fn, S, T, r, q, pillars, vols, survival),
        lv=lv_price,
        heston=hm,
        se=hse,
    )


bgk_dnt = db.no_touch(S, *db.bgk(0.95 * S, 1.05 * S, atm, dt), T, r, atm, q)
pde_dnt = db.pde(S, None, 0.95 * S, 1.05 * S, T, r, atm, q, n_mon=n_mon, nt=24 * n_mon).price
print(f"BGK check, 5% DNT at the ATM vol: shifted series {bgk_dnt:.5f}, discrete PDE {pde_dnt:.5f}")

widths = np.array([0.04, 0.05, 0.06, 0.07, 0.08, 0.10, 0.12])
ups = np.array([0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10])
keys = ["bs", "vv", "vvp", "lv", "heston"]
dnt, uoc = [], []
print("double no-touch paying 1, band S(1 -/+ w)")
print("   w     BS     VV   VV*p     LV  Heston (se)")
for w in widths:
    m = models(S * (1 - w), S * (1 + w), None)
    dnt.append(m)
    print(f"{w:4.0%}  " + "  ".join(f"{m[k]:.4f}" for k in keys) + f" ({m['se']:.4f})")
print("up-and-out call, K = S, barrier S(1 + w)")
for w in ups:
    m = models(S / 5, S * (1 + w), S)
    uoc.append(m)
    print(f"{w:4.0%}  " + "  ".join(f"{m[k]:.4f}" for k in keys) + f" ({m['se']:.4f})")
iv_spot = float(np.interp(np.log(S / s.F), s.k, s.iv))
vanilla = float(bs.price(S, S, T, r, iv_spot, q))
print(f"vanilla call at K = S on the market smile ({100 * iv_spot:.2f}%): {vanilla:.4f}")

label = {
    "bs": "Black-Scholes, ATM vol",
    "vv": "vanna-volga",
    "vvp": "vanna-volga x survival",
    "lv": "local vol (eSSVI)",
    "heston": "Heston (this expiry)",
}
color = {"bs": INK, "vv": PURPLE, "vvp": ORANGE, "lv": BLUE, "heston": GREEN}
style = {"bs": ":", "vv": "--", "vvp": "-", "lv": "-", "heston": "-"}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=150)
for ax, xs, rows, title in (
    (axes[0], widths, dnt, "double no-touch, band S(1 -/+ w)"),
    (axes[1], ups, uoc, "up-and-out ATM call, barrier S(1 + w)"),
):
    for k in keys:
        y = np.array([m[k] for m in rows])
        ax.plot(100 * xs, y, style[k], color=color[k], lw=1.6, marker="o", ms=3, label=label[k])
    if rows is uoc:
        ax.axhline(vanilla, color=INK, lw=0.9, alpha=0.6)
        ax.annotate(
            "vanilla call",
            (100 * xs[0], vanilla),
            xytext=(0, 4),
            textcoords="offset points",
            fontsize=8,
            color=INK,
        )
    ax.set_title(title, loc="left", fontsize=10)
    ax.set_xlabel("w (%)")
    ax.grid(True, color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
axes[0].set_ylabel("price")
axes[0].legend(frameon=False, fontsize=8, loc="upper left")
fig.suptitle(
    f"SPY {round(T * 365)}-day barriers with daily fixings, {stamp}",
    x=0.01,
    ha="left",
    fontsize=11,
    color=INK,
)
fig.tight_layout()
fig.savefig(docs / "spy_barriers.png")
print("wrote docs/img/spy_barriers.png")
