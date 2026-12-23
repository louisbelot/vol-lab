import time
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vollab import double_barrier as db
from vollab import heston_mc, lsv
from vollab.heston import Heston
from vollab.iv import implied_vol

BLUE, ORANGE, PURPLE, GREEN, RED, GRID, INK = (
    "#2a78d6",
    "#eb6834",
    "#7d5ba6",
    "#3a9a5b",
    "#c0392b",
    "#e3e2de",
    "#52514e",
)
docs = Path(__file__).resolve().parent.parent / "docs" / "img"

HES = Heston(0.04, 1.5, 0.04, 0.8, -0.7)
T, N_FIX, SUB = 1.0, 252, 4
N_CAL, N_PATHS, CHUNK = 200_000, 400_000, 100_000
ETAS = (0.0, 0.25, 0.5, 0.75, 1.0)
LOW, UP = 0.85, 1.15
FWD_K = np.linspace(0.8, 1.2, 17)
T1 = 0.5
i1 = round(T1 * N_FIX)
times = lsv.time_grid(T, N_FIX * SUB)


def lv(t, k):
    return HES.local_variance(k, t)


def payoffs(F):
    fix = F[1:]
    out = {
        "uoc": (fix < 1.2).all(axis=0) * np.maximum(F[-1] - 1.0, 0.0),
        "dop": (fix > 0.8).all(axis=0) * np.maximum(1.0 - F[-1], 0.0),
        "dnt": ((fix > LOW) & (fix < UP)).all(axis=0).astype(float),
        "ot": (fix <= LOW).any(axis=0).astype(float),
    }
    for K in FWD_K:
        out[f"fwd{K:.3f}"] = np.maximum(F[-1] / F[i1] - K, 0.0)
    return out


def estimate(sample):
    tot, ST = {}, []
    for c in range(N_PATHS // CHUNK):
        F = sample(c)
        ST.append(F[-1])
        for key, y in payoffs(F).items():
            s = tot.setdefault(key, np.zeros(2))
            s += y.sum(), (y * y).sum()
    out = {}
    for key, (s1, s2) in tot.items():
        m = s1 / N_PATHS
        out[key] = (m, np.sqrt(s2 / N_PATHS - m * m) / np.sqrt(N_PATHS))
    return out, np.concatenate(ST)


def vanilla_vol(ST, k):
    K, kind = np.exp(k), "put" if k < 0 else "call"
    pay = np.maximum(K - ST, 0.0) if k < 0 else np.maximum(ST - K, 0.0)
    beta = np.cov(pay, ST)[0, 1] / ST.var()
    return implied_vol(pay.mean() - beta * (ST.mean() - 1.0), 1.0, K, T, 0.0, 0.0, kind)


def fwd_vols(est):
    tau = T - T1
    return np.array(
        [implied_vol(est[f"fwd{K:.3f}"][0], 1.0, K, tau, 0.0, 0.0, "call") for K in FWD_K]
    )


results, terminal = {}, {}
for eta in ETAS:
    h = replace(HES, xi=eta * HES.xi)
    t0 = time.perf_counter()
    lev = lsv.calibrate(h, lv, times, N_CAL, seed=1)
    t1 = time.perf_counter()
    results[eta], terminal[eta] = estimate(
        lambda c, h=h, lev=lev: np.exp(lsv.paths(h, lev, CHUNK, every=SUB, seed=10 + c))
    )
    print(f"eta {eta:.2f}: calibrated in {t1 - t0:.1f}s, priced in {time.perf_counter() - t1:.1f}s")


def heston_sample(c):
    F, _ = heston_mc.paths(HES, 1.0, T, N_FIX * 2, CHUNK, seed=100 + c)
    return F[::2]


pure, _ = estimate(heston_sample)


def sigma(S, t):
    t = max(t, 1e-4)
    sd = np.sqrt(HES.cumulants(t)[1])
    return np.sqrt(HES.local_variance(np.clip(np.log(S), -6.0 * sd, 6.0 * sd), t))


grid = dict(n_mon=N_FIX, nx=1600, nt=8 * N_FIX)
pde = {
    "uoc": db.pde(1.0, 1.0, 0.2, 1.2, T, 0.0, sigma, 0.0, "call", **grid),
    "dop": db.pde(1.0, 1.0, 0.8, 4.0, T, 0.0, sigma, 0.0, "put", **grid),
    "dnt": db.pde(1.0, None, LOW, UP, T, 0.0, sigma, 0.0, **grid),
    "ot": db.pde(1.0, None, LOW, 4.0, T, 0.0, sigma, 0.0, **grid),
}
pde = {k: (1.0 - p.price if k == "ot" else p.price) for k, p in pde.items()}

print("vanilla check at T = 1, implied vol error against the Heston surface (vol points)")
for eta in ETAS:
    row = []
    for k in (-0.3, 0.0, 0.2):
        kind = "put" if k < 0 else "call"
        target = implied_vol(
            HES.price(1.0, np.exp(k), T, kind=kind).item(), 1.0, np.exp(k), T, 0.0, 0.0, kind
        )
        row.append(f"{100 * (vanilla_vol(terminal[eta], k) - target):+.2f}")
    print(f"  eta {eta:.2f}: " + "  ".join(row))

names = {
    "uoc": "up-and-out call K=1, U=1.2",
    "dop": "down-and-out put K=1, L=0.8",
    "dnt": f"double no-touch {LOW}/{UP}",
    "ot": f"one-touch {LOW}",
}
print("barrier prices with daily fixings (se)")
print(
    "  product                        "
    + "  ".join(f"eta={e:.2f}" for e in ETAS)
    + "   Heston   LV PDE"
)
for key, name in names.items():
    cells = [f"{results[e][key][0]:.4f}" for e in ETAS]
    print(
        f"  {name:30s} "
        + "  ".join(f"{c:>8s}" for c in cells)
        + f"   {pure[key][0]:.4f}   {pde[key]:.4f}"
    )
    print(
        f"  {'':30s} "
        + "  ".join(f"({results[e][key][1]:.4f})" for e in ETAS)
        + f" ({pure[key][1]:.4f})"
    )

vols = {eta: fwd_vols(results[eta]) for eta in ETAS}
heston_fwd = fwd_vols(pure)
skew = {}
for eta in ETAS:
    v = vols[eta]
    skew[eta] = (v[FWD_K == 0.9][0] - v[FWD_K == 1.1][0]) * 100
print("forward-start smile, 6m into 1y: vol at K = 0.9, 1.0, 1.1 and the 90-110 skew")
for eta in ETAS:
    v = vols[eta]
    print(
        f"  eta {eta:.2f}: "
        + "  ".join(f"{100 * x:.2f}" for x in v[[4, 8, 12]])
        + f"  skew {skew[eta]:.2f}"
    )
v = heston_fwd
print(
    "  Heston:   "
    + "  ".join(f"{100 * x:.2f}" for x in v[[4, 8, 12]])
    + f"  skew {100 * (v[4] - v[12]):.2f}"
)

colors = dict(zip(ETAS, (BLUE, PURPLE, GREEN, ORANGE, RED), strict=True))
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=150)
ax = axes[0]
eta = np.array(ETAS)
for key, c in zip(names, (BLUE, ORANGE, GREEN, PURPLE), strict=True):
    y = np.array([results[e][key][0] for e in ETAS]) / pure[key][0]
    ax.plot(eta, y, "-", color=c, marker="o", ms=4, lw=1.6, label=names[key])
ax.axhline(1.0, color=INK, lw=0.9, alpha=0.6)
ax.set_xlabel("mixing fraction (share of Heston vol of vol)")
ax.set_ylabel("price / pure Heston price")
ax.set_title("barriers on one smile, 1y, daily fixings", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8)
ax = axes[1]
for e in ETAS:
    ax.plot(FWD_K, 100 * vols[e], "-", color=colors[e], lw=1.6, label=f"LSV, mixing {e:.2f}")
ax.plot(FWD_K, 100 * heston_fwd, ":", color=INK, lw=1.4, label="pure Heston")
ax.set_xlabel("forward strike K (payoff (S(1y)/S(6m) - K)+)")
ax.set_ylabel("forward implied vol (%)")
ax.set_title("forward smile from 6m to 1y", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8)
for ax in axes:
    ax.grid(True, color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
fig.suptitle(
    "LSV calibrated by the particle method to a Heston surface (rho -0.7, vol of vol 0.8)",
    x=0.01,
    ha="left",
    fontsize=11,
    color=INK,
)
fig.tight_layout()
fig.savefig(docs / "lsv_mixing.png")
print("wrote docs/img/lsv_mixing.png")
