import time
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vollab import chains, essvi, heston, heston_mc, localvol, lsv, rates, surface, svi
from vollab import double_barrier as db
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

chain = chains.load_snapshot(next(p for p in chains.snapshots("SPY") if "20261107" in p.name))
curve = rates.bill_curve(chain.time.date())
smiles = sorted(surface.surface(chain, rate=curve, american=True), key=lambda s: s.T)
stamp = chain.time.strftime("%Y-%m-%d %H:%M UTC")
s = min(smiles, key=lambda s: abs(s.T * 365 - 91))
S, T = chain.spot, s.T
r = -np.log(s.D) / T
q = r - np.log(s.F / S) / T
n_fix = int(np.busday_count(chain.time.date(), np.datetime64(s.expiry, "D")))
SUB, N_CAL, N_PATHS, CHUNK = 32, 200_000, 400_000, 100_000
ETAS = (0.0, 0.25, 0.5, 0.75, 1.0)
times = lsv.time_grid(T, n_fix * SUB)
fix_t = times[::SUB]

print(f"spot {S}, quotes at {stamp}")
print(f"expiry {str(s.expiry)[:10]}, T={T:.4f}, {n_fix} daily fixings, r={r:.4f}, q={q:.4f}")

t0 = time.perf_counter()
short = [x for x in smiles if x.T < 0.6]
surf = essvi.fit(short, [svi.fit_smile(x, no_butterfly=True) for x in short])
h = heston.calibrate([x for x in short if x.T > 14 / 365], delta=(0.05, 0.95))
print(f"eSSVI on {len(short)} expiries and Heston fitted in {time.perf_counter() - t0:.1f}s")
print(f"heston v0={h.v0:.4f} kappa={h.kappa:.2f} theta={h.theta:.4f} xi={h.xi:.2f} rho={h.rho:.2f}")


def lv(t, k):
    return localvol.local_variance(surf.w, k, t)


strikes = s.K[(np.abs(s.k) < 0.15)][::8]
fwd = S * np.exp((r - q) * T)
disc = np.exp(-r * T)
products = {
    "dnt": ("double no-touch 90/110", 0.90 * S, 1.10 * S, None),
    "uoc": ("up-and-out call K=S, U=1.08S", 0.0, 1.08 * S, "call"),
    "dop": ("down-and-out put K=S, L=0.9S", 0.90 * S, np.inf, "put"),
}


def payoffs(x):
    spot = S * np.exp((r - q) * fix_t)[:, None] * np.exp(x)
    out = {"ST": spot[-1]}
    for key, (_, L, U, kind) in products.items():
        alive = ((spot[1:] > L) & (spot[1:] < U)).all(axis=0)
        if kind is None:
            out[key] = disc * alive
        else:
            gain = spot[-1] - S if kind == "call" else S - spot[-1]
            out[key] = disc * alive * np.maximum(gain, 0.0)
    return out


def estimate(sample):
    tot, ST = {}, []
    for c in range(N_PATHS // CHUNK):
        out = payoffs(sample(c))
        ST.append(out.pop("ST"))
        for key, y in out.items():
            acc = tot.setdefault(key, np.zeros(2))
            acc += y.sum(), (y * y).sum()
    est = {
        k: (a / N_PATHS, np.sqrt(b / N_PATHS - (a / N_PATHS) ** 2) / np.sqrt(N_PATHS))
        for k, (a, b) in tot.items()
    }
    return est, np.concatenate(ST)


def vol_errors(ST):
    out = []
    for K in strikes:
        kind = "call" if K > S else "put"
        pay = np.maximum(ST - K, 0.0) if kind == "call" else np.maximum(K - ST, 0.0)
        beta = np.cov(pay, ST)[0, 1] / ST.var()
        got = implied_vol(disc * (pay.mean() - beta * (ST.mean() - fwd)), S, K, T, r, q, kind)
        out.append(got - np.sqrt(surf.w(np.log(K / s.F), T) / T))
    return np.array(out)


results, terminal, levs = {}, {}, {}
for eta in ETAS:
    he = replace(h, xi=eta * h.xi)
    t0 = time.perf_counter()
    levs[eta] = lev = lsv.calibrate(he, lv, times, N_CAL, seed=1)
    t1 = time.perf_counter()
    results[eta], terminal[eta] = estimate(
        lambda c, he=he, lev=lev: lsv.paths(he, lev, CHUNK, every=SUB, seed=10 + c)
    )
    print(f"eta {eta:.2f}: calibrated in {t1 - t0:.1f}s, priced in {time.perf_counter() - t1:.1f}s")


def heston_sample(c):
    F, _ = heston_mc.paths(h, 1.0, T, n_fix * 4, CHUNK, seed=100 + c)
    return np.log(F[::4])


pure, pure_terminal = estimate(heston_sample)
sigma = localvol.spot_vol(surf.w, S, r, q)
pde = {}
for key, (_, L, U, kind) in products.items():
    lo, hi, K = max(L, 0.3 * S), min(U, 3.0 * S), None if kind is None else S
    pde[key] = db.pde(
        S, K, lo, hi, T, r, sigma, q, kind or "call", n_mon=n_fix, nx=1600, nt=16 * n_fix
    ).price

print(
    "vanilla check, implied vol minus eSSVI (vol points), strikes "
    + " ".join(f"{K:.0f}" for K in strikes)
)
for eta in ETAS:
    print(f"  eta {eta:.2f}: " + " ".join(f"{100 * e:+.2f}" for e in vol_errors(terminal[eta])))
print("  Heston:   " + " ".join(f"{100 * e:+.2f}" for e in vol_errors(pure_terminal)))

print("barrier prices with daily fixings (se)")
for key, (name, *_) in products.items():
    row = "  ".join(f"{results[e][key][0]:.3f} ({results[e][key][1]:.3f})" for e in ETAS)
    print(f"  {name}: {row}  Heston {pure[key][0]:.3f}  LV PDE {pde[key]:.3f}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=150)
ax = axes[0]
for i, c in zip((n_fix // 6, n_fix // 2, n_fix - 1), (BLUE, GREEN, ORANGE), strict=True):
    for eta, style in ((0.5, "--"), (1.0, "-")):
        lev = levs[eta]
        g = lev.grids[i * SUB]
        K = S * np.exp((r - q) * times[i * SUB] + g)
        ax.plot(K, lev.values[i * SUB], style, color=c, lw=1.5, label=f"day {i}, mixing {eta}")
ax.set_xlim(0.85 * S, 1.12 * S)
ax.set_ylim(0.0, 4.0)
ax.set_xlabel("spot")
ax.set_ylabel("leverage L(t, S)")
ax.set_title("calibrated leverage", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8)
ax = axes[1]
eta = np.array(ETAS)
for (key, (name, *_)), c in zip(products.items(), (BLUE, ORANGE, GREEN), strict=True):
    y = np.array([results[e][key][0] for e in ETAS])
    ax.plot(eta, y / pde[key], "-", color=c, marker="o", ms=4, lw=1.6, label=name)
ax.axhline(1.0, color=INK, lw=0.9, alpha=0.6)
ax.set_xlabel("mixing fraction (share of fitted Heston vol of vol)")
ax.set_ylabel("price / local vol price")
ax.set_title("barriers on the SPY smile", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8)
for ax in axes:
    ax.grid(True, color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
fig.suptitle(
    f"SPY {round(T * 365)}-day LSV by the particle method, {stamp}",
    x=0.01,
    ha="left",
    fontsize=11,
    color=INK,
)
fig.tight_layout()
fig.savefig(docs / "spy_lsv.png")
print("wrote docs/img/spy_lsv.png")
