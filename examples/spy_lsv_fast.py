import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vollab import chains, core, essvi, heston, localvol, lsv, rates, surface, svi
from vollab.iv import implied_vol

BLUE, ORANGE, GREEN, GRID, INK = "#2a78d6", "#eb6834", "#3a9a5b", "#e3e2de", "#52514e"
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
SUB = 32
times = lsv.time_grid(T, n_fix * SUB)
short = [x for x in smiles if x.T < 0.6]
surf = essvi.fit(short, [svi.fit_smile(x, no_butterfly=True) for x in short])
h = heston.calibrate([x for x in short if x.T > 14 / 365], delta=(0.05, 0.95))
print(f"SPY {stamp}, expiry {str(s.expiry)[:10]}, {n_fix} days x {SUB} steps = {len(times) - 1}")
print(f"heston v0={h.v0:.4f} kappa={h.kappa:.2f} theta={h.theta:.4f} xi={h.xi:.2f} rho={h.rho:.2f}")
print(f"Feller ratio 2 kappa theta / xi^2 = {2 * h.kappa * h.theta / h.xi**2:.2f}")


def lv(t, k):
    return localvol.local_variance(surf.w, k, t)


def timed(**kw):
    t0 = time.perf_counter()
    lev = lsv.calibrate(h, lv, times, kw.pop("n", 200_000), seed=kw.pop("seed", 1), **kw)
    return lev, time.perf_counter() - t0


threads = core.hardware_threads()
print("calibration time, 200,000 particles")
for label, kw in (
    ("numpy, kernel", {}),
    ("C++, kernel, 1 thread", {"backend": "cpp", "threads": 1}),
    (f"C++, kernel, {threads} threads", {"backend": "cpp"}),
    ("C++, conditional, 1 thread", {"backend": "cpp", "threads": 1, "estimator": "conditional"}),
    (f"C++, conditional, {threads} threads", {"backend": "cpp", "estimator": "conditional"}),
):
    print(f"  {label:<28} {timed(**kw)[1]:6.1f} s")

fwd = S * np.exp((r - q) * T)
disc = np.exp(-r * T)
strikes = np.array([0.90, 0.95, 1.0, 1.04]) * S
U = 1.08 * S


def measure(lev, seed=99, n=400_000):
    x = lsv.paths(h, lev, n, every=SUB, seed=seed, backend="cpp")
    spot = S * np.exp((r - q) * times[::SUB])[:, None] * np.exp(x)
    ST = spot[-1]
    errs = []
    for K in strikes:
        kind = "call" if K > S else "put"
        pay = np.maximum(ST - K, 0.0) if kind == "call" else np.maximum(K - ST, 0.0)
        beta = np.cov(pay, ST)[0, 1] / ST.var()
        vol = implied_vol(disc * (pay.mean() - beta * (ST.mean() - fwd)), S, K, T, r, q, kind)
        errs.append(100 * (vol - np.sqrt(surf.w(np.log(K / s.F), T) / T)))
    uoc = disc * ((spot[1:] < U).all(axis=0) * np.maximum(ST - S, 0.0)).mean()
    return np.array(errs), uoc


SIZES = (25_000, 50_000, 100_000, 200_000, 400_000)
SEEDS = range(6)
VARIANTS = {
    "kernel": {"estimator": "kernel"},
    "conditional": {"estimator": "conditional"},
    "conditional, no floor": {"estimator": "conditional", "smooth": 0.0},
}
noise = {}
for name, kw in VARIANTS.items():
    for n in SIZES if name != "conditional, no floor" else (200_000,):
        rows = [measure(timed(n=n, seed=sd, backend="cpp", **kw)[0]) for sd in SEEDS]
        errs = np.array([e for e, _ in rows])
        uoc = np.array([u for _, u in rows])
        noise[name, n] = errs, uoc
        print(
            f"{name:<22} n={n:>7,}: vol error mean "
            + " ".join(f"{e:+.3f}" for e in errs.mean(0))
            + f" | up-and-out {uoc.mean():.4f} sd {uoc.std(ddof=1):.4f}"
        )

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=150)
ax = axes[0]
for name, c in (("kernel", BLUE), ("conditional", ORANGE)):
    uoc = np.array([noise[name, n][1] for n in SIZES])
    ax.errorbar(
        SIZES,
        uoc.mean(1),
        yerr=uoc.std(1, ddof=1) / np.sqrt(len(SEEDS)),
        color=c,
        marker="o",
        ms=4,
        lw=1.6,
        capsize=3,
        label=name,
    )
ax.set_xscale("log")
ax.set_xticks(SIZES, [f"{n // 1000}k" for n in SIZES])
ax.minorticks_off()
ax.set_xlabel("particles")
ax.set_ylabel("price (dollars), mean of 6 calibrations")
ax.set_title("up-and-out call K = S, U = 1.08 S, daily fixings", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8)
ax = axes[1]
m = strikes / S
for (name, n), c in (
    (("kernel", 200_000), BLUE),
    (("conditional", 200_000), ORANGE),
    (("conditional, no floor", 200_000), GREEN),
):
    errs = noise[name, n][0]
    ax.errorbar(
        m,
        errs.mean(0),
        yerr=errs.std(0, ddof=1),
        color=c,
        marker="o",
        ms=4,
        lw=1.6,
        capsize=3,
        label=name,
    )
ax.axhline(0.0, color=INK, lw=0.9, alpha=0.6)
ax.set_xlabel("strike / spot")
ax.set_ylabel("LSV implied vol minus eSSVI (vol points)")
ax.set_title("repricing error, 200,000 particles", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8)
for ax in axes:
    ax.grid(True, color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
fig.suptitle(
    f"SPY {round(T * 365)}-day LSV at {SUB} steps a day, kernel against conditional, {stamp}",
    x=0.01,
    ha="left",
    fontsize=11,
    color=INK,
)
fig.tight_layout()
fig.savefig(docs / "spy_lsv_fast.png")
print("wrote docs/img/spy_lsv_fast.png")
