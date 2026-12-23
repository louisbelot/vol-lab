import time
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vollab import chains, essvi, heston, localvol, lsv, rates, rlsv, surface, svi, varswap
from vollab import rbergomi as rb
from vollab.iv import implied_vol

BLUE, ORANGE, GRID, INK = "#2a78d6", "#eb6834", "#e3e2de", "#52514e"
docs = Path(__file__).resolve().parent.parent / "docs" / "img"

chain = chains.load_snapshot(next(p for p in chains.snapshots("SPY") if "20261107" in p.name))
curve = rates.bill_curve(chain.time.date())
smiles = sorted(surface.surface(chain, rate=curve, american=True), key=lambda s: s.T)
stamp = chain.time.strftime("%Y-%m-%d %H:%M UTC")
s = min(smiles, key=lambda s: abs(s.T * 365 - 91))
S, T = chain.spot, s.T
r = -np.log(s.D) / T
q = r - np.log(s.F / S) / T
short = [x for x in smiles if x.T < 0.6]
surf = essvi.fit(short, [svi.fit_smile(x, no_butterfly=True) for x in short])

picked = []
for d in (7, 14, 21, 30, 45, 60, 90):
    i = min(range(len(smiles)), key=lambda i: abs(smiles[i].T * 365 - d))
    if i not in picked:
        picked.append(i)
fit_on = [smiles[i] for i in picked]
fv = varswap.from_surface(surf.w, [x.T for x in fit_on])
m = rb.calibrate(fit_on, fv, n_steps=128, n_paths=40_000, seed=0, backend="cpp")
h = heston.calibrate([x for x in short if x.T > 14 / 365], delta=(0.05, 0.95))

N_DAYS = round(T * 365)
HALF = N_DAYS // 2
N_CAL, N_PATHS = 200_000, 400_000
FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)
STRIKES = np.array([0.90, 0.95, 1.0, 1.04])
U, D = 1.08, 0.90
FACTORS = 8
lf = rlsv.lift(m.H, FACTORS, T)

print(f"SPY {stamp}, expiry {str(s.expiry)[:10]}, {N_DAYS} calendar days, daily fixings")
print(f"rough Bergomi H={m.H:.4f} eta={m.eta:.3f} rho={m.rho:.3f}")
print(f"Heston v0={h.v0:.4f} kappa={h.kappa:.2f} theta={h.theta:.4f} xi={h.xi:.2f} rho={h.rho:.2f}")
print(f"{FACTORS}-factor lift: variance at T off by {lf.variance(T)[0] / T ** (2 * m.H) - 1:+.2%}")


def lv(t, k):
    return localvol.local_variance(surf.w, k, t)


def measure(x):
    fix = lsv.time_grid(T, N_DAYS)
    spot = S * np.exp((r - q) * fix)[:, None] * np.exp(x)
    ST, fwd, disc = spot[-1], S * np.exp((r - q) * T), np.exp(-r * T)
    errs = []
    for k in STRIKES:
        K = k * S
        kind = "call" if K > S else "put"
        pay = np.maximum(ST - K, 0.0) if kind == "call" else np.maximum(K - ST, 0.0)
        beta = np.cov(pay, ST)[0, 1] / ST.var()
        vol = implied_vol(disc * (pay.mean() - beta * (ST.mean() - fwd)), S, K, T, r, q, kind)
        errs.append(100 * (vol - np.sqrt(surf.w(np.log(K / s.F), T) / T)))
    n = len(ST)
    uoc = disc * (spot[1:] < U * S).all(axis=0) * np.maximum(ST - S, 0.0)
    dop = disc * (spot[1:] > D * S).all(axis=0) * np.maximum(S - ST, 0.0)
    ratio = np.exp(x[-1] - x[HALF])
    fs = np.maximum(ratio - 1.0, 0.0)
    beta = np.cov(fs, ratio)[0, 1] / ratio.var()
    tau = T - fix[HALF]
    fs_vol = implied_vol(fs.mean() - beta * (ratio.mean() - 1.0), 1.0, 1.0, tau, 0.0, 0.0, "call")
    return {
        "errs": np.array(errs),
        "uoc": (uoc.mean(), uoc.std() / np.sqrt(n)),
        "dop": (dop.mean(), dop.std() / np.sqrt(n)),
        "fs": 100 * fs_vol,
    }


def show(label, res, secs):
    e, (u, us), (p, ps) = res["errs"], res["uoc"], res["dop"]
    print(
        f"  {label:<26} vanilla err {' '.join(f'{v:+.2f}' for v in e)}  "
        f"UOC {u:6.3f} ({us:.3f})  DOP {p:6.3f} ({ps:.3f})  "
        f"fwd-start vol {res['fs']:5.2f}  {secs:5.1f} s"
    )


def heston_run(f, sub):
    hf = replace(h, xi=f * h.xi)
    times = lsv.time_grid(T, N_DAYS * sub)
    lev = lsv.calibrate(hf, lv, times, N_CAL, seed=1, estimator="conditional", backend="cpp")
    return measure(lsv.paths(hf, lev, N_PATHS, every=sub, seed=2, backend="cpp"))


def rough_run(f, sub, lift=lf, backend="cpp", n_cal=N_CAL):
    mf = replace(m, eta=f * m.eta)
    kw = dict(estimator="conditional", lf=lift, backend=backend)
    lev = rlsv.calibrate(mf, lv, T, N_DAYS * sub, n_cal, seed=1, **kw)
    kw.pop("estimator")
    return measure(rlsv.paths(mf, lev, N_PATHS, every=sub, seed=2, **kw))


def timed(run, *args, **kw):
    t0 = time.perf_counter()
    res = run(*args, **kw)
    return res, time.perf_counter() - t0


print("lift against the hybrid scheme, full rough Bergomi base, 4 steps a day, 100k particles")
for label, kw in (
    ("hybrid scheme, numpy", dict(lift=None, backend="numpy")),
    ("2-factor lift, C++", dict(lift=rlsv.lift(m.H, 2, T))),
    ("4-factor lift, C++", dict(lift=rlsv.lift(m.H, 4, T))),
    (f"{FACTORS}-factor lift, C++", dict(lift=lf)),
):
    show(label, *timed(rough_run, 1.0, 4, n_cal=100_000, **kw))

SUB = 32
print(f"mixing fraction, {SUB} steps a day, C++, {N_CAL:,} particles, {N_PATHS:,} paths")
out = {}
for name, run in (("Heston", heston_run), ("rough Bergomi", rough_run)):
    for f in FRACTIONS:
        res, secs = timed(run, f, SUB)
        out[name, f] = res
        show(f"{name} f={f:.2f}", res, secs)

fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
panels = (
    ("uoc", f"up-and-out call, K = S, U = {U:.2f} S", "price ($)"),
    ("dop", f"down-and-out put, K = S, D = {D:.2f} S", "price ($)"),
    ("fs", f"forward-start ATM call, day {HALF} to expiry", "implied vol (%)"),
)
for ax, (key, title, ylabel) in zip(axes, panels, strict=True):
    for name, color in (("Heston", BLUE), ("rough Bergomi", ORANGE)):
        if key == "fs":
            y = [out[name, f]["fs"] for f in FRACTIONS]
            ax.plot(FRACTIONS, y, "o-", color=color, label=name)
        else:
            y = np.array([out[name, f][key] for f in FRACTIONS])
            ax.errorbar(
                FRACTIONS, y[:, 0], 2 * y[:, 1], fmt="o-", color=color, capsize=3, label=name
            )
    ax.set_title(title, fontsize=10, color=INK)
    ax.set_xlabel("mixing fraction (share of the base's vol of vol)")
    ax.set_ylabel(ylabel)
    ax.grid(color=GRID)
    ax.set_xticks(FRACTIONS)
axes[0].legend(frameon=False)
fig.suptitle(
    f"SPY {stamp}, {N_DAYS}-day expiry: LSV on a Heston and a rough Bergomi base, same local vol",
    fontsize=11,
    color=INK,
)
fig.tight_layout()
fig.savefig(docs / "spy_rough_lsv.png", dpi=130)
