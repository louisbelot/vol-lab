import time
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ndtr

from vollab import chains, essvi, heston, localvol, lsv, rates, rlsv, surface, svi, varswap
from vollab import double_barrier as db
from vollab import firstexit as fe
from vollab import rbergomi as rb
from vollab import vannavolga as vv

BLUE, ORANGE, INK, GRID, MUTED = "#2a78d6", "#eb6834", "#52514e", "#e3e2de", "#9b9a95"
docs = Path(__file__).resolve().parent.parent / "docs" / "img"

chain = chains.load_snapshot(next(p for p in chains.snapshots("SPY") if "20261107" in p.name))
curve = rates.bill_curve(chain.time.date())
smiles = sorted(surface.surface(chain, rate=curve, american=True), key=lambda s: s.T)
stamp = chain.time.strftime("%Y-%m-%d %H:%M UTC")
s = min(smiles, key=lambda s: abs(s.T * 365 - 91))
S, T, D = chain.spot, s.T, s.D
r = -np.log(D) / T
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
SUB = 32
N_CAL = 200_000
FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)
DOWN = (0.97, 0.95, 0.93, 0.91, 0.89, 0.87, 0.85)
UP = (1.03, 1.05, 1.07, 1.09)
BARRIERS = DOWN + UP
lf = rlsv.lift(m.H, 8, T)
carry = r - q
GAMMA_MIN = 0.6

print(f"SPY {stamp}, expiry {str(s.expiry)[:10]}, {N_DAYS} calendar days, daily fixings")
print(f"rough Bergomi H={m.H:.4f} eta={m.eta:.3f} rho={m.rho:.3f}")
print(f"Heston v0={h.v0:.4f} kappa={h.kappa:.2f} theta={h.theta:.4f} xi={h.xi:.2f} rho={h.rho:.2f}")

k = np.linspace(-0.4, 0.3, 1401)
iv = np.sqrt(surf.w(k, T) / T)
d1 = ndtr(-k / (iv * np.sqrt(T)) + 0.5 * iv * np.sqrt(T))
idx = [int(np.argmin(np.abs(d1 - d))) for d in (0.75, 0.5, 0.25)]
pillars, vols = s.F * np.exp(k[idx]), iv[idx]
atm, dt_fix = vols[1], T / N_DAYS
print(
    "pillars " + ", ".join(f"{K:.1f} at {100 * v:.2f}" for K, v in zip(pillars, vols, strict=True))
)


def vv_touch(b):
    B, down = b * S, b < 1.0
    far = np.exp(8.0 * atm * np.sqrt(T))
    L, U = (B, S * far) if down else (S / far, B)

    def fn(spot, v):
        Ls, Us = db.bgk(L, U, v, dt_fix)
        return db.no_touch(spot, Ls, Us, T, r, v, q) / D

    Ls, Us = db.bgk(L, U, atm, dt_fix)
    g = fe.gamma(S, Ls if down else 0.0, np.inf if down else Us, T, r, q, atm)
    p = vv.parts(fn, S, T, r, q, pillars, vols)
    return 1.0 - vv.attenuated([p], g.survival, vv.MARKET_SURVIVAL)[0], 1.0 - p.bs, g.survival


target, bs_touch, surv = np.array([vv_touch(B) for B in BARRIERS]).T
use = surv >= GAMMA_MIN


def lv(t, k):
    return localvol.local_variance(surf.w, k, t)


def bumped(dlog=0.0, dvol=0.0):
    def w(k, t):
        return (np.sqrt(surf.w(k, t) / t) + dvol) ** 2 * t

    return lambda t, k: localvol.local_variance(w, k + dlog, t)


def run(base, f, seed=1, lv=lv):
    kw = dict(seed=seed, estimator="conditional", backend="cpp", monitor=SUB, carry=carry)
    if base == "Heston":
        hf = replace(h, xi=f * h.xi)
        return lsv.calibrate(hf, lv, lsv.time_grid(T, N_DAYS * SUB), N_CAL, **kw).extremes
    return rlsv.calibrate(
        replace(m, eta=f * m.eta), lv, T, N_DAYS * SUB, N_CAL, lf=lf, **kw
    ).extremes


def touches(ext, dlog=0.0):
    bar = np.log(np.array(BARRIERS)) - dlog
    down = np.array([B < 1.0 for B in BARRIERS])
    hit = np.where(down[:, None], ext.low <= bar[:, None], ext.high >= bar[:, None])
    return hit.mean(axis=1)


def dop(ext, dlog=0.0):
    spot = S * np.exp(dlog)
    alive = ext.low > np.log(0.9 * S / spot)
    return D * np.mean(alive * np.maximum(S - spot * np.exp(ext.end), 0.0))


t0 = time.perf_counter()
curves = {}
for base in ("Heston", "rough Bergomi"):
    for f in FRACTIONS:
        curves[base, f] = touches(run(base, f))
print(f"{2 * len(FRACTIONS)} fused calibrations in {time.perf_counter() - t0:.0f} s")
print(f"touch probabilities; the fit uses barriers with survival gamma >= {GAMMA_MIN}")
print("barrier  gamma   BS      VV      LV      Heston LSV f=1  rough LSV f=1")
for j, B in enumerate(BARRIERS):
    print(
        f"  {B:.2f}   {surv[j]:.3f}  {bs_touch[j]:.4f}  {target[j]:.4f}  "
        f"{curves['Heston', 0.0][j]:.4f}  {curves['Heston', 1.0][j]:.4f}          "
        f"{curves['rough Bergomi', 1.0][j]:.4f}{'' if use[j] else '  (not fitted)'}"
    )


def rmse(p):
    return np.sqrt(np.mean((p[use] - target[use]) ** 2))


fine = np.linspace(0.0, 1.0, 101)
sse, fitted = {}, {}
for base in ("Heston", "rough Bergomi"):
    grid = np.array([curves[base, f] for f in FRACTIONS])
    interp = np.array(
        [[np.interp(x, FRACTIONS, grid[:, j]) for j in range(len(BARRIERS))] for x in fine]
    )
    err = np.sqrt(np.mean((interp[:, use] - target[use]) ** 2, axis=1))
    sse[base] = err
    fitted[base] = float(fine[np.argmin(err)])
    print(f"{base}: one-touch RMSE (probability points) by mixing fraction")
    for f in FRACTIONS:
        print(f"  f={f:.2f}  {100 * rmse(curves[base, f]):.3f}")
    print(f"  fitted f={fitted[base]:.2f}  {100 * err.min():.3f} (interpolated)")

G_BASE, G_F = "rough Bergomi", 0.75
EPS, DV = 0.01, 0.01
SEEDS = (11, 12, 13, 14)


def greeks(seeds):
    a, b, c, dn, up = seeds
    mid = run(G_BASE, G_F, a)
    lo, hi = run(G_BASE, G_F, b, bumped(-EPS)), run(G_BASE, G_F, c, bumped(EPS))
    vlo, vhi = run(G_BASE, G_F, dn, bumped(dvol=-DV)), run(G_BASE, G_F, up, bumped(dvol=DV))
    out = []
    for fn in (dop, lambda e, d=0.0: touches(e, d)[1]):
        p0, pm, pp = fn(mid), fn(lo, -EPS), fn(hi, EPS)
        delta = (pp - pm) / (S * (np.exp(EPS) - np.exp(-EPS)))
        gamma = (pp - 2.0 * p0 + pm) / (S * EPS) ** 2
        out.append((p0, delta, gamma, (fn(vhi) - fn(vlo)) / 2.0))
    return np.array(out)


t0 = time.perf_counter()
crn = np.array([greeks((sd,) * 5) for sd in SEEDS])
ind = np.array([greeks(tuple(sd + 100 * j for j in range(5))) for sd in SEEDS])
secs = time.perf_counter() - t0
print(f"Greeks over {len(SEEDS)} seeds in {secs:.0f} s, {G_BASE} base, f={G_F:.2f}")
print("                         value             delta              gamma             vega/pt")
for j, name in enumerate(("down-and-out put K=S, 0.9S", "one-touch 0.95S")):
    for label, arr in (("common seeds", crn), ("own seeds", ind)):
        mu, sd = arr[:, j].mean(axis=0), arr[:, j].std(axis=0, ddof=1)
        cells = "  ".join(f"{a:9.5f} ({b:.5f})" for a, b in zip(mu, sd, strict=True))
        print(f"  {name:28s} {label:12s} {cells}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
ax = axes[0]
xb = 100 * np.array(BARRIERS)
sides = (slice(0, len(DOWN)), slice(len(DOWN), None))
for f, alpha in ((0.0, 0.35), (0.5, 0.65), (1.0, 1.0)):
    for i, side in enumerate(sides):
        label = f"rough LSV, f = {f:.1f}" if i == 0 else None
        ax.plot(xb[side], curves["rough Bergomi", f][side], color=ORANGE, alpha=alpha, label=label)
for i, side in enumerate(sides):
    label = "Black-Scholes at ATM vol" if i == 0 else None
    ax.plot(xb[side], bs_touch[side], "--", color=MUTED, label=label)
ax.plot(xb[use], target[use], "o", color=INK, ms=5, label="vanna-volga, fitted")
ax.plot(xb[~use], target[~use], "o", mfc="none", color=INK, ms=5, label="vanna-volga, gamma < 0.6")
ax.set_xlabel("barrier (% of spot)")
ax.set_ylabel("one-touch probability")
ax.set_title("one-touch probability, daily fixings", fontsize=10, color=INK, loc="left")
ax.grid(color=GRID)
ax.legend(frameon=False, fontsize=8)
ax = axes[1]
for base, color in (("Heston", BLUE), ("rough Bergomi", ORANGE)):
    ax.plot(fine, 100 * sse[base], color=color, label=f"{base} base, min at {fitted[base]:.2f}")
    ax.plot(
        FRACTIONS,
        [100 * rmse(curves[base, f]) for f in FRACTIONS],
        "o",
        color=color,
        ms=4,
    )
ax.set_xlabel("mixing fraction (share of the base's vol of vol)")
ax.set_ylabel("RMSE against vanna-volga (probability points)")
ax.set_title("fit of the mixing fraction to one-touches", fontsize=10, color=INK, loc="left")
ax.grid(color=GRID)
ax.legend(frameon=False, fontsize=8)
fig.suptitle(
    f"SPY {stamp}, {N_DAYS}-day expiry: LSV one-touches against vanna-volga", fontsize=11, color=INK
)
fig.tight_layout()
fig.savefig(docs / "spy_lsv_touch.png", dpi=130)
print("wrote docs/img/spy_lsv_touch.png")
