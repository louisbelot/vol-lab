import time
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vollab import calib, chains, rates, surface, varswap
from vollab import rough_heston as rh
from vollab import rough_pade as rp

BAND, GRID, INK = "#c9c8c2", "#e3e2de", "#52514e"
COLORS = {
    "Adams, step xi (12)": "#c9a227",
    "Pade, step xi (12)": "#2a78d6",
    "Pade, exponential xi (7)": "#eb6834",
    "Pade, hump xi (9)": "#2f9e6e",
}
docs = Path(__file__).resolve().parent.parent / "docs" / "img"
DELTA = (0.05, 0.95)

chain = chains.load_snapshot(chains.snapshots("SPY")[-1])
curve = rates.bill_curve(chain.time.date(), max_age=np.inf)
smiles = sorted(surface.surface(chain, rate=curve, american=True), key=lambda s: s.T)
stamp = chain.time.strftime("%Y-%m-%d %H:%M UTC")
picked = []
for d in (9, 13, 20, 27, 34, 47, 69, 104):
    i = min(range(len(smiles)), key=lambda i: abs(smiles[i].T * 365 - d))
    if i not in picked:
        picked.append(i)
short = [smiles[i] for i in picked]


def rmse(m, s):
    ok = surface.delta_band(s, DELTA)
    wt = surface.vol_weights(s)[ok]
    err = np.nan_to_num(calib.model_vols(m, s.F, s.K[ok], s.T)) - s.iv[ok]
    return 100 * np.sqrt(np.sum(wt * err**2) / wt.sum())


makers = {
    "Adams, step xi (12)": lambda: rh.calibrate_xi(short, delta=DELTA),
    "Pade, step xi (12)": lambda: rp.calibrate(short, "step", DELTA),
    "Pade, exponential xi (7)": lambda: rp.calibrate(short, "exponential", DELTA),
    "Pade, hump xi (9)": lambda: rp.calibrate(short, "hump", DELTA),
}
fits = {}
for name, make in makers.items():
    t0 = time.perf_counter()
    m = make()
    xi = m.xi
    params = f"lam={m.lam:.3g} nu={m.nu:.3g} rho={m.rho:.3g} H={m.H:.3g}"
    if not isinstance(xi, varswap.ForwardVariance):
        params += "  " + ", ".join(f"{k}={v:.4g}" for k, v in xi.__dict__.items())
    print(f"{name:25s} {time.perf_counter() - t0:6.1f}s  {params}")
    fits[name] = replace(m, n_steps=200) if isinstance(m, rh.RoughHestonXi) else m

print("\nspread-weighted vol RMSE (points) between 5 and 95 delta")
print("days " + "".join(f"{name:>26s}" for name in fits))
table = {name: [rmse(m, s) for s in short] for name, m in fits.items()}
for j, s in enumerate(short):
    print(f"{s.T * 365:4.0f} " + "".join(f"{table[name][j]:26.2f}" for name in fits))
print("all  " + "".join(f"{np.sqrt(np.mean(np.square(v))):26.2f}" for v in table.values()))

best = fits["Pade, exponential xi (7)"]
args = (best.lam, best.nu, best.rho, best.H)
grid = np.linspace(0.0, 0.5, 2001)[1:]
fine = varswap.ForwardVariance(grid, best.xi.W(grid))
u = np.linspace(0.0, 400.0, 256)
Ts = np.array([7, 14, 30, 60, 120]) / 365


def bench(m, T):
    t0 = time.perf_counter()
    for _ in range(5):
        m.cf(u, T)
    return 1e3 * (time.perf_counter() - t0) / 5


refs = {
    T: calib.model_vols(rh.RoughHestonXi(fine, *args, n_steps=3200), 100.0, K, T)
    for T in Ts
    for K in [100.0 * np.exp(np.linspace(-0.25, 0.08, 12) * np.sqrt(T / 0.1))]
}


def frontier(make):
    errs, cost = [], []
    for T in Ts:
        K = 100.0 * np.exp(np.linspace(-0.25, 0.08, 12) * np.sqrt(T / 0.1))
        m = make(T)
        errs.append(100 * np.abs(calib.model_vols(m, 100.0, K, T) - refs[T]).max())
        cost.append(bench(m, T))
    return max(errs), float(np.mean(cost))


print("\nworst vol error (points) over 7 to 120 days vs Adams with 3200 steps, ms per cf")
adams = {}
for steps in (25, 50, 100, 200, 400, 800):
    adams[steps] = frontier(lambda T, s=steps: rh.RoughHestonXi(fine, *args, n_steps=s))
    print(f"Adams {steps:<17d} {adams[steps][0]:9.4f} {adams[steps][1]:8.2f}")
pades = {}
for n, nl in [(3, 3), (4, 4), (5, 5), (6, 3), (8, 3), (10, 3), (12, 3)]:
    pades[n, nl] = frontier(lambda T, n=n, nl=nl: rp.RoughHestonPade(best.xi, *args, n=n, nl=nl))
    print(f"Pade ({n},{n}), {nl} long   {pades[n, nl][0]:9.4f} {pades[n, nl][1]:8.2f}")

fig, axes = plt.subplots(2, 2, figsize=(11, 8), dpi=150)
ax = axes[0, 0]
e, ms = np.array(list(adams.values())).T
ax.plot(ms, e, "o-", color=COLORS["Adams, step xi (12)"], lw=1.4, ms=4, label="Adams, steps")
for steps, (err, t) in adams.items():
    ax.annotate(str(steps), (t, err), textcoords="offset points", xytext=(5, 3), fontsize=7)
for diagonal in (True, False):
    sel = {k: v for k, v in pades.items() if (k[0] == k[1]) == diagonal}
    e, ms = np.array(list(sel.values())).T
    ax.plot(
        ms,
        e,
        "s--" if diagonal else "D-",
        color="#8a4fc7" if diagonal else "#2a78d6",
        lw=1.2,
        ms=4,
        label="Pade (n,n), n long terms" if diagonal else "Pade (n,n), 3 long terms",
    )
    for (n, _), (err, t) in sel.items():
        ax.annotate(str(n), (t, err), textcoords="offset points", xytext=(5, -9), fontsize=7)
ax.legend(frameon=False, fontsize=8)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("ms per characteristic function (256 points)")
ax.set_ylabel("worst implied vol error (points)")
ax.set_title("speed against accuracy, 7 to 120 days", loc="left", fontsize=10)

ax = axes[0, 1]
d = np.linspace(0.0, 110.0, 400)
edges = 365 * np.r_[0.0, fits["Pade, step xi (12)"].xi.T]
for name, m in fits.items():
    if isinstance(m.xi, varswap.ForwardVariance):
        ax.stairs(
            100 * np.sqrt(m.xi.xi), edges, baseline=None, color=COLORS[name], lw=1.4, label=name
        )
    else:
        ax.plot(d, 100 * np.sqrt(m.xi(d / 365)), color=COLORS[name], lw=1.6, label=name)
ax.set_xlabel("days")
ax.set_ylabel("forward vol sqrt(xi) (%)")
ax.set_title("fitted forward variance (the two step fits overlap)", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8)

ax = axes[1, 0]
days = np.array([s.T * 365 for s in short])
width = 0.2
for j, name in enumerate(fits):
    x = np.arange(len(short)) + (j - 1.5) * width
    ax.bar(x, table[name], width, color=COLORS[name], label=name)
ax.set_xticks(np.arange(len(short)), [f"{v:.0f}" for v in days])
ax.set_xlabel("days to expiry")
ax.set_ylabel("vol RMSE (points)")
ax.set_title("fit error by expiry", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8)

ax = axes[1, 1]
s = short[0]
lo = max(s.k.min(), -1.1 * np.sqrt(s.T) - 0.08)
hi = min(s.k.max(), 0.5 * np.sqrt(s.T) + 0.03)
keep = (s.k >= lo) & (s.k <= hi)
k = np.linspace(lo, hi, 121)
ax.fill_between(
    s.k[keep], 100 * np.nan_to_num(s.iv_bid[keep]), 100 * s.iv_ask[keep], color=BAND, lw=0
)
for name, m in fits.items():
    ax.plot(k, 100 * calib.model_vols(m, s.F, s.F * np.exp(k), s.T), color=COLORS[name], lw=1.3)
ax.plot(s.k[keep], 100 * s.iv[keep], ".", color=INK, ms=2)
ax.set_xlabel("ln(K / F)")
ax.set_ylabel("implied vol (%)")
ax.set_title(f"{str(s.expiry)[:10]} ({round(s.T * 365)}d), bid/ask band", loc="left", fontsize=10)
for ax in axes.flat:
    ax.grid(True, color=GRID, lw=0.6, which="both")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
fig.suptitle(
    f"SPY ({stamp}): rough Heston by rational approximation, {len(short)} expiries",
    x=0.01,
    ha="left",
    fontsize=11,
    color=INK,
)
fig.tight_layout()
fig.savefig(docs / "spy_rough_pade.png")
print("wrote docs/img/spy_rough_pade.png")
