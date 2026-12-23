from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vollab import chains, rates, rnd, surface, svi

BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#8a8984"
BAND, GRID, INK = "#d9d8d3", "#e3e2de", "#52514e"
docs = Path(__file__).resolve().parent.parent / "docs" / "img"
CUT = 8.0

chain = chains.fetch_cboe("SPY", max_age=np.inf)
curve = rates.bill_curve(chain.time.date(), max_age=np.inf)
smiles = surface.surface(chain, rate=curve, american=True)
fits = [svi.fit_smile(s, no_butterfly=True) for s in smiles]
stamp = chain.time.strftime("%Y-%m-%d %H:%M UTC")


def clipped(f, lo, hi, num=8001):
    k = np.union1d(np.linspace(lo, hi, num), [0.0])
    return rnd.log_moments(k, rnd.otm(k, f.w(k)))


rows = []
for s, f in zip(smiles, fits, strict=True):
    sd = float(np.sqrt(f.w(0.0)))
    quoted = rnd.log_moments(s.k, rnd.otm(s.k, s.w))
    inside = clipped(f, s.k.min(), s.k.max())
    common = clipped(f, -CUT * sd, CUT * sd)
    rows.append((s.T, s.k.min(), s.k.max(), sd, quoted, inside, common))

print(f"SPY {stamp}, spot {chain.spot:.2f}; moments of ln(S_T/F)")
print(
    f"{'days':>6} {'k_min':>6} {'k_max':>6} {'vol':>6} | {'skew':>6} {'kurt':>6} quoted | "
    f"{'skew':>6} {'kurt':>6} SVI same range | {'skew':>6} {'kurt':>6} SVI +-{CUT:.0f} sd"
)
for T, lo, hi, _, a, b, c in rows:
    vol = np.sqrt(c.var / T)
    print(
        f"{T * 365:6.1f} {lo:6.2f} {hi:6.2f} {vol:6.3f} | {a.skew:6.2f} {a.kurt:6.2f}        | "
        f"{b.skew:6.2f} {b.kurt:6.2f}                | {c.skew:6.2f} {c.kurt:6.2f}"
    )

i30 = int(np.argmin([abs(T * 365 - 30) for T, *_ in rows]))
s, f = smiles[i30], fits[i30]
T, lo, hi, sd, _, _, c = rows[i30]
k = np.linspace(-12 * sd, 6 * sd, 1200)
dens = f.density(k)
normal = np.exp(-((k - c.mean) ** 2) / (2 * c.var)) / np.sqrt(2 * np.pi * c.var)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), dpi=150)
ax = axes[0]
ax.axvspan(lo, hi, color=BAND, alpha=0.5, lw=0, label="quoted strikes")
ax.plot(k, dens, color=BLUE, lw=1.6, label="SVI density (Breeden-Litzenberger)")
ax.plot(k, normal, color=GREY, lw=1.2, ls="--", label="normal, same mean and variance")
ax.set_yscale("log")
ax.set_ylim(1e-4, 2 * dens.max())
ax.set_xlabel("ln(S_T / F)")
ax.set_ylabel("density")
ax.set_title(f"{T * 365:.0f}-day risk-neutral density", loc="left", fontsize=10)
ax.legend(frameon=False, loc="lower center", fontsize=8)

days = np.array([r[0] * 365 for r in rows])
for ax, field, label in ((axes[1], "skew", "skewness"), (axes[2], "kurt", "kurtosis")):
    q = np.array([getattr(r[4], field) for r in rows])
    w = np.array([getattr(r[6], field) for r in rows])
    deep = np.array([r[1] < -0.6 for r in rows])
    ax.plot(days, q, color=ORANGE, lw=1.0, alpha=0.6)
    ax.plot(days[deep], q[deep], "o", color=ORANGE, ms=4, label="quoted strikes, deep put wing")
    ax.plot(
        days[~deep],
        q[~deep],
        "o",
        color=ORANGE,
        ms=4,
        mfc="none",
        label="quoted strikes, put wing ends above k = -0.6",
    )
    ax.plot(days, w, "-", color=BLUE, lw=1.6, label=f"SVI out to {CUT:.0f} ATM sd")
    ax.set_xscale("log")
    ticks = [7, 14, 30, 60, 120, 250, 500, 800]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.set_xlabel("days to expiry")
    ax.set_ylabel(label)
    ax.set_title(f"model-free {label} of ln(S_T / F)", loc="left", fontsize=10)
axes[1].set_ylim(-6.4, -0.5)
axes[1].legend(frameon=False, loc="lower right", fontsize=8)
for ax in axes:
    ax.grid(True, color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
fig.suptitle(
    f"SPY options, {stamp}, spot {chain.spot:.2f}", x=0.01, ha="left", fontsize=11, color=INK
)
fig.tight_layout()
fig.savefig(docs / "spy_density.png")
print("wrote docs/img/spy_density.png")
