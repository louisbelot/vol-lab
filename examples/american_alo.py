import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vollab import alo, american, bs

BLUE, ORANGE, GREY, GRID, INK = "#2a78d6", "#eb6834", "#8a8984", "#e3e2de", "#52514e"
SHADES = ["#9ec5f0", "#5f9fe3", "#2a78d6", "#174f94"]
docs = Path(__file__).resolve().parent.parent / "docs" / "img"

rng = np.random.default_rng(7)
n_opt = 400
T = rng.uniform(0.05, 3.0, n_opt)
r = rng.uniform(0.005, 0.1, n_opt)
q = rng.uniform(0.0, 0.1, n_opt)
sigma = rng.uniform(0.1, 0.6, n_opt)
S = 100.0 * rng.uniform(0.8, 1.2, n_opt)
K = 100.0

fine = dict(n=32, h=0.0625, tol=1e-13, m=400)
ref = np.array(
    [
        float(alo.price(*a, K, t, rr, sg, qq, **fine))
        for *a, t, rr, sg, qq in zip(S, T, r, sigma, q, strict=True)
    ]
)
euro = bs.price(S, K, T, r, sigma, q, "put")
live = ref - np.maximum(K - S, 0.0) > 1e-6
print(f"{n_opt} puts, {live.sum()} not exercised at once, mean premium {np.mean(ref - euro):.4f}")


def per_option(f, reps=3):
    best = np.inf
    for _ in range(reps):
        t0 = time.perf_counter()
        out = f()
        best = min(best, time.perf_counter() - t0)
    return out, best / n_opt


def rmse(px):
    return float(np.sqrt(np.mean((px - ref)[live] ** 2)))


rows = []
for n, h, m in [(4, 1.0, 4), (6, 0.5, 6), (8, 0.5, 8), (12, 0.25, 12), (16, 0.25, 64)]:
    px, t = per_option(
        lambda n=n, h=h, m=m: np.array(
            [
                float(alo.price(s, K, tt, rr, sg, qq, n=n, h=h, m=m))
                for s, tt, rr, sg, qq in zip(S, T, r, sigma, q, strict=True)
            ]
        )
    )
    rows.append(("ALO", f"n={n}, h={h}, m={m}", rmse(px), t))
for steps in [101, 301, 1001, 3001, 10001]:
    px, t = per_option(
        lambda steps=steps: np.concatenate(
            [
                american.lr_pair(
                    S[i : i + 20],
                    K,
                    T[i : i + 20],
                    r[i : i + 20],
                    sigma[i : i + 20],
                    q[i : i + 20],
                    "put",
                    steps,
                )[0]
                for i in range(0, n_opt, 20)
            ]
        ),
        1,
    )
    rows.append(("tree", f"{steps} steps", rmse(px), t))

print(f"{'method':<6} {'settings':<22} {'RMSE':>9} {'us/option':>10}")
for kind, label, e, t in rows:
    print(f"{kind:<6} {label:<22} {e:9.2e} {t * 1e6:10.1f}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
ax = axes[0]
tau = np.linspace(0.0, 3.0, 400)
for qq, color in zip([0.0, 0.02, 0.05, 0.08], SHADES, strict=True):
    b = alo.solve(3.0, 0.05, qq, 0.25)
    ax.plot(tau, 100 * b(tau), color=color, lw=1.6, label=f"q = {qq:.0%}")
    ax.axhline(100 * alo.perpetual(0.05, qq, 0.25), color=color, lw=0.8, ls=":")
ax.set_xlabel("time to expiry (years)")
ax.set_ylabel("exercise boundary (K = 100)")
ax.set_title(
    "put exercise boundary, r = 5%, sigma = 0.25 (dotted: perpetual)", loc="left", fontsize=10
)
ax.legend(frameon=False, loc="upper right")

ax = axes[1]
for kind, color, marker in (("ALO", BLUE, "o"), ("tree", ORANGE, "s")):
    pts = [(t, e, label) for k, label, e, t in rows if k == kind]
    ax.plot(
        [p[0] * 1e6 for p in pts],
        [p[1] for p in pts],
        marker=marker,
        color=color,
        lw=1.5,
        ms=4,
        label="Andersen-Lake-Offengenden" if kind == "ALO" else "Leisen-Reimer tree",
    )
    for t, e, label in pts:
        ax.annotate(
            label.split(",")[0],
            (t * 1e6, e),
            textcoords="offset points",
            xytext=(5, 4),
            fontsize=7,
            color=INK,
        )
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("microseconds per option")
ax.set_ylabel("RMSE against a converged ALO price")
ax.set_title(f"{live.sum()} random puts, error against cost", loc="left", fontsize=10)
ax.legend(frameon=False, loc="upper right")
for ax in axes:
    ax.grid(True, color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
fig.tight_layout()
fig.savefig(docs / "american_alo.png")
print("wrote docs/img/american_alo.png")
