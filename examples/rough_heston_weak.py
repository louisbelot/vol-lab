import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vollab import iv
from vollab import rough_heston as rh

docs = Path(__file__).resolve().parent.parent / "docs" / "img"
INK, GRID = "#52514e", "#e3e2de"
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1f9e6e"

fields = (0.02, 0.3, 0.02 / 0.3, 0.3, -0.7)
bl2 = {
    2: (np.array([0.76733, 3.2294]), np.array([0.05, 8.7171])),
    3: (np.array([0.55543, 1.1110, 6.0858]), np.array([0.033333, 2.2416, 46.831])),
}
paper = {
    ("weak", 2): [25.10, 15.94, 7.161, 2.397, 0.666, 0.178, 0.053, 0.020],
    ("weak", 3): [32.36, 25.50, 16.58, 8.813, 3.544, 1.068, 0.282, 0.062],
    ("euler", 2): [17.95, 14.86, 13.92, 12.14, 9.671, 6.774, 4.162, 2.255],
}
Ms = [1, 2, 4, 8, 16, 32, 64, 128]
chunk, n_chunks = 250_000, 8


def smile_error(lift, T, K, want, M, scheme):
    P = np.zeros(len(K))
    for i in range(n_chunks):
        X, _ = lift.simulate(T, M, chunk, seed=100 + i, scheme=scheme)
        P += np.maximum(np.exp(X)[:, None] - K, 0.0).mean(0) / n_chunks
    return 100 * np.abs(iv.implied_vol(P, 1.0, K, T, 0.0) / want - 1).max()


T = 1.0
K = np.exp(np.linspace(-0.1, 0.05, 16))
table = {}
for scheme, n in paper:
    lift = rh.LiftedHeston(*fields, *bl2[n], 2000)
    want = iv.implied_vol(lift.price(1.0, K, T, N=1024), 1.0, K, T, 0.0)
    table[scheme, n] = [smile_error(lift, T, K, want, M, scheme) for M in Ms]

print("rough Heston H = 0.1, BL2 lifts, T = 1, 16 strikes, 2M paths")
print("largest relative vol error (%) against the lift's own Fourier price")
print("   M   weak N=2 (paper)    weak N=3 (paper)    euler N=2 (paper)")
for i, M in enumerate(Ms):
    cells = [f"{table[key][i]:7.3f} ({paper[key][i]:6.3f})" for key in paper]
    print(f"{M:4d}   " + "   ".join(cells))

T, days = 0.25, 63
lo, hi = np.log(0.85), np.log(1.1)
names = ["put 95", "down-out put 100/85", "up-out call 100/110"]
lifts = {n: rh.LiftedHeston(*fields, *rh.kernel_fit(0.1, n, T, "l1"), 4000) for n in (2, 3, 4, 6)}

print(f"\nL1 lifts fitted on [0, {T}]: ATM put bias against Fourier, bp (z-score), 1M paths")
print(" n   largest node    1/day          4/day          16/day         64/day")
for n, lift in lifts.items():
    want = lift.price(1.0, np.array([1.0]), T, kind="put", N=1024)[0]
    cells = []
    for per in (1, 4, 16, 64):
        X = lift.monitored(T, days * per, 1_000_000, every=per, seed=3, backend="cpp")[0]
        P = np.maximum(1.0 - np.exp(X), 0.0)
        bias, se = 1e4 * (P.mean() - want), 1e4 * P.std() / 1e3
        cells.append(f"{bias:6.2f} ({bias / se:5.1f})")
    print(f"{n:2d}  {lift.x[-1]:12.0f}   " + "  ".join(cells))


def payoffs(X, mn, mx):
    S = np.exp(X)
    return np.c_[
        np.maximum(0.95 - S, 0.0),
        np.maximum(1.0 - S, 0.0) * (mn > lo),
        np.maximum(S - 1.0, 0.0) * (mx < hi),
    ]


def weak(lift, per, n_paths=2_000_000):
    X, mn, mx, _ = lift.monitored(T, days * per, n_paths, every=per, seed=7, backend="cpp")
    P = payoffs(X, mn, mx)
    return P.mean(0), P.std(0) / np.sqrt(n_paths)


def euler(lift, per, n_paths=1_000_000, chunk=200_000):
    out = []
    for i in range(n_paths // chunk):
        mn, mx = np.zeros(chunk), np.zeros(chunk)
        for k, (X, _) in enumerate(lift.steps(T, days * per, chunk, 7 + i), 1):
            if k % per == 0:
                mn, mx = np.minimum(mn, X), np.maximum(mx, X)
        out.append(payoffs(X, mn, mx))
    P = np.concatenate(out)
    return P.mean(0), P.std(0) / np.sqrt(n_paths)


grids = {
    ("weak", 3): [1, 2, 4, 8, 16, 32],
    ("weak", 6): [1, 2, 4, 8, 16, 32],
    ("euler", 6): [1, 4, 16],
}
print("\nrough Heston barriers, 3 months, daily monitoring, bp of spot (se)")
runs = {}
for (scheme, n), grid in grids.items():
    lift = lifts[n]
    put = lift.price(1.0, np.array([0.95]), T, kind="put", N=1024)[0]
    print(f"{scheme} on the {n}-factor L1 lift, Fourier put 95 {1e4 * put:.2f}")
    for per in grid:
        t0 = time.time()
        runs[scheme, n, per] = (weak if scheme == "weak" else euler)(lift, per)
        mean, se = runs[scheme, n, per]
        cells = "  ".join(f"{1e4 * m:7.2f} ({1e4 * s:4.2f})" for m, s in zip(mean, se, strict=True))
        print(f"  {per:2d}/day  {cells}  {time.time() - t0:5.0f}s", flush=True)

fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
style = {("weak", 2): BLUE, ("weak", 3): GREEN, ("euler", 2): ORANGE}
for key, color in style.items():
    label = f"{key[0]} N={key[1]}"
    a.plot(Ms, table[key], "o-", color=color, label=label, lw=1.6, ms=4)
    a.plot(Ms, paper[key], "o", mfc="none", color=color, ms=7, mew=1.0)
a.plot([], [], "o", mfc="none", color=INK, label="Bayer-Breneis Table 2")
a.set_xscale("log", base=2)
a.set_yscale("log")
a.set_xlabel("time steps M (T = 1)")
a.set_ylabel("largest relative vol error, %")
a.set_title("European smile, BL2 lifts", color=INK, fontsize=11)
a.legend(frameon=False, fontsize=9)

colors = {("weak", 3): GREEN, ("weak", 6): BLUE, ("euler", 6): ORANGE}
for key, grid in grids.items():
    m = np.array([1e4 * runs[(*key, p)][0][1] for p in grid])
    s = np.array([1e4 * runs[(*key, p)][1][1] for p in grid])
    label = f"{key[0]}, {key[1]} factors"
    b.errorbar(grid, m, 2 * s, fmt="o-", color=colors[key], label=label, capsize=3, ms=4)
b.set_xscale("log", base=2)
b.set_xticks([1, 2, 4, 8, 16, 32], ["1", "2", "4", "8", "16", "32"])
b.set_xlabel("time steps per monitoring day")
b.set_ylabel("price, bp of spot")
b.set_title("down-and-out put 100/85, 3 months, L1 lifts", color=INK, fontsize=11)
b.legend(frameon=False, fontsize=9)
for ax in (a, b):
    ax.grid(True, color=GRID, lw=0.6)
    ax.tick_params(colors=INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
fig.tight_layout()
fig.savefig(docs / "rough_heston_weak.png", dpi=130)
