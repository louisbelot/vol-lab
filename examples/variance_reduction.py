import time

import matplotlib.pyplot as plt
import numpy as np

from vollab import barrier, lsm, mc, qmc
from vollab import heston_mc as hm
from vollab.heston import Heston

N = 2**16
EURO = dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2)
ASIAN = dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.3, n_fix=64)
DOC = dict(S=100.0, K=100.0, H=90.0, T=1.0, r=0.05, sigma=0.25, n_steps=64, bridge=True)
H3 = Heston(v0=0.09, kappa=1.0, theta=0.09, xi=1.0, rho=-0.3)
HESTON = dict(F=100.0 * np.exp(0.05 * 5.0), K=100.0, T=5.0, D=np.exp(-0.05 * 5.0), n_steps=40)
GBM = lsm.GBM(r=0.06, sigma=0.2)
policy = lsm.fit(GBM, 36.0, 40.0, 1.0, 50, n_paths=100_000, seed=0)

CASES = {
    "European call": {
        "plain": lambda s: mc.european(**EURO, n_paths=16 * N, seed=s),
        "antithetic": lambda s: mc.european(**EURO, n_paths=16 * N, antithetic=True, seed=s),
        "stock control": lambda s: mc.european(**EURO, n_paths=16 * N, control=True, seed=s),
        "both": lambda s: mc.european(
            **EURO, n_paths=16 * N, antithetic=True, control=True, seed=s
        ),
    },
    "Asian call, 64 fixings": {
        "plain": lambda s: mc.arithmetic_asian(**ASIAN, n_paths=N, seed=s),
        "antithetic": lambda s: mc.arithmetic_asian(**ASIAN, n_paths=N, antithetic=True, seed=s),
        "geometric control": lambda s: mc.arithmetic_asian(
            **ASIAN, n_paths=N, control=True, seed=s
        ),
        "RQMC, forward": lambda s: qmc.asian(**ASIAN, n_paths=N // 16, bridge=False, seed=s),
        "RQMC, bridge": lambda s: qmc.asian(**ASIAN, n_paths=N // 16, seed=s),
        "RQMC, bridge + control": lambda s: qmc.asian(
            **ASIAN, n_paths=N // 16, control=True, seed=s
        ),
    },
    "Down-and-out call": {
        "plain": lambda s: barrier.mc(**DOC, n_paths=N, seed=s),
        "antithetic": lambda s: barrier.mc(**DOC, n_paths=N, antithetic=True, seed=s),
        "vanilla control": lambda s: barrier.mc(**DOC, n_paths=N, control=True, seed=s),
        "both": lambda s: barrier.mc(**DOC, n_paths=N, antithetic=True, control=True, seed=s),
    },
    "Heston call, 5 years": {
        "plain": lambda s: hm.european(H3, **HESTON, n_paths=N, seed=s),
        "antithetic": lambda s: hm.european(H3, **HESTON, n_paths=N, antithetic=True, seed=s),
        "forward control": lambda s: hm.european(H3, **HESTON, n_paths=N, control=True, seed=s),
        "both": lambda s: hm.european(
            H3, **HESTON, n_paths=N, antithetic=True, control=True, seed=s
        ),
    },
    "Bermudan put, LSM lower bound": {
        "plain": lambda s: lsm.lower(policy, N, seed=s),
        "stopped European control": lambda s: lsm.lower(policy, N, seed=s, control=True),
    },
    "Bermudan put, duality gap": {
        "plain": lambda s: lsm.gap(policy, 500, 100, seed=s),
        "inner European control": lambda s: lsm.gap(policy, 500, 100, seed=s, control=True),
    },
}

rows = []
for case, techniques in CASES.items():
    base = None
    for name, run in techniques.items():
        times, results = [], []
        for s in range(3):
            t = time.perf_counter()
            results.append(run(s))
            times.append(time.perf_counter() - t)
        res, ms = results[0], 1e3 * float(np.median(times))
        cost = res.stderr**2 * ms
        base = base or (res.stderr**2, cost)
        rows.append((case, name, res, ms, base[0] / res.stderr**2, base[1] / cost))

print("| case | technique | price | stderr | ms | variance ratio | efficiency |")
print("|---|---|---|---|---|---|---|")
for case, name, res, ms, vr, eff in rows:
    cells = [
        case,
        name,
        f"{res.price:.4f}",
        f"{res.stderr:.1e}",
        f"{ms:.1f}",
        f"{vr:.1f}",
        f"{eff:.1f}",
    ]
    print("| " + " | ".join(cells) + " |")

rows = [r for r in rows if r[1] != "plain"]
fig, ax = plt.subplots(figsize=(8, 6.5))
y = np.arange(len(rows))[::-1]
colors = {c: f"C{i}" for i, c in enumerate(CASES)}
ax.barh(y, [r[5] for r in rows], color=[colors[r[0]] for r in rows])
ax.set_yticks(y, [r[1] for r in rows], fontsize=8)
ax.set_xscale("log")
ax.axvline(1.0, color="k", lw=0.8)
ax.set_xlabel("efficiency gain over plain Monte Carlo (variance x time, same path count)")
handles = [plt.Rectangle((0, 0), 1, 1, color=colors[c]) for c in CASES]
ax.legend(handles, list(CASES), fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig("docs/img/variance_reduction.png", dpi=130)
