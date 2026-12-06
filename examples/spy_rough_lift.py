import time
import warnings

import numpy as np

from vollab import calib, chains, rates, surface
from vollab import rough_pade as rp

warnings.simplefilter("ignore", RuntimeWarning)
DELTA = (0.05, 0.95)

chain = chains.load_snapshot(chains.snapshots("SPY")[-1])
curve = rates.bill_curve(chain.time.date(), max_age=np.inf)
smiles = sorted(surface.surface(chain, rate=curve, american=True), key=lambda s: s.T)
picked = []
for d in (9, 13, 20, 27, 34, 47, 69, 104):
    i = min(range(len(smiles)), key=lambda i: abs(smiles[i].T * 365 - d))
    if i not in picked:
        picked.append(i)
short = [smiles[i] for i in picked]
print(f"SPY {chain.time:%Y-%m-%d %H:%M} UTC, {len(short)} expiries, exponential xi curve")


def rmse(m, s):
    ok = surface.delta_band(s, DELTA)
    wt = surface.vol_weights(s)[ok]
    err = np.nan_to_num(calib.model_vols(m, s.F, s.K[ok], s.T)) - s.iv[ok]
    return 100 * np.sqrt(np.sum(wt * err**2) / wt.sum())


def per_call(m, reps=20):
    u = np.linspace(0.1, 60.0, 256)
    t0 = time.perf_counter()
    for _ in range(reps):
        m.cf(u, short[-1].T)
    return 1e3 * (time.perf_counter() - t0) / reps


makers = {
    "Pade": dict(),
    "lift 2, L1": dict(lift=2, norm="l1"),
    "lift 3, L1": dict(lift=3, norm="l1"),
    "lift 3, L2": dict(lift=3, norm="l2"),
    "lift 4, L1": dict(lift=4, norm="l1"),
}
fits = {}
print(f"\n{'pricer':12s} {'fit s':>6s} {'ms/cf':>6s}  parameters")
for name, kw in makers.items():
    if kw:
        rp.kernel_table(kw["lift"], kw["norm"])
    t0 = time.perf_counter()
    m = rp.calibrate(short, "exponential", DELTA, **kw)
    took = time.perf_counter() - t0
    fits[name] = m
    params = f"lam={m.lam:.3g} nu={m.nu:.3g} rho={m.rho:.3g} H={m.H:.3g}"
    print(f"{name:12s} {took:6.1f} {per_call(m):6.2f}  {params}")

print("\nspread-weighted vol RMSE (points) between 5 and 95 delta")
print("days " + "".join(f"{name:>12s}" for name in fits))
table = {name: [rmse(m, s) for s in short] for name, m in fits.items()}
for j, s in enumerate(short):
    print(f"{s.T * 365:4.0f} " + "".join(f"{table[name][j]:12.2f}" for name in fits))
print("all  " + "".join(f"{np.sqrt(np.mean(np.square(v))):12.2f}" for v in table.values()))

print("\nlifted fit repriced by the rough model (Pade) at the same parameters")
print("name          RMSE   worst vol gap to the lift (points)")
for name, m in fits.items():
    if name == "Pade":
        continue
    r = rp.RoughHestonPade(m.xi, m.lam, m.nu, m.rho, m.H)
    gap = max(
        np.abs(calib.model_vols(r, s.F, s.K, s.T) - calib.model_vols(m, s.F, s.K, s.T))[
            surface.delta_band(s, DELTA)
        ].max()
        for s in short
    )
    total = np.sqrt(np.mean([rmse(r, s) ** 2 for s in short]))
    print(f"{name:12s} {total:5.2f}   {100 * gap:.3f}")
