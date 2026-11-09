import datetime as dt
from dataclasses import astuple

import numpy as np

from vollab import calib, chains, heston, levy, rates, surface
from vollab import rough_heston as rh

DELTA = (0.05, 0.95)
sessions = {}
for path in chains.snapshots("SPY"):
    chain = chains.load_snapshot(path)
    sessions[(chain.time - dt.timedelta(hours=10)).date()] = chain


def rmse(m, s):
    ok = surface.delta_band(s, DELTA)
    wt = surface.vol_weights(s)[ok]
    err = np.nan_to_num(calib.model_vols(m, s.F, s.K[ok], s.T)) - s.iv[ok]
    return 100 * np.sqrt(np.sum(wt * err**2) / wt.sum())


def bates(short):
    h = heston.calibrate(short, delta=DELTA)
    lo, hi = heston.BOUNDS
    tries = [
        calib.fit(
            lambda x: levy.Bates(*x),
            [*astuple(h), *j],
            ([*lo, 0.0, -0.6, 0.01], [*hi, 20.0, 0.2, 0.6]),
            short,
            DELTA,
        )
        for j in [(0.5, -0.1, 0.1), (0.1, -0.3, 0.1), (2.0, -0.05, 0.05)]
    ]
    return min(tries, key=lambda m: sum(rmse(m, s) ** 2 for s in short))


rows = []
for chain in sessions.values():
    curve = rates.bill_curve(chain.time.date(), max_age=np.inf)
    smiles = sorted(surface.surface(chain, rate=curve, american=True), key=lambda s: s.T)
    picked = []
    for d in (9, 13, 20, 27, 34, 47, 69, 104):
        i = min(range(len(smiles)), key=lambda i: abs(smiles[i].T * 365 - d))
        if i not in picked:
            picked.append(i)
    short = [smiles[i] for i in picked]
    b = bates(short)
    m = rh.calibrate_xi(short, delta=DELTA)
    j = rh.calibrate_xi(short, jumps=(0.3, -0.2, 0.2), delta=DELTA, start=m)
    err = [np.mean([rmse(x, s) for s in short]) for x in (b, m, j)]
    rows.append((chain, short, m, j, err))
    print(f"{chain.time:%Y-%m-%d %H:%M} done", flush=True)

print("\nrough Heston on a fitted forward variance curve, without and with Merton jumps")
print(
    "quotes (UTC)       days     H    nu   rho   lam  |    H    nu   rho   lam  rate    mu  delta"
)
for chain, short, m, j, _ in rows:
    c = j.model
    print(
        f"{chain.time:%Y-%m-%d %H:%M}  {short[0].T * 365:3.0f}-{short[-1].T * 365:3.0f}"
        f"  {m.H:.2f}  {m.nu:.2f}  {m.rho:.2f}  {m.lam:4.1f}  |"
        f"  {c.H:.2f}  {c.nu:.2f}  {c.rho:.2f}  {c.lam:4.1f}"
        f"  {j.lam:.2f}  {j.mu:.2f}  {j.delta:.2f}"
    )
print("\nmean spread-weighted vol RMSE over the expiries (points)")
print("quotes (UTC)        Bates  rough xi  + jumps")
for chain, _, _, _, err in rows:
    print(f"{chain.time:%Y-%m-%d %H:%M}  {err[0]:6.2f}  {err[1]:8.2f}  {err[2]:7.2f}")
