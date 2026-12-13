import numpy as np

from vollab import calib, iv
from vollab import rough_heston as rh

rough = rh.RoughHeston(0.02, 0.3, 0.02, 0.3, -0.7, 0.1, 4000)
fields = (rough.v0, rough.lam, rough.theta, rough.nu, rough.rho)
T, days, n_paths = 0.25, 63, 4_000_000
K = np.exp(np.linspace(-0.15, 0.1, 11))
want = calib.model_vols(rough, 1.0, K, T, 1024)


def worst(vols):
    return 100 * np.abs(vols / want - 1).max()


def mc_vols(lift, per):
    X = lift.monitored(T, days * per, n_paths, every=per, seed=11, backend="cpp")[0]
    S = np.exp(X)[:, None]
    otm = np.where(K < 1.0, np.maximum(K - S, 0.0), np.maximum(S - K, 0.0)).mean(0)
    return iv.implied_vol(np.where(K < 1.0, otm + 1.0 - K, otm), 1.0, K, T, 0.0)


print(f"rough Heston H = 0.1, T = {T}, 11 strikes, L1 lifts with a cap on the largest node")
print("largest relative vol error (%) against the rough model; weak scheme, 4M paths")
print(" n     cap   largest  L1 err   lift    1/day   4/day")
for n in (3, 4, 6):
    for cap in (None, 2000.0, 500.0, 200.0, 100.0):
        c, x = rh.kernel_fit(rough.H, n, T, "l1", cap)
        lift = rh.LiftedHeston(*fields, c, x, 4000)
        row = [worst(calib.model_vols(lift, 1.0, K, T, 1024))]
        row += [worst(mc_vols(lift, per)) for per in (1, 4)]
        err = rh.kernel_l1(rough.H, c, x, T)
        label = "none" if cap is None else f"{cap:.0f}"
        print(
            f"{n:2d}  {label:>6s}  {x.max():8.0f}  {err:6.4f}  "
            + "  ".join(f"{v:6.3f}" for v in row)
        )
