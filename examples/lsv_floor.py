import time

import numpy as np

from vollab import lsv
from vollab.heston import Heston

H = Heston(0.06, 8.6, 0.05, 2.2, -0.76)
T = 0.228
t = lsv.time_grid(T, 8 * 83)
SLICES = (40, 160, 330, 500, 663)
cache = {}


def lv(tm, k):
    key = round(tm, 12)
    if key not in cache:
        cache[key] = H.local_variance(k, tm)
    return cache[key]


feller = 2 * H.kappa * H.theta / H.xi**2
print(f"Heston base and target {H}, Feller ratio 2 kappa theta / xi^2 = {feller:.2f}")
print(f"{len(t) - 1} steps, 200,000 particles, conditional estimator, seeds 1 and 2")
print("leverage should be 1; RMS and mean of L - 1 on 21 points within 1.5 sd, five slices")
t0 = time.perf_counter()
for floor in ("silverman", "width"):
    for smooth in (0.05, 0.1, 0.2, 0.4, 0.8):
        rms, mean = [], []
        for seed in (1, 2):
            kw = dict(seed=seed, estimator="conditional", smooth=smooth, floor=floor)
            lev = lsv.calibrate(H, lv, t, 200_000, backend="cpp", **kw)
            for i in SLICES:
                sd = np.sqrt(H.v0 * lev.t[i])
                d = lev(i, np.linspace(-1.5 * sd, 1.5 * sd, 21)) - 1.0
                rms.append(np.sqrt(np.mean(d * d)))
                mean.append(d.mean())
        worst = mean[int(np.argmax(np.abs(mean)))]
        print(
            f"  {floor:<10} smooth {smooth:4.2f}  rms {np.mean(rms):.4f}  "
            f"worst slice {np.max(rms):.4f}  mean {np.mean(mean):+.4f}  worst mean {worst:+.4f}"
        )
print(f"{time.perf_counter() - t0:.0f} s")
