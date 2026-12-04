import time

import numpy as np

from vollab import core
from vollab import dividends as dv

S, T, r, q = 165.0, 0.6, 0.04, 0.007
QUARTERLY = dv.Dividends.of([0.02, 0.31, 0.52], 1.03)
K = np.arange(140.0, 195.0, 5.0)
SIGMA = 0.25 - 0.4 * np.log(K / S)


def best_of(f, reps):
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        f()
        times.append(time.perf_counter() - t0)
    return 1e3 * min(times)


call = dv.price(S, K, T, r, SIGMA, QUARTERLY, q, "call", n=800)
put = dv.price(S, K, T, r, SIGMA, QUARTERLY, q, "put", n=800)
near = dv.near_forward(call, put, 8)
k, sigma, c, p = K[near], SIGMA[near], call[near], put[near]


def row(backend):
    def lattice(threads):
        return dv.price(S, k, T, r, sigma, QUARTERLY, q, "put", backend=backend, threads=threads)

    one = best_of(lambda: lattice(1), 20)
    many = best_of(lambda: lattice(0), 20)
    borrow = best_of(lambda: dv.implied_borrow(S, k, c, p, T, r, QUARTERLY, backend=backend), 3)
    print(f"{backend:<9}{one:>12.2f} ms{many:>14.2f} ms{borrow:>16.1f} ms")


print(f"{len(k)} strikes, 3 cash dividends, n = 200 steps")
print(f"{'backend':<9}{'lattice, 1 thr':>15}{'lattice, all':>17}{'implied borrow':>19}")
row("numpy")
if core.available():
    row("cpp")
