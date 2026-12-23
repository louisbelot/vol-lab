import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vollab import barrier, core, mc, pde
from vollab import heston_mc as hm
from vollab import rbergomi as rb
from vollab.heston import Heston

h = Heston(v0=0.04, kappa=0.5, theta=0.04, xi=1.0, rho=-0.9)
n_threads = core.hardware_threads()


def best(f, repeat):
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        f()
        times.append(time.perf_counter() - t0)
    return min(times)


def heston(backend, threads=0):
    if backend == "numpy":
        return lambda: hm.terminal(h, 100.0, 10.0, 32, 500_000, seed=1)
    return lambda: core.heston_qe(h, 100.0, 10.0, 32, 500_000, seed=1, threads=threads)


def asian(backend, threads=0):
    args = (100.0, 1.0, 0.05, 0.01, 0.2, 252, 100_000)
    if backend == "numpy":
        return lambda: mc.gbm_averages(*args, seed=1)
    return lambda: core.gbm_averages(*args, seed=1, threads=threads)


def knock(backend, threads=0):
    args = (100.0, 1.0, 0.05, 0.01, 0.2, 90.0, True, 252, 100_000, True)
    if backend == "numpy":
        return lambda: barrier.paths(*args, seed=1)
    return lambda: core.barrier_paths(*args, seed=1, threads=threads)


def rough(backend, threads=0):
    m = rb.RoughBergomi(xi=0.04, eta=1.9, H=0.07, rho=-0.9)
    return lambda: rb.terminal(m, 1.0, 256, 50_000, seed=1, backend=backend, threads=threads)


def put(backend, american):
    return lambda: pde.price(
        50.0,
        50.0,
        5 / 12,
        0.1,
        0.4,
        kind="put",
        american=american,
        nx=400,
        nt=200,
        backend=backend,
    )


rows = [
    ("Heston QE, 500k paths x 32 steps", heston, 3),
    ("Arithmetic Asian, 100k paths x 252 fixings", asian, 3),
    ("Barrier with bridge, 100k paths x 252 steps", knock, 3),
    ("Rough Bergomi, 50k paths x 256 steps", rough, 3),
]
results = []
for name, job, repeat in rows:
    t_np = best(job("numpy"), repeat)
    t_1 = best(job("cpp", 1), repeat)
    t_n = best(job("cpp", 0), repeat)
    results.append((name, t_np, t_1, t_n))
for american in (False, True):
    name = f"{'American' if american else 'European'} put PDE, 400 x 200"
    t_np = best(put("numpy", american), 20)
    t_1 = best(put("cpp", american), 200)
    results.append((name, t_np, t_1, None))

print(f"{'ms':44s} {'numpy':>8s} {'C++ x1':>8s} {f'C++ x{n_threads}':>8s}")
for name, t_np, t_1, t_n in results:
    many = f"{1e3 * t_n:8.1f}" if t_n else " " * 8
    print(f"{name:44s} {1e3 * t_np:8.2f} {1e3 * t_1:8.3f} {many}")

fig, ax = plt.subplots(figsize=(8, 3.8))
labels = [r[0] for r in results]
y = np.arange(len(results))
bars = [
    ("C++, 1 thread", [r[1] / r[2] for r in results], -0.18, "#4c72b0"),
    (
        f"C++, {n_threads} threads",
        [r[1] / r[3] if r[3] else np.nan for r in results],
        0.18,
        "#dd8452",
    ),
]
for label, speedup, dy, color in bars:
    ax.barh(y + dy, np.subtract(speedup, 1.0), 0.34, left=1.0, label=label, color=color)
    for yi, s in zip(y + dy, speedup, strict=True):
        if np.isfinite(s):
            ax.text(s * 1.06, yi, f"{s:.1f}x", va="center", fontsize=8)
ax.set_yticks(y, labels)
ax.invert_yaxis()
ax.set_xscale("log")
ticks = [1, 2, 5, 10, 20, 50, 100, 200]
ax.set_xticks(ticks, [str(t) for t in ticks])
ax.xaxis.set_minor_formatter(plt.NullFormatter())
ax.set_xlim(1, 200)
ax.set_xlabel("speedup over numpy (log scale)")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
fig.savefig(Path(__file__).parents[1] / "docs" / "img" / "core_speed.png", dpi=150)
