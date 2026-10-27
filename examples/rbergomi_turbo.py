import time

import numpy as np

from vollab import rbergomi as rb

T, n_steps, n_paths, reps = 0.25, 312, 2_000, 200
cases = {
    -0.9: ([-0.1787, 0.0, 0.1041], [0.2961, 0.2061, 0.1576]),
    0.0: ([-0.1475, 0.0, 0.1656], [0.2417, 0.2173, 0.2466]),
}
estimators = {
    "base": dict(estimator="base", antithetic=False),
    "antithetic": dict(estimator="base", antithetic=True),
    "mixed": dict(estimator="mixed", antithetic=True),
}

print(f"T = {T}, {n_steps} steps, {n_paths} paths per estimate, {reps} estimates each")
print(f"{'rho':>5s} {'estimator':11s} {'10P':>6s} {'ATM':>6s} {'10C':>6s} {'ms':>6s} {'psi2':>7s}")
for rho, (k, ref) in cases.items():
    m = rb.RoughBergomi(xi=0.235**2, eta=1.9, H=0.07, rho=rho)
    psi = {}
    for name, kw in estimators.items():
        ivs = np.empty((reps, len(k)))
        t0 = time.perf_counter()
        for i in range(reps):
            ivs[i] = rb.smile(
                m, np.exp(k), T, n_steps, n_paths, seed=i, backend="cpp", threads=1, **kw
            ).iv
        ms = 1e3 * (time.perf_counter() - t0) / reps
        err = 100 * np.sqrt(np.mean((ivs - ref) ** 2, axis=0))
        psi[name] = ms * np.mean(err**2)
        print(
            f"{rho:5.1f} {name:11s} "
            + " ".join(f"{e:6.2f}" for e in err)
            + f" {ms:6.2f} {psi[name]:7.2f}"
        )
    print(f"      base / mixed runtime-adjusted error ratio: {psi['base'] / psi['mixed']:.1f}")
