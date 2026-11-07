from dataclasses import replace

import numpy as np
import pytest

from vollab import bergomi as bg
from vollab import surface, varswap

KERNELS = [
    bg.OneFactor(eta=0.75, H=-0.36),
    bg.TwoFactor(eta=0.43, H=-0.5, eta_l=0.98),
    bg.PathDependent(eta=0.026, H=-1.28),
]
IDS = ["one", "two", "path"]


def exp_cov(factors, s, t):
    lo = np.minimum(s, t)
    out = 0.0
    for a in factors:
        for b in factors:
            ca, cb = a.eta * a.eps ** (a.H - 0.5), b.eta * b.eps ** (b.H - 0.5)
            la, lb = a.decay, b.decay
            out = out + ca * cb * np.exp(-la * s - lb * t) * np.expm1((la + lb) * lo) / (la + lb)
    return out


@pytest.mark.parametrize("K", [KERNELS[0], KERNELS[1]], ids=IDS[:2])
def test_grid_covariance_matches_the_exponential_closed_form(K):
    T, n = 0.2, 48
    t = np.arange(n) * T / n
    factors = K.factors if isinstance(K, bg.TwoFactor) else (K,)
    ref = exp_cov(factors, t[:, None], t[None, :])
    g = bg.grid(K, T, n)
    assert np.abs(g.cov - ref).max() <= 1e-13 * np.abs(ref).max()


def test_path_dependent_grid_matches_closed_forms():
    K = KERNELS[2]
    T, n = 0.1, 40
    t = np.arange(n) * T / n
    g = bg.grid(K, T, n)
    a = K.H + 0.5
    var = K.eta**2 * ((t + K.eps) ** (2 * K.H) - K.eps ** (2 * K.H)) / (2 * K.H)
    xw = K.eta * ((t + K.eps) ** a - K.eps**a) / a
    assert np.diag(g.cov) == pytest.approx(var, rel=1e-12, abs=1e-15)
    assert g.load.sum(axis=1) * np.sqrt(g.dt) == pytest.approx(xw, rel=1e-12, abs=1e-15)


@pytest.mark.parametrize("K", KERNELS, ids=IDS)
def test_grid_factor_reproduces_the_covariance(K):
    g = bg.grid(K, 0.08, 64)
    scale = np.abs(g.cov).max()
    assert np.abs(g.load @ g.load.T + g.root @ g.root - g.cov).max() < 1e-13 * scale
    assert np.linalg.eigvalsh(g.cov - g.load @ g.load.T).min() > -1e-13 * scale
    assert np.all(np.triu(g.load) == 0.0)


@pytest.mark.parametrize("K", KERNELS, ids=IDS)
def test_spot_and_variance_are_unbiased(K):
    fv = varswap.ForwardVariance(np.array([0.03, 0.06, 0.12]), np.array([0.0006, 0.0015, 0.0033]))
    m = bg.Bergomi(fv, -0.7, K)
    T, n = 0.12, 48
    p = bg.terminal(m, T, n, 100_000, antithetic=True, seed=7)
    qv = float(np.sum(fv(np.arange(n) * T / n)) * T / n)
    for x, ref in ((np.exp(p.log_s), 1.0), (np.exp(p.log_s1), 1.0), (p.qv, qv)):
        assert abs(x.mean() - ref) < 4 * x.std() / np.sqrt(len(x))


def test_without_vol_of_vol_the_smile_is_flat_at_the_grid_variance():
    fv = varswap.ForwardVariance(np.array([0.05, 0.2]), np.array([0.002, 0.012]))
    m = bg.Bergomi(fv, 0.0, bg.OneFactor(eta=0.0, H=0.1))
    T, n = 0.15, 30
    r = bg.smile(m, [0.9, 1.0, 1.1], T, n, 2_000, seed=1)
    vol = np.sqrt(np.sum(fv(np.arange(n) * T / n)) / n)
    assert r.iv == pytest.approx(vol, rel=1e-9)
    assert np.all(r.stderr < 1e-12)


def ou_smile(m, k, T, n, n_paths, seed):
    K = m.kernel
    dt, lam, c = T / n, K.decay, K.eta * K.eps ** (K.H - 0.5)
    a = np.exp(-lam * dt)
    cw = c * -np.expm1(-lam * dt) / lam
    ve = c * c * -np.expm1(-2 * lam * dt) / (2 * lam)
    L = np.linalg.cholesky([[dt, cw], [cw, ve]])
    rng = np.random.default_rng(seed)
    X = np.zeros(n_paths)
    var = 0.0
    log_s = np.zeros(n_paths)
    for _ in range(n):
        z = rng.standard_normal((3, n_paths))
        dW, e = L[0, 0] * z[0], L[1, 0] * z[0] + L[1, 1] * z[1]
        V = m.xi * np.exp(X - 0.5 * var)
        dZ = m.rho * dW + np.sqrt((1 - m.rho**2) * dt) * z[2]
        log_s += np.sqrt(V) * dZ - 0.5 * V * dt
        X = a * X + e
        var = a * a * var + ve
    S = np.exp(log_s)
    pay = np.maximum(np.where(k < 0, np.exp(k) - S[:, None], S[:, None] - np.exp(k)), 0.0)
    return pay.mean(axis=0), pay.std(axis=0, ddof=1) / np.sqrt(n_paths)


def test_one_factor_matches_an_exact_ou_recursion():
    m = bg.Bergomi(0.04, -0.7, bg.OneFactor(eta=0.75, H=-0.36))
    k = np.array([-0.15, -0.05, 0.0, 0.05])
    T, n = 0.08, 32
    ref, ref_se = ou_smile(m, k, T, n, 200_000, 11)
    got = bg.smile(m, np.exp(k), T, n, 200_000, seed=12, estimator="base", antithetic=False)
    assert np.all(np.abs(got.price - ref) < 4 * np.hypot(got.stderr, ref_se))


def test_skew_formula_matches_published_limits():
    eta, H, rho = 1.9, 0.07, -0.9

    def rough(u):
        return eta * np.sqrt(2 * H) * u ** (H - 0.5)

    T = np.array([0.02, 0.25, 1.0])
    ref = rho * eta * np.sqrt(2 * H) * T ** (H - 0.5) / (2 * (H + 0.5) * (H + 1.5))
    assert bg.atm_skew(rough, rho, T) == pytest.approx(ref, rel=1e-6)
    K = bg.OneFactor(eta=0.75, H=-0.36)
    assert bg.atm_skew(K, -0.7, 1e-7) == pytest.approx(
        -0.7 * 0.75 * K.eps ** (K.H - 0.5) / 4, rel=1e-5
    )


@pytest.mark.parametrize("K", KERNELS, ids=IDS)
def test_simulated_skew_matches_the_first_order_expansion(K):
    small = replace(K, eta=K.eta / 10, **({"eta_l": K.eta_l / 10} if "eta_l" in K.free else {}))
    m = bg.Bergomi(0.04, -0.7, small)
    T, n = 0.05, 64
    k = np.linspace(-0.01, 0.01, 9)
    r = bg.smile(m, np.exp(k), T, n, 200_000, seed=5)
    got = np.polyfit(k, r.iv, 2)[1]
    assert got == pytest.approx(bg.atm_skew(small, -0.7, T) * (1 - 1 / n), rel=0.01)


def synthetic(m, seed, n_paths=20_000):
    out = []
    for i, T in enumerate((0.03, 0.08, 0.2)):
        k = np.linspace(-2.0, 1.5, 9) * 0.2 * np.sqrt(T)
        K = 100.0 * np.exp(k)
        iv = bg.smile(m, np.exp(k), T, 32, n_paths, seed=seed + i).iv
        out.append(
            surface.Smile(
                np.datetime64("2027-01-01"), T, 100.0, 1.0, K, iv, iv - 0.005, iv + 0.005, K, K
            )
        )
    return out


@pytest.mark.parametrize("K", KERNELS, ids=IDS)
def test_calibration_recovers_parameters_on_common_random_numbers(K):
    truth = bg.Bergomi(0.04, -0.7, K)
    start = replace(K, **{f: getattr(K, f) * 1.3 for f in K.free})
    got = bg.calibrate(synthetic(truth, 0), 0.04, start, rho=-0.5, n_steps=32, seed=0)
    want = [getattr(K, f) for f in K.free] + [truth.rho]
    have = [getattr(got.kernel, f) for f in K.free] + [got.rho]
    assert have == pytest.approx(want, rel=1e-3)


def test_rejects_bad_input():
    with pytest.raises(ValueError, match="H"):
        bg.OneFactor(eta=1.0, H=0.6)
    with pytest.raises(ValueError, match="eps"):
        bg.PathDependent(eta=1.0, H=0.1, eps=0.0)
    with pytest.raises(ValueError, match="rho"):
        bg.Bergomi(0.04, -1.2, KERNELS[0])
    with pytest.raises(ValueError, match="estimator"):
        bg.smile(bg.Bergomi(0.04, 0.0, KERNELS[0]), [1.0], 0.1, 4, 100, estimator="turbo")
