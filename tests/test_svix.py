from functools import partial

import numpy as np
import pytest

from vollab import bs, fourier, levy, svix, varswap

MERTON = levy.Merton(sigma=0.15, lam=1.0, mu=-0.1, delta=0.1)


def merton_paths(m, T, n_steps, n_paths, seed):
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    drift = -m.exponent(np.array(-1j)).real * dt
    N = rng.poisson(m.lam * dt, (n_steps, n_paths))
    z, zj = rng.standard_normal((2, n_steps, n_paths))
    x = drift + m.sigma * np.sqrt(dt) * z + N * m.mu + m.delta * np.sqrt(N) * zj
    return 100.0 * np.exp(np.vstack([np.zeros(n_paths), np.cumsum(x, axis=0)]))


def test_black_scholes_strip_has_the_variance_swap_bias():
    F, T, sigma, D = 100.0, 0.5, 0.25, 0.98
    K = np.arange(1.0, 600.0, 0.5)
    Q = varswap.otm_strip(
        lambda k, kind: bs.price(D * F, k, T, -np.log(D) / T, sigma, kind=kind), K, F
    )
    bias = 0.25 / (6 * T * F * F)
    assert svix.strip(K, Q, F, T, D) - bias == pytest.approx(np.expm1(sigma**2 * T) / T, rel=1e-8)


def test_from_cf_black_scholes():
    assert svix.from_cf(fourier.bs_cf(0.3, 2.0), 2.0) == pytest.approx(np.expm1(0.18) / 2.0)


def test_strip_matches_cf_under_jumps():
    F, T = 100.0, 0.25
    K = np.arange(0.5, 400.0, 0.25)
    Q = varswap.otm_strip(lambda k, kind: MERTON.price(F, k, T, kind=kind), K, F)
    exact = svix.from_cf(partial(MERTON.cf, T=T), T)
    assert svix.strip(K, Q, F, T) - 0.0625 / (6 * T * F * F) == pytest.approx(exact, rel=1e-7)


def test_strike_between_forward_and_k0():
    F, T, sigma = 101.3, 0.1, 0.2
    K = np.arange(50.0, 200.0, 0.1)
    Q = varswap.otm_strip(lambda k, kind: bs.price(F, k, T, 0.0, sigma, kind=kind), K, F)
    assert svix.strip(K, Q, F, T) == pytest.approx(np.expm1(sigma**2 * T) / T, rel=1e-4)


def test_log_contract_is_vix_squared():
    T = 0.5
    cf = partial(MERTON.cf, T=T)
    K = np.arange(0.5, 400.0, 0.25)
    Q = varswap.otm_strip(lambda k, kind: MERTON.price(100.0, k, T, kind=kind), K, 100.0)
    ref = varswap.strip(K, Q, 100.0, T) - 0.0625 / (6 * T * 1e4)
    assert svix.log_contract(cf, T) == pytest.approx(ref, rel=1e-7)


def test_simple_variance_swap_is_exact_with_jumps_and_discrete_monitoring():
    T, n = 0.25, 12
    F = merton_paths(MERTON, T, n, 400_000, seed=1)
    y = svix.simple_variance(F, T)
    strike = svix.from_cf(partial(MERTON.cf, T=T), T)
    assert abs(y.mean() - strike) < 3 * y.std() / np.sqrt(len(y))


def test_log_variance_swap_misses_the_log_contract_by_the_jump_term():
    m = levy.Merton(sigma=0.15, lam=1.0, mu=-0.2, delta=0.15)
    T, n = 0.25, 12
    y = svix.log_variance(merton_paths(m, T, n, 400_000, seed=2), T)
    se = y.std() / np.sqrt(len(y))
    k1 = m.lam * m.mu - m.exponent(np.array(-1j)).real
    k2 = m.sigma**2 + m.lam * (m.mu**2 + m.delta**2)
    expected = k2 + k1 * k1 * T / n
    assert abs(y.mean() - expected) < 3 * se
    assert expected - svix.log_contract(partial(m.cf, T=T), T) > 10 * se


def test_premium_bound_is_risk_neutral_variance_over_rf():
    S, r, q, sigma, T = 100.0, 0.04, 0.015, 0.2, 0.5
    F, D = S * np.exp((r - q) * T), np.exp(-r * T)
    var_return = (F / S) ** 2 * np.expm1(sigma**2 * T)
    assert svix.premium_bound(np.expm1(sigma**2 * T) / T, S, F, D) * T == pytest.approx(
        D * var_return
    )
