import numpy as np
import pytest
from scipy.special import ndtr

from vollab import double_barrier as db
from vollab import firstexit as fe

S, SIG = 100.0, 0.2


@pytest.mark.parametrize("mu", [-0.3, 0.0, 0.02, 0.25])
@pytest.mark.parametrize("T", [0.05, 0.5, 2.0])
def test_single_barrier_matches_the_image_series(mu, T):
    down = fe.survival(S, 92.0, np.inf, T, mu, SIG)
    up = fe.survival(S, 0.0, 109.0, T, mu, SIG)
    assert down == pytest.approx(db.no_touch(S, 92.0, 1e5, T, 0.0, SIG, -mu), abs=1e-12)
    assert up == pytest.approx(db.no_touch(S, 1e-3, 109.0, T, 0.0, SIG, -mu), abs=1e-12)


def test_reflection_principle_without_drift():
    T, H = 0.75, 90.0
    sd = SIG * np.sqrt(T)
    expect = 1.0 - 2.0 * ndtr(np.log(H / S) / sd)
    assert fe.survival(S, H, np.inf, T, 0.5 * SIG**2, SIG) == pytest.approx(expect, abs=1e-14)


def test_edge_cases():
    assert fe.survival(S, 101.0, np.inf, 1.0, 0.0, SIG) == 0.0
    assert fe.survival(S, 0.0, 99.0, 1.0, 0.0, SIG) == 0.0
    assert fe.survival(S, 0.0, np.inf, 1.0, 0.0, SIG) == 1.0
    assert fe.survival(S, 90.0, 110.0, 0.0, 0.0, SIG) == 1.0
    assert fe.exit_fraction(S, 1.0, 1e4, 0.5, 0.0, SIG) == pytest.approx(1.0, abs=1e-12)


def test_double_barrier_exit_time_without_drift():
    L, U = 80.0, 125.0
    expect = np.log(U / S) * np.log(S / L) / SIG**2
    got = 15.0 * fe.exit_fraction(S, L, U, 15.0, 0.5 * SIG**2, SIG, n=96)
    assert got == pytest.approx(expect, rel=1e-6)


def test_single_barrier_exit_time_with_drift_towards_it():
    L, mu = 90.0, -0.3
    nu = mu - 0.5 * SIG**2
    expect = np.log(S / L) / -nu
    got = 10.0 * fe.exit_fraction(S, L, np.inf, 10.0, mu, SIG, n=96)
    assert got == pytest.approx(expect, rel=1e-5)


def test_exit_fraction_against_monte_carlo():
    L, U, T, mu = 94.0, 105.0, 0.25, 0.03
    n_paths, n_steps = 40_000, 500
    dt = T / n_steps
    rng = np.random.default_rng(7)
    x = np.full(n_paths, np.log(S))
    tau = np.full(n_paths, T)
    alive = np.ones(n_paths, dtype=bool)
    lo, hi = np.log(L), np.log(U)
    for i in range(n_steps):
        y = x + (mu - 0.5 * SIG**2) * dt + SIG * np.sqrt(dt) * rng.standard_normal(n_paths)
        u = rng.random(n_paths)
        p_lo = np.exp(-2.0 * (x - lo) * (y - lo) / (SIG**2 * dt))
        p_hi = np.exp(-2.0 * (hi - x) * (hi - y) / (SIG**2 * dt))
        hit = alive & ((y <= lo) | (y >= hi) | (u < p_lo + p_hi))
        tau[hit] = (i + 0.5) * dt
        alive &= ~hit
        x = y
    se = tau.std() / np.sqrt(n_paths) / T
    assert fe.exit_fraction(S, L, U, T, mu, SIG) == pytest.approx(tau.mean() / T, abs=4 * se)
    assert fe.survival(S, L, U, T, mu, SIG) == pytest.approx(alive.mean(), abs=0.01)


def test_share_measure_survival_is_the_asset_or_nothing_knockout():
    L, U, T, r, q = 93.0, 108.0, 0.4, 0.045, 0.012
    aon = db.price(S, 1e-9, L, U, T, r, SIG, q)
    expect = aon / (S * np.exp(-q * T))
    assert fe.survival(S, L, U, T, r - q + SIG**2, SIG) == pytest.approx(expect, abs=1e-9)


def test_gamma_averages_the_two_measures():
    L, U, T, r, q = 93.0, 108.0, 0.4, 0.045, 0.012
    g = fe.gamma(S, L, U, T, r, q, SIG)
    a = fe.survival(S, L, U, T, r - q, SIG)
    b = fe.survival(S, L, U, T, r - q + SIG**2, SIG)
    assert g.survival == pytest.approx(0.5 * (a + b), abs=1e-15)
    assert g.survival < g.exit < 1.0


@pytest.mark.parametrize("seed", range(20))
def test_exit_fraction_bounds_survival(seed):
    rng = np.random.default_rng(seed)
    L, U = S * rng.uniform(0.7, 0.99), S * rng.uniform(1.01, 1.4)
    T, mu, sig = rng.uniform(0.02, 2.0), rng.uniform(-0.2, 0.2), rng.uniform(0.08, 0.6)
    p, f = fe.survival(S, L, U, T, mu, sig), fe.exit_fraction(S, L, U, T, mu, sig)
    assert 0.0 <= p <= f <= 1.0
