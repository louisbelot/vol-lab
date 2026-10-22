import numpy as np
import pytest
import synthetic

from vollab import essvi, ssvi

T_KNOTS = np.array([0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0])
RHO = np.array([-0.85, -0.8, -0.72, -0.65, -0.6, -0.55, -0.5])


def random_surface(seed):
    rng = np.random.default_rng(seed)
    n = len(T_KNOTS)
    rho = rng.uniform(-0.95, 0.6, n)
    theta1 = rng.uniform(1e-4, 5e-3)
    a = rng.uniform(0.0, 0.03, n - 1)
    c = rng.uniform(0.0, 1.0, n)
    return essvi.build(T_KNOTS, rho, theta1, a, c)


def truth():
    return essvi.build(
        T_KNOTS, RHO, 0.0006, [0.001, 0.002, 0.004, 0.006, 0.012, 0.025], np.full(7, 0.7)
    )


def test_slice_is_the_same_curve():
    s = truth()
    k = np.linspace(-1.5, 0.8, 41)
    for T in (0.01, 0.03, 0.3, 1.0, 3.0):
        np.testing.assert_allclose(s.slice(T).w(k), s.w(k, T), rtol=1e-12)
    np.testing.assert_allclose(s.w(0.0, T_KNOTS), s.theta, rtol=1e-13)


def test_knots_are_reproduced():
    s = truth()
    for T, th, r, p in zip(s.T, s.theta, s.rho, s.psi, strict=True):
        sl = s.slice(T)
        assert sl.rho == pytest.approx(r, rel=1e-12)
        assert sl.w(0.0) == pytest.approx(th, rel=1e-12)
        assert sl.b * 2.0 == pytest.approx(p, rel=1e-12)


def test_constant_rho_matches_ssvi_at_the_knots():
    s = ssvi.SSVI(T_KNOTS, np.array([1, 2.5, 5, 12, 25, 50, 100]) * 1e-3, -0.6, 1.2, 0.4)
    e = essvi.from_ssvi(s)
    k = np.linspace(-2, 1, 31)
    for T in T_KNOTS:
        np.testing.assert_allclose(e.w(k, T), s.w(k, T), rtol=1e-13)


def test_short_end_scales_the_first_slice():
    s = truth()
    k = np.linspace(-1, 0.5, 21)
    for lam in (0.1, 0.5, 0.9):
        np.testing.assert_allclose(s.w(k, lam * T_KNOTS[0]), lam * s.w(k, T_KNOTS[0]), rtol=1e-13)


def test_long_end_keeps_psi_and_rho():
    s = truth()
    sl = s.slice(4.0)
    assert sl.w(0.0) == pytest.approx(2.0 * s.theta[-1])
    assert 2.0 * sl.b == pytest.approx(s.psi[-1])
    assert sl.rho == pytest.approx(s.rho[-1])


@pytest.mark.parametrize("seed", range(12))
def test_any_free_point_is_free_of_static_arbitrage(seed):
    s = random_surface(seed)
    k = np.linspace(-4, 4, 2001)
    T = np.concatenate([np.linspace(0.002, 3.0, 400), T_KNOTS])
    for t in T:
        assert s.slice(t).g(k).min() > -1e-10
    T.sort()
    w = s.w(k[None, :], T[:, None])
    assert np.diff(w, axis=0).min() >= -1e-14


@pytest.mark.parametrize("seed", range(6))
def test_free_coordinates_round_trip(seed):
    s = random_surface(seed)
    x = essvi.to_free(s)
    back = essvi.from_free(T_KNOTS, x)
    np.testing.assert_allclose(back.theta, s.theta, rtol=1e-13)
    np.testing.assert_allclose(back.psi, s.psi, rtol=1e-12)
    np.testing.assert_array_equal(back.rho, s.rho)


def test_psi_stays_inside_the_hendriks_martini_bounds():
    for seed in range(20):
        s = random_surface(seed)
        p = essvi.calendar_p(s.rho)
        assert np.all(s.psi <= essvi.psi_max(s.theta, s.rho) * (1 + 1e-12))
        assert np.all(s.psi[1:] >= s.psi[:-1] * p * (1 - 1e-12))
        assert np.all(s.psi[1:] / s.theta[1:] <= s.psi[:-1] / s.theta[:-1] * (1 + 1e-12))


def test_calendar_p_is_one_only_for_equal_rho():
    assert essvi.calendar_p(np.array([-0.5, -0.5]))[0] == 1.0
    assert essvi.calendar_p(np.array([-0.6, -0.5]))[0] == pytest.approx(1.6 / 1.5)
    assert essvi.calendar_p(np.array([0.2, -0.3]))[0] == pytest.approx(1.2 / 0.7)


def test_fit_recovers_a_term_structure_of_rho():
    s = truth()
    got = essvi.fit(synthetic.smiles(s.w, s.T))
    np.testing.assert_allclose(got.rho, s.rho, atol=1e-4)
    np.testing.assert_allclose(got.theta, s.theta, rtol=1e-4)
    np.testing.assert_allclose(got.psi, s.psi, rtol=1e-4)


def test_fit_beats_ssvi_when_rho_moves():
    s = truth()
    smiles = synthetic.smiles(s.w, s.T)
    flat = ssvi.fit(smiles)
    got = essvi.fit(smiles)
    k = np.linspace(-0.6, 0.3, 61)
    err_ssvi = max(np.abs(flat.w(k, t) - s.w(k, t)).max() / np.sqrt(t) for t in T_KNOTS)
    err_essvi = max(np.abs(got.w(k, t) - s.w(k, t)).max() / np.sqrt(t) for t in T_KNOTS)
    assert err_essvi < 1e-3 * err_ssvi
