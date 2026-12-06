from dataclasses import replace

import numpy as np
import pytest
from backends import needs_core

from vollab import double_barrier as db
from vollab import localvol, lsv, rlsv, ssvi
from vollab import rbergomi as rb
from vollab.iv import implied_vol
from vollab.rbergomi import RoughBergomi

T_KNOTS = np.linspace(0.02, 2.5, 125)
SURF = ssvi.SSVI(T_KNOTS, 0.03 * T_KNOTS + 0.01 * T_KNOTS**1.5, rho=-0.6, eta=1.0, gamma=0.4)
BASE = RoughBergomi(0.035, eta=1.6, H=0.1, rho=-0.8)
T, N_STEPS = 0.5, 100


def ssvi_lv(t, k):
    return localvol.local_variance(SURF.w, k, t)


def up_and_out(F, U):
    y = (F[1:] < U).all(axis=0) * np.maximum(F[-1] - 1.0, 0.0)
    return y.mean(), y.std() / np.sqrt(len(y))


def smile_error(F, k):
    K = np.exp(k)
    kind = "put" if k < 0.0 else "call"
    pay = np.maximum(K - F, 0.0) if k < 0.0 else np.maximum(F - K, 0.0)
    beta = np.cov(pay, F)[0, 1] / F.var()
    vol = implied_vol(pay.mean() - beta * (F.mean() - 1.0), 1.0, K, T, 0.0, 0.0, kind)
    return vol - np.sqrt(SURF.w(k, T) / T)


def unit_leverage():
    t = lsv.time_grid(T, N_STEPS)
    one = np.zeros(1)
    return lsv.Leverage(t, (one,) * N_STEPS, (one + 1.0,) * N_STEPS)


@pytest.fixture(scope="module", params=["kernel", "conditional"])
def ssvi_fit(request):
    lev = rlsv.calibrate(BASE, ssvi_lv, T, N_STEPS, 60_000, seed=1, estimator=request.param)
    return lev, np.exp(rlsv.paths(BASE, lev, 200_000, every=4, seed=2))


def test_drivers_keep_the_forward_variance():
    m = RoughBergomi(lambda t: 0.03 + 0.02 * t, eta=1.5, H=0.1, rho=-0.7)
    d = rlsv.drivers(m, 1.0, 50, 100_000, seed=3)
    for i in (1, 10, 50):
        v = d.V[i].astype(float)
        want = 0.03 + 0.02 * i / 50
        assert abs(v.mean() - want) < 4.0 * v.std() / np.sqrt(len(v))
    assert abs(d.dW.astype(float).var() / 0.02 - 1.0) < 0.01


def test_forward_is_a_martingale(ssvi_fit):
    _, F = ssvi_fit
    for i in (5, 12, 25):
        assert abs(F[i].mean() - 1.0) < 4.0 * F[i].std() / np.sqrt(F.shape[1])


@pytest.mark.parametrize("k", [-0.3, -0.15, 0.0, 0.1, 0.2])
def test_reprices_the_smile(ssvi_fit, k):
    _, F = ssvi_fit
    assert abs(smile_error(F[-1], k)) < 3e-3


def test_rough_base_alone_misses_the_smile():
    F = np.exp(rlsv.paths(BASE, unit_leverage(), 100_000, every=N_STEPS, seed=4)[-1])
    assert max(smile_error(F, k) for k in (-0.3, -0.15, 0.0, 0.1, 0.2)) < -0.01


def test_no_vol_of_vol_is_local_vol():
    m = replace(BASE, eta=0.0)
    lev = rlsv.calibrate(m, ssvi_lv, T, 4 * N_STEPS, 60_000, seed=5)
    m_, se = up_and_out(np.exp(rlsv.paths(m, lev, 200_000, every=4, seed=6)), 1.15)
    sigma = localvol.spot_vol(SURF.w, 1.0, 0.0)
    p = db.pde(1.0, 1.0, 0.2, 1.15, T, 0.0, sigma, 0.0, "call", n_mon=N_STEPS, nt=4 * N_STEPS)
    assert abs(m_ - p.price) < 4.0 * se


@pytest.fixture(scope="module")
def own_target():
    p = rb.simulate(BASE, T, N_STEPS, 200_000, seed=7)
    x, V = np.log(p.S), p.V
    sd = np.sqrt(BASE.xi * T)
    grid = np.linspace(-4.0 * sd, 3.0 * sd, 141)
    rows = [np.full_like(grid, BASE.xi)]
    for i in range(1, N_STEPS):
        ev = lsv.conditional_mean(x[:, i], V[:, i], grid, lsv.bandwidth(x[:, i]))
        ok = np.isfinite(ev)
        rows.append(np.interp(grid, grid[ok], ev[ok]))
    dt = T / N_STEPS

    def lv(t, k):
        return np.interp(k, grid, rows[min(int(t / dt), N_STEPS - 1)])

    return lv, p.S


@pytest.mark.parametrize("estimator", ["kernel", "conditional"])
def test_own_local_vol_gives_unit_leverage(own_target, estimator):
    lv, _ = own_target
    lev = rlsv.calibrate(BASE, lv, T, N_STEPS, 100_000, seed=8, estimator=estimator)
    for i in (0, 10, 50, 99):
        sd = np.sqrt(BASE.xi * lev.t[i])
        g = np.linspace(-1.5 * sd, 1.5 * sd, 21)
        d = lev(i, g) - 1.0
        assert abs(d.mean()) < 0.01
        assert np.sqrt(np.mean(d * d)) < 0.03


def test_own_local_vol_prices_barriers_like_the_base(own_target):
    lv, S = own_target
    lev = rlsv.calibrate(BASE, lv, T, N_STEPS, 100_000, seed=9)
    m, se = up_and_out(np.exp(rlsv.paths(BASE, lev, 200_000, seed=10)), 1.1)
    mb, seb = up_and_out(S.T, 1.1)
    assert abs(m - mb) < 4.0 * np.hypot(se, seb)


def test_paths_keep_every_fixing(ssvi_fit):
    lev, _ = ssvi_fit
    full = rlsv.paths(BASE, lev, 1000, seed=11)
    np.testing.assert_array_equal(rlsv.paths(BASE, lev, 1000, every=4, seed=11), full[::4])
    with pytest.raises(ValueError):
        rlsv.paths(BASE, lev, 10, every=3)


def test_grid_must_be_uniform():
    t = lsv.time_grid(T, 4, power=2.0)
    one = np.zeros(1)
    lev = lsv.Leverage(t, (one,) * 4, (one + 1.0,) * 4)
    with pytest.raises(ValueError):
        rlsv.paths(BASE, lev, 10)


def test_arguments_are_checked():
    with pytest.raises(ValueError):
        rlsv.calibrate(BASE, ssvi_lv, T, 0, 100)
    with pytest.raises(ValueError):
        rlsv.calibrate(BASE, ssvi_lv, T, 4, 100, estimator="spline")
    with pytest.raises(ValueError):
        rlsv.calibrate(replace(BASE, rho=-1.0), ssvi_lv, T, 4, 100, estimator="conditional")


@pytest.fixture(scope="module")
def lf():
    return rlsv.lift(BASE.H, 6, T)


def test_lift_variance_tends_to_the_volterra_variance():
    errs = [abs(rlsv.lift(0.1, n, T).variance(T)[0] / T**0.2 - 1.0) for n in (2, 4, 8)]
    assert errs[0] > errs[1] > errs[2]
    assert errs[2] < 0.01


def test_l2_lift_keeps_the_volterra_variance_better_than_l1():
    for n in (2, 4, 8):
        gap = {
            norm: abs(rlsv.lift(0.1, n, T, norm).variance(T)[0] / T**0.2 - 1.0)
            for norm in ("l1", "l2")
        }
        assert gap["l2"] < gap["l1"] / 2


def test_lifted_drivers_match_their_moments(lf):
    m = replace(BASE, eta=0.8)
    n, dt = 10, T / 10
    steps = list(rlsv.lifted(m, lf, T, n, 400_000, np.random.default_rng(12)))
    v = np.array([a for a, _ in steps])
    dw = np.array([b for _, b in steps])
    var = lf.variance(np.linspace(0.0, T, n + 1))[:-1]
    for i in (1, 5, 9):
        assert abs(v[i].mean() - m.xi) < 4.0 * v[i].std() / 632.0
        want = m.xi**2 * np.exp(m.eta**2 * var[i])
        assert abs((v[i] ** 2).mean() / want - 1.0) < 0.01
    cross = v[1:] * dw[:-1]
    want = m.xi * m.eta * lf.c @ (-np.expm1(-lf.x * dt) / lf.x)
    assert np.all(np.abs(cross.mean(axis=1) - want) < 4.0 * cross.std(axis=1) / 632.0)


def test_lifted_base_reprices_the_smile_and_matches_the_hybrid_barrier(lf, ssvi_fit):
    lev = rlsv.calibrate(BASE, ssvi_lv, T, N_STEPS, 60_000, seed=1, lf=lf)
    F = np.exp(rlsv.paths(BASE, lev, 200_000, every=4, seed=2, lf=lf))
    for k in (-0.15, 0.0, 0.1):
        assert abs(smile_error(F[-1], k)) < 3e-3
    m, se = up_and_out(F, 1.1)
    mh, seh = up_and_out(ssvi_fit[1], 1.1)
    assert abs(m - mh) < 4.0 * np.hypot(se, seh)


@pytest.fixture(scope="module")
def cpp_fit(lf):
    lev = rlsv.calibrate(
        BASE, ssvi_lv, T, N_STEPS, 100_000, seed=13, estimator="conditional", lf=lf, backend="cpp"
    )
    return lev, np.exp(rlsv.paths(BASE, lev, 200_000, every=4, seed=14, lf=lf, backend="cpp"))


@needs_core
@pytest.mark.parametrize("k", [-0.3, -0.15, 0.0, 0.1, 0.2])
def test_cpp_reprices_the_smile(cpp_fit, k):
    assert abs(smile_error(cpp_fit[1][-1], k)) < 4e-3


@needs_core
def test_cpp_forward_is_a_martingale(cpp_fit):
    F = cpp_fit[1]
    for i in (5, 12, 25):
        assert abs(F[i].mean() - 1.0) < 4.0 * F[i].std() / np.sqrt(F.shape[1])


@needs_core
def test_cpp_prices_barriers_like_numpy(cpp_fit, lf):
    lev, F = cpp_fit
    m, se = up_and_out(F, 1.1)
    Fn = np.exp(rlsv.paths(BASE, lev, 200_000, every=4, seed=15, lf=lf))
    mn, sen = up_and_out(Fn, 1.1)
    assert abs(m - mn) < 4.0 * np.hypot(se, sen)


@needs_core
def test_cpp_paths_keep_every_fixing(cpp_fit, lf):
    lev, _ = cpp_fit
    full = rlsv.paths(BASE, lev, 5000, seed=16, lf=lf, backend="cpp")
    every = rlsv.paths(BASE, lev, 5000, every=4, seed=16, lf=lf, backend="cpp")
    np.testing.assert_array_equal(every, full[::4])


def test_cpp_needs_the_lift():
    with pytest.raises(ValueError):
        rlsv.calibrate(BASE, ssvi_lv, T, 4, 100, backend="cpp")


@pytest.mark.parametrize("spd", [4, 32])
def test_pivoted_root_reproduces_the_step_covariance(lf, spd):
    C = lf.step_cov(1.0 / 365.0 / spd)
    R = rlsv.pivoted_cholesky(C)
    d = np.sqrt(np.diag(C))
    assert np.abs(R @ R.T - C).max() / d.max() ** 2 < 1e-13
    assert np.all(np.abs(R @ R.T - C) / np.outer(d, d) < 1e-10)
    lens = [np.flatnonzero(r)[-1] + 1 for r in R]
    assert sorted(lens)[: rlsv.rank(R)] == list(range(1, rlsv.rank(R) + 1))
    assert lens[0] == 1


def test_pivoted_cholesky_stops_at_the_rank():
    rng = np.random.default_rng(17)
    A = rng.standard_normal((5, 3))
    C = A @ A.T
    R = rlsv.pivoted_cholesky(C)
    assert rlsv.rank(R) == 3
    np.testing.assert_allclose(R @ R.T, C, atol=1e-12)
    with pytest.raises(ValueError):
        rlsv.pivoted_cholesky(-np.eye(2))


@needs_core
def test_cpp_watched_calibration_is_the_paths_with_its_seed(lf):
    kw = dict(seed=18, estimator="conditional", lf=lf, backend="cpp")
    lev = rlsv.calibrate(BASE, ssvi_lv, T, 20, 5000, monitor=5, **kw)
    kw.pop("estimator")
    p = rlsv.paths(BASE, lev, 5000, every=5, **kw)
    np.testing.assert_array_equal(lev.extremes.end, p[-1])
    np.testing.assert_array_equal(lev.extremes.low, p[1:].min(axis=0))
    np.testing.assert_array_equal(lev.extremes.high, p[1:].max(axis=0))
