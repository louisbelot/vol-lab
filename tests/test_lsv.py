from dataclasses import replace

import numpy as np
import pytest
from backends import needs_core
from scipy.special import kv

from vollab import core, heston_mc, localvol, lsv, ssvi
from vollab import double_barrier as db
from vollab.heston import Heston
from vollab.iv import implied_vol

T_KNOTS = np.linspace(0.02, 2.5, 125)
SURF = ssvi.SSVI(T_KNOTS, 0.03 * T_KNOTS + 0.01 * T_KNOTS**1.5, rho=-0.6, eta=1.0, gamma=0.4)
BASE = Heston(0.03, 2.0, 0.035, 0.8, -0.7)
HES = Heston(0.04, 1.5, 0.04, 0.6, -0.7)
T, N_STEPS = 0.5, 100


def ssvi_lv(t, k):
    return localvol.local_variance(SURF.w, k, t)


def heston_lv(t, k):
    return HES.local_variance(k, t)


def up_and_out(F, U):
    alive = (F[1:] < U).all(axis=0)
    y = alive * np.maximum(F[-1] - 1.0, 0.0)
    return y.mean(), y.std() / np.sqrt(len(y))


@pytest.fixture(scope="module", params=[0.0, 0.5, 1.0])
def ssvi_fit(request):
    h = replace(BASE, xi=request.param * BASE.xi)
    lev = lsv.calibrate(h, ssvi_lv, lsv.time_grid(T, N_STEPS), 100_000, seed=1)
    return h, lev, np.exp(lsv.paths(h, lev, 200_000, seed=2))


@pytest.fixture(scope="module")
def heston_fit():
    return lsv.calibrate(HES, heston_lv, lsv.time_grid(T, N_STEPS), 100_000, seed=3)


def test_kernel_bias_is_second_order():
    x = np.random.default_rng(0).standard_normal(400_000)
    g = np.linspace(-1.5, 1.5, 7)
    h = lsv.bandwidth(x)
    err = lsv.conditional_mean(x, 2.0 + x * x, g, h) - 2.0 - g * g
    bias = h * h / 7.0 * (1.0 - 2.0 * g * g)
    assert np.abs(err).max() > 5e-3
    np.testing.assert_allclose(err, bias, atol=2e-3)


def test_first_slice_is_unconditional():
    grid, L = lsv.leverage_slice(np.zeros(100), np.full(100, 0.04), lambda k: 0.09 + 0 * k)
    np.testing.assert_allclose(grid, [0.0])
    np.testing.assert_allclose(L, [1.5])


def test_local_vol_is_resolved_finer_than_the_kernel():
    x = np.random.default_rng(1).normal(0.0, 0.1, 100_000)

    def lv(k):
        return 0.04 * (1.0 + 50.0 * k * k)

    grid, L = lsv.leverage_slice(x, np.full_like(x, 0.04), lv, n_grid=11)
    assert len(grid) == 401
    np.testing.assert_allclose(L * L, lv(grid) / 0.04, rtol=1e-12)


def test_times_must_start_at_zero():
    with pytest.raises(ValueError):
        lsv.calibrate(BASE, ssvi_lv, [0.1, 0.2], 100)
    with pytest.raises(ValueError):
        lsv.calibrate(BASE, ssvi_lv, [0.0, 0.2, 0.2], 100)


def test_paths_stay_inside_calibration(heston_fit):
    with pytest.raises(ValueError):
        lsv.paths(HES, heston_fit, 10, n_steps=N_STEPS + 1)


def test_forward_is_a_martingale(ssvi_fit):
    _, _, F = ssvi_fit
    for i in (25, 50, 100):
        assert abs(F[i].mean() - 1.0) < 4.0 * F[i].std() / np.sqrt(F.shape[1])


@pytest.mark.parametrize("k", [-0.3, -0.15, 0.0, 0.1, 0.2])
def test_reprices_the_smile(ssvi_fit, k):
    _, _, F = ssvi_fit
    K = np.exp(k)
    kind = "put" if k < 0.0 else "call"
    pay = np.maximum(K - F[-1], 0.0) if k < 0.0 else np.maximum(F[-1] - K, 0.0)
    vol = implied_vol(pay.mean(), 1.0, K, T, 0.0, 0.0, kind)
    assert abs(vol - np.sqrt(SURF.w(k, T) / T)) < 2.5e-3


def test_heston_target_gives_unit_leverage(heston_fit):
    for i in (1, 25, 50, 99):
        sd = np.sqrt(HES.v0 * heston_fit.t[i])
        g = np.linspace(-1.5 * sd, 1.5 * sd, 21)
        np.testing.assert_allclose(heston_fit(i, g), 1.0, atol=0.03)


def test_heston_target_prices_barriers_like_heston(heston_fit):
    m, se = up_and_out(np.exp(lsv.paths(HES, heston_fit, 200_000, seed=4)), 1.15)
    Fp, _ = heston_mc.paths(HES, 1.0, T, N_STEPS, 200_000, seed=5)
    mh, seh = up_and_out(Fp, 1.15)
    assert abs(m - mh) < 4.0 * np.hypot(se, seh)


def test_paths_keep_every_fixing(heston_fit):
    full = lsv.paths(HES, heston_fit, 1000, seed=6)
    np.testing.assert_array_equal(lsv.paths(HES, heston_fit, 1000, every=4, seed=6), full[::4])
    with pytest.raises(ValueError):
        lsv.paths(HES, heston_fit, 10, every=3)


def test_no_vol_of_vol_is_local_vol():
    h = replace(BASE, xi=0.0)
    lev = lsv.calibrate(h, ssvi_lv, lsv.time_grid(T, 4 * N_STEPS), 100_000, seed=7)
    m, se = up_and_out(np.exp(lsv.paths(h, lev, 200_000, every=4, seed=8)), 1.15)
    sigma = localvol.spot_vol(SURF.w, 1.0, 0.0)
    p = db.pde(1.0, 1.0, 0.2, 1.15, T, 0.0, sigma, 0.0, "call", n_mon=N_STEPS, nt=4 * N_STEPS)
    assert abs(m - p.price) < 4.0 * se


def smile_error(F, k):
    K = np.exp(k)
    kind = "put" if k < 0.0 else "call"
    pay = np.maximum(K - F, 0.0) if k < 0.0 else np.maximum(F - K, 0.0)
    beta = np.cov(pay, F)[0, 1] / F.var()
    vol = implied_vol(pay.mean() - beta * (F.mean() - 1.0), 1.0, K, T, 0.0, 0.0, kind)
    return vol - np.sqrt(SURF.w(k, T) / T)


def test_gaussian_mean_matches_gig_posterior():
    a, b = 3.0, 75.0
    v = np.random.default_rng(9).gamma(a, 1.0 / b, 400_000)
    k = np.array([-0.4, -0.2, -0.05, 0.1, 0.3])
    got = lsv.gaussian_mean(np.zeros_like(v), np.sqrt(v), v, k)
    z = np.sqrt(2.0 * b * k * k)
    want = np.sqrt(k * k / (2.0 * b)) * kv(a + 0.5, z) / kv(a - 0.5, z)
    np.testing.assert_allclose(got, want, rtol=5e-3)


def test_conditional_estimator_reprices_the_smile():
    lev = lsv.calibrate(
        BASE, ssvi_lv, lsv.time_grid(T, N_STEPS), 40_000, seed=11, estimator="conditional"
    )
    F = np.exp(lsv.paths(BASE, lev, 200_000, every=N_STEPS, seed=12)[-1])
    for k in (-0.15, 0.0, 0.1):
        assert abs(smile_error(F, k)) < 3e-3


def test_estimator_is_checked():
    t = lsv.time_grid(T, 4)
    with pytest.raises(ValueError):
        lsv.calibrate(BASE, ssvi_lv, t, 100, estimator="binned")
    with pytest.raises(ValueError):
        lsv.calibrate(replace(BASE, rho=-1.0), ssvi_lv, t, 100, estimator="conditional")


@needs_core
def test_cpp_regressions_match_numpy():
    rng = np.random.default_rng(13)
    x = rng.normal(0.0, 0.1, 30_000)
    y = 0.04 + x * x
    s = rng.uniform(0.002, 0.02, len(x))
    g = np.linspace(-0.25, 0.3, 31)
    h = lsv.bandwidth(x)
    np.testing.assert_allclose(
        core.conditional_mean(x, y, g, h), lsv.conditional_mean(x, y, g, h), rtol=1e-12
    )
    np.testing.assert_allclose(
        core.conditional_mean(x, y, g, 0.01, s), lsv.gaussian_mean(x, s, y, g, 0.01), rtol=1e-12
    )


@pytest.fixture(scope="module", params=["kernel", "conditional"])
def cpp_fit(request):
    if not core.available():
        pytest.skip("C++ core not built")
    t = lsv.time_grid(T, N_STEPS)
    lev = lsv.calibrate(BASE, ssvi_lv, t, 100_000, seed=14, estimator=request.param, backend="cpp")
    return lev, np.exp(lsv.paths(BASE, lev, 400_000, seed=15, backend="cpp"))


@pytest.mark.parametrize("k", [-0.3, -0.15, 0.0, 0.1, 0.2])
def test_cpp_reprices_the_smile(cpp_fit, k):
    _, F = cpp_fit
    assert abs(smile_error(F[-1], k)) < 2.5e-3


def test_cpp_forward_is_a_martingale(cpp_fit):
    _, F = cpp_fit
    for i in (25, 50, 100):
        assert abs(F[i].mean() - 1.0) < 4.0 * F[i].std() / np.sqrt(F.shape[1])


@needs_core
@pytest.mark.parametrize(
    "estimator, floor",
    [("kernel", "silverman"), ("conditional", "silverman"), ("conditional", "width")],
)
def test_cpp_heston_target_gives_unit_leverage(estimator, floor):
    t = lsv.time_grid(T, N_STEPS)
    kw = dict(seed=16, estimator=estimator, floor=floor, backend="cpp")
    lev = lsv.calibrate(HES, heston_lv, t, 100_000, **kw)
    for i in (1, 25, 50, 99):
        sd = np.sqrt(HES.v0 * lev.t[i])
        np.testing.assert_allclose(lev(i, np.linspace(-1.5 * sd, 1.5 * sd, 21)), 1.0, atol=0.03)


@needs_core
def test_cpp_paths_price_like_numpy_paths(heston_fit):
    m, se = up_and_out(np.exp(lsv.paths(HES, heston_fit, 200_000, seed=17, backend="cpp")), 1.15)
    mn, sen = up_and_out(np.exp(lsv.paths(HES, heston_fit, 200_000, seed=18)), 1.15)
    assert abs(m - mn) < 4.0 * np.hypot(se, sen)


@needs_core
def test_cpp_paths_keep_every_fixing(heston_fit):
    full = lsv.paths(HES, heston_fit, 1000, seed=19, backend="cpp")
    every = lsv.paths(HES, heston_fit, 1000, every=4, seed=19, backend="cpp")
    np.testing.assert_array_equal(every, full[::4])
    assert np.all(full[0] == 0.0)


def extremes_of(paths):
    return paths[-1], paths[1:].min(axis=0), paths[1:].max(axis=0)


@pytest.mark.parametrize("backend", ["numpy", "cpp"])
def test_watched_calibration_is_the_paths_with_its_seed(backend):
    if backend == "cpp" and not core.available():
        pytest.skip("C++ core not built")
    t = lsv.time_grid(0.25, 24)
    kw = dict(seed=20, estimator="conditional", backend=backend)
    lev = lsv.calibrate(BASE, ssvi_lv, t, 5000, monitor=4, **kw)
    p = lsv.paths(BASE, lev, 5000, every=4, seed=20, backend=backend)
    for got, want in zip(lev.extremes, extremes_of(p), strict=True):
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("backend", ["numpy", "cpp"])
def test_carry_moves_the_watch_onto_the_spot(backend):
    if backend == "cpp" and not core.available():
        pytest.skip("C++ core not built")
    t = lsv.time_grid(0.25, 8)
    kw = dict(seed=25, backend=backend, monitor=8)
    a = lsv.calibrate(BASE, ssvi_lv, t, 2000, **kw).extremes
    b = lsv.calibrate(BASE, ssvi_lv, t, 2000, carry=0.3, **kw).extremes
    np.testing.assert_allclose(b.end, a.end + 0.075, rtol=0, atol=1e-15)
    np.testing.assert_array_equal(b.low, b.end)
    np.testing.assert_array_equal(b.high, b.end)


def test_monitor_must_split_the_grid():
    with pytest.raises(ValueError):
        lsv.calibrate(BASE, ssvi_lv, lsv.time_grid(T, 10), 100, monitor=3)
    assert lsv.calibrate(BASE, ssvi_lv, lsv.time_grid(T, 10), 100).extremes is None


def test_floor_is_checked():
    with pytest.raises(ValueError):
        lsv.calibrate(BASE, ssvi_lv, lsv.time_grid(T, 4), 100, floor="median")


def test_width_floor_is_the_rms_conditional_width():
    rng = np.random.default_rng(24)
    mu, s = rng.normal(0.0, 0.1, 2000), rng.uniform(0.0, 0.02, 2000)
    v = 0.04 + mu * mu
    grid, L = lsv.leverage_slice(
        mu, v, lambda k: 0.04 + 0 * k, n_grid=11, n_lv=11, mu=mu, s=s, smooth=0.5, floor="width"
    )
    ev = lsv.gaussian_mean(mu, s, v, grid, 0.5 * np.sqrt(np.mean(s * s)))
    np.testing.assert_allclose(L, np.sqrt(0.04 / ev), rtol=1e-12)


@needs_core
def test_fused_price_matches_fresh_paths():
    t = lsv.time_grid(T, N_STEPS)
    kw = dict(estimator="conditional", backend="cpp")
    lev = lsv.calibrate(HES, heston_lv, t, 200_000, seed=22, monitor=1, **kw)
    end, low, high = lev.extremes
    fused = (high < np.log(1.15)) * np.maximum(np.exp(end) - 1.0, 0.0)
    m, se = up_and_out(np.exp(lsv.paths(HES, lev, 200_000, seed=23, backend="cpp")), 1.15)
    assert abs(fused.mean() - m) < 4.0 * np.hypot(se, fused.std() / np.sqrt(len(fused)))
