from dataclasses import replace

import numpy as np
import pytest
from backends import BACKENDS, needs_core
from scipy.integrate import quad

from vollab import rbergomi as rb
from vollab import surface, varswap
from vollab.bs import black_otm

BLP = rb.RoughBergomi(xi=0.235**2, eta=1.9, H=0.07, rho=-0.9)


@pytest.mark.parametrize("alpha", [-0.43, -0.2, 0.3])
def test_bstar_matches_the_kernel_on_average(alpha):
    for k in (2, 3, 10, 100):
        b = rb.bstar(k, alpha)
        assert k - 1 < b < k
        assert b**alpha == pytest.approx(quad(lambda y: y**alpha, k - 1, k)[0], rel=1e-12)


@pytest.mark.parametrize("H", [0.07, 0.3])
@pytest.mark.parametrize("s, t", [(0.2, 0.5), (0.5, 0.5001), (0.01, 1.0), (0.9, 1.0)])
def test_volterra_covariance_matches_quadrature(H, s, t):
    a = H - 0.5
    ref = 2 * H * quad(lambda u: (t - u) ** a, 0, s, weight="alg", wvar=(0, a))[0]
    assert rb.volterra_cov(H, s, t) == pytest.approx(ref, rel=1e-10)
    assert rb.volterra_cov(H, t, s) == pytest.approx(ref, rel=1e-10)
    assert rb.volterra_cov(H, t, t) == pytest.approx(t ** (2 * H), rel=1e-13)


def test_hybrid_variance_is_exact_on_the_first_step():
    n = 256
    v = rb.hybrid_variance(0.07, 1 / n, n)
    exact = np.linspace(0, 1, n + 1) ** 0.14
    assert v[1] == pytest.approx(exact[1], rel=1e-14)
    ratio = v[1:] / exact[1:]
    assert np.all((ratio > 0.999) & (ratio < 1 + 1e-12))


@pytest.mark.parametrize("scheme", ["hybrid", "exact"])
def test_volterra_paths_have_the_right_covariance(scheme):
    H, T, n = 0.07, 1.0, 32
    Y, dW, var = rb.volterra(H, T, n, 200_000, scheme, seed=1)
    W = dW.sum(axis=1)
    t = np.linspace(0, T, n + 1)
    np.testing.assert_allclose(Y.var(axis=0)[1:], var[1:], rtol=0.015)
    assert np.cov(Y[:, n], W)[0, 1] == pytest.approx(
        np.sqrt(2 * H) / (H + 0.5) * T ** (H + 0.5), rel=0.02
    )
    assert np.cov(Y[:, 8], Y[:, n])[0, 1] == pytest.approx(rb.volterra_cov(H, t[8], t[n]), rel=0.03)
    assert W.var() == pytest.approx(T, rel=0.015)


@pytest.mark.parametrize("scheme", ["hybrid", "exact"])
def test_forward_variance_and_forward_are_kept(scheme):
    m = rb.RoughBergomi(xi=0.04, eta=1.0, H=0.1, rho=-0.7)
    p = rb.simulate(m, 1.0, 64, 100_000, scheme, seed=2)
    for i in (1, 32, 64):
        V = p.V[:, i]
        assert abs(V.mean() - m.xi) < 4 * V.std() / np.sqrt(len(V))
    ST = p.S[:, -1]
    assert abs(ST.mean() - 1.0) < 4 * ST.std() / np.sqrt(len(ST))


def test_no_vol_of_vol_is_black_scholes():
    m = rb.RoughBergomi(xi=0.04, eta=0.0, H=0.1, rho=-0.7)
    r = rb.smile(m, [0.8, 1.0, 1.25], 0.5, 16, 200_000, seed=3)
    assert np.all(np.abs(r.iv - 0.2) < 4 * r.iv_stderr)


def test_hybrid_smile_matches_exact_simulation():
    K = np.exp([-0.4, 0.0, 0.3])
    hybrid = rb.smile(BLP, K, 1.0, 128, 200_000, "hybrid", seed=4)
    exact = rb.smile(BLP, K, 1.0, 128, 200_000, "exact", seed=5)
    assert np.all(np.abs(hybrid.iv - exact.iv) < 4 * np.hypot(hybrid.iv_stderr, exact.iv_stderr))
    assert hybrid.iv[0] > hybrid.iv[1] > hybrid.iv[2]


def test_atm_skew_follows_the_power_law():
    m = rb.RoughBergomi(xi=0.04, eta=0.5, H=0.1, rho=-0.7)
    Ts = np.array([0.004, 0.06, 1.0])
    skew = []
    for T in Ts:
        k = np.linspace(-1, 1, 5) * 0.05 * np.sqrt(T)
        skew.append(np.polyfit(k, rb.smile(m, np.exp(k), T, 64, 200_000, seed=6).iv, 1)[0])
    slope = np.polyfit(np.log(Ts), np.log(-np.array(skew)), 1)[0]
    assert slope == pytest.approx(m.H - 0.5, abs=0.04)


def test_terminal_values_match_the_full_paths():
    m = rb.RoughBergomi(xi=0.04, eta=1.2, H=0.1, rho=-0.6)
    p = rb.simulate(m, 0.5, 16, 1000, seed=8)
    t = rb.terminal(m, 0.5, 16, 1000, seed=8)
    np.testing.assert_allclose(t.log_s, np.log(p.S[:, -1]), rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(t.qv, p.V[:, :-1].sum(axis=1) * 0.5 / 16, rtol=1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
def test_antithetic_pairs_without_vol_of_vol(backend):
    m = rb.RoughBergomi(xi=0.04, eta=0.0, H=0.1, rho=-0.7)
    t = rb.terminal(m, 1.0, 8, 1001, antithetic=True, seed=1, backend=backend)
    assert len(t.qv) == 1000
    np.testing.assert_allclose(t.qv, 0.04, rtol=1e-14)
    np.testing.assert_allclose(t.log_s1[:500] + t.log_s1[500:], -0.49 * 0.04, atol=1e-14)


@pytest.mark.parametrize("backend", BACKENDS)
def test_forward_variance_curve_is_followed(backend):
    fv = varswap.ForwardVariance([0.1, 0.3], [0.002, 0.014])
    m = rb.RoughBergomi(xi=fv, eta=1.5, H=0.1, rho=-0.8)
    t = rb.terminal(m, 0.3, 30, 200_000, seed=2, backend=backend)
    se = t.qv.std() / np.sqrt(len(t.qv))
    assert abs(t.qv.mean() - 0.014) < 4 * se
    S = np.exp(t.log_s)
    assert abs(S.mean() - 1.0) < 4 * S.std() / np.sqrt(len(S))


TABLE2 = {
    -0.9: ([-0.1787, 0.0, 0.1041], [0.2961, 0.2061, 0.1576]),
    0.0: ([-0.1475, 0.0, 0.1656], [0.2417, 0.2173, 0.2466]),
}


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("rho", [-0.9, 0.0])
def test_mixed_estimator_reproduces_mccrickerd_pakkanen(backend, rho):
    k, ref = TABLE2[rho]
    m = rb.RoughBergomi(xi=0.235**2, eta=1.9, H=0.07, rho=rho)
    n = 200_000 if backend == "cpp" else 40_000
    r = rb.smile(
        m, np.exp(k), 0.25, 312, n, seed=1, estimator="mixed", antithetic=True, backend=backend
    )
    assert np.all(np.abs(r.iv - ref) < 4 * np.hypot(r.iv_stderr, 0.0008))


@pytest.mark.parametrize("backend", BACKENDS)
def test_mixed_estimator_agrees_with_plain_payoffs_at_lower_variance(backend):
    K = np.exp([-0.3, -0.1, 0.0, 0.1])
    kw = dict(n_paths=100_000, seed=3, antithetic=True, backend=backend)
    base = rb.smile(BLP, K, 0.1, 64, estimator="base", **kw)
    mixed = rb.smile(BLP, K, 0.1, 64, estimator="mixed", **kw)
    assert np.all(np.abs(base.iv - mixed.iv) < 4 * np.hypot(base.iv_stderr, mixed.iv_stderr))
    assert np.all(mixed.iv_stderr < base.iv_stderr)
    assert np.all(mixed.iv_stderr[1:] < 0.65 * base.iv_stderr[1:])


@pytest.mark.parametrize("backend", BACKENDS)
def test_mixed_estimator_survives_a_degenerate_control(backend):
    m = rb.RoughBergomi(xi=0.0137, eta=0.189, H=0.457, rho=-0.234)
    K = np.exp(np.linspace(-0.35, 0.23, 11))
    kw = dict(n_paths=20_000, seed=1, antithetic=True, backend=backend)
    mixed = rb.smile(m, K, 1.0, 64, estimator="mixed", **kw)
    base = rb.smile(m, K, 1.0, 64, estimator="base", **kw)
    assert np.all(np.isfinite(mixed.iv))
    assert np.all(np.abs(mixed.iv / np.sqrt(m.xi) - 1.0) < 0.1)
    near = slice(3, 9)
    gap = np.abs(base.iv[near] - mixed.iv[near])
    assert np.all(gap < 4 * np.hypot(base.iv_stderr[near], mixed.iv_stderr[near]))


@needs_core
def test_cpp_mixed_estimator_matches_numpy_on_the_same_paths():
    t = rb.terminal(BLP, 0.25, 32, 20_000, antithetic=True, seed=4)
    k = np.linspace(-0.4, 0.2, 13)
    for antithetic in (False, True):
        ref = rb.mixed_otm(t.log_s1, t.qv, BLP.rho, k, antithetic)
        got = rb.mixed_otm(t.log_s1, t.qv, BLP.rho, k, antithetic, backend="cpp")
        np.testing.assert_allclose(got[0], ref[0], rtol=1e-11)
        np.testing.assert_allclose(got[1], ref[1], rtol=1e-8)


@needs_core
def test_cpp_and_numpy_smiles_agree():
    K = np.exp([-0.25, 0.0, 0.15])
    kw = dict(seed=5, estimator="mixed", antithetic=True)
    a = rb.smile(BLP, K, 0.5, 128, 100_000, **kw)
    b = rb.smile(BLP, K, 0.5, 128, 100_000, backend="cpp", **kw)
    assert np.all(np.abs(a.iv - b.iv) < 4 * np.hypot(a.iv_stderr, b.iv_stderr))


def synthetic_smiles(m, n_paths, seed, backend):
    out = []
    for i, T in enumerate((0.05, 0.15, 0.4)):
        k = np.linspace(-2.0, 1.5, 9) * 0.2 * np.sqrt(T)
        K = 100.0 * np.exp(k)
        iv = rb.smile(
            m,
            np.exp(k),
            T,
            32,
            n_paths,
            seed=seed + i,
            estimator="mixed",
            antithetic=True,
            backend=backend,
        ).iv
        out.append(
            surface.Smile(
                np.datetime64("2027-01-01"), T, 100.0, 1.0, K, iv, iv - 0.005, iv + 0.005, K, K
            )
        )
    return out


@pytest.mark.parametrize("backend", BACKENDS)
def test_calibration_recovers_parameters_on_common_random_numbers(backend):
    truth = rb.RoughBergomi(xi=0.04, eta=1.5, H=0.1, rho=-0.8)
    smiles = synthetic_smiles(truth, 20_000, 0, backend)
    got = rb.calibrate(smiles, 0.04, n_steps=32, n_paths=20_000, seed=0, backend=backend)
    assert (got.H, got.eta, got.rho) == pytest.approx((truth.H, truth.eta, truth.rho), abs=1e-4)


@needs_core
def test_calibration_with_fresh_paths_lands_near_the_truth():
    truth = rb.RoughBergomi(xi=0.04, eta=1.5, H=0.1, rho=-0.8)
    smiles = synthetic_smiles(truth, 400_000, 100, "cpp")
    got = rb.calibrate(smiles, 0.04, n_steps=32, n_paths=40_000, seed=0, backend="cpp")
    assert got.H == pytest.approx(truth.H, abs=0.01)
    assert got.eta == pytest.approx(truth.eta, abs=0.05)
    assert got.rho == pytest.approx(truth.rho, abs=0.02)


def test_rejects_bad_input():
    with pytest.raises(ValueError, match="H"):
        rb.RoughBergomi(xi=0.04, eta=1.0, H=0.5, rho=0.0)
    with pytest.raises(ValueError, match="scheme"):
        rb.volterra(0.1, 1.0, 4, 10, "euler")
    with pytest.raises(ValueError, match="estimator"):
        rb.smile(BLP, [1.0], 0.1, 4, 100, estimator="turbo")
    with pytest.raises(ValueError, match="rho"):
        rb.mixed_otm(np.zeros(4), np.ones(4), 1.5, [0.0])


def numpy_slope(m, name, k, T, n_steps, n_paths, h=1e-4):
    out = []
    for sign in (1.0, -1.0):
        b = replace(m, **{name: getattr(m, name) + sign * h})
        p = rb.terminal(b, T, n_steps, n_paths, seed=11)
        out.append(black_otm(p.log_s1, k, (1 - b.rho**2) * p.qv))
    d = (out[0] - out[1]) / (2 * h)
    return d.mean(), d.std(ddof=1) / np.sqrt(d.size)


@needs_core
def test_pathwise_greeks_match_numpy_bumps():
    m = rb.RoughBergomi(0.04, eta=1.5, H=0.1, rho=-0.7)
    K = np.array([0.85, 1.0, 1.1])
    g = rb.greeks(m, K, 0.5, 32, 100_000, antithetic=True, seed=3)
    for i, name in enumerate(("H", "eta", "rho")):
        for j, k in enumerate(np.log(K)):
            ref, se = numpy_slope(m, name, k, 0.5, 32, 50_000)
            assert abs(g.grad[j, i] - ref) < 4 * np.hypot(se, g.grad_se[j, i]), (name, j)


@needs_core
def test_forward_variance_buckets_sum_to_a_parallel_shift():
    m = rb.RoughBergomi(lambda t: 0.03 + 0.02 * t, eta=1.9, H=0.07, rho=-0.9)
    K = np.array([0.9, 1.0, 1.2])
    g = rb.greeks(m, K, 1.0, 40, 20_000, seed=5)
    h = 1e-5
    up = rb.greeks(replace(m, xi=lambda t: 0.03 + h + 0.02 * t), K, 1.0, 40, 20_000, seed=5)
    dn = rb.greeks(replace(m, xi=lambda t: 0.03 - h + 0.02 * t), K, 1.0, 40, 20_000, seed=5)
    np.testing.assert_allclose(g.dxi.sum(axis=1), (up.price - dn.price) / (2 * h), rtol=1e-6)
    assert g.dxi.shape == (3, 40) and np.all(g.dxi > 0)


KNOTS = np.array([0.05, 0.15, 0.4])
TRUTH = np.array([0.1, 1.5, -0.7, 0.03, 0.045, 0.05])


def curve_data(n_paths, backend="cpp", n_steps=32):
    data = [(np.exp(np.linspace(-2.0, 1.5, 9) * 0.2 * np.sqrt(T)), T) for T in KNOTS]
    zero = [(K, T, np.zeros(9), np.ones(9)) for K, T in data]
    iv, _ = rb.curve_residuals(zero, KNOTS, TRUTH, n_steps, n_paths, backend=backend)
    smiles = []
    for (K, T), v in zip(data, iv.reshape(3, 9), strict=True):
        smiles.append(
            surface.Smile(
                np.datetime64("2027-01-01"), T, 100.0, 1.0, 100 * K, v, v - 0.005, v + 0.005, K, K
            )
        )
    return smiles


@needs_core
def test_curve_jacobian_matches_common_random_number_differences():
    data = [(s.K / s.F, s.T, s.iv + 0.01, np.full(9, 1 / 3)) for s in curve_data(20_000)]
    _, J = rb.curve_residuals(data, KNOTS, TRUTH, 32, 20_000, jacobian=True)
    h = 1e-6
    for i in range(len(TRUTH)):
        e = h * np.eye(len(TRUTH))[i]
        up, _ = rb.curve_residuals(data, KNOTS, TRUTH + e, 32, 20_000)
        dn, _ = rb.curve_residuals(data, KNOTS, TRUTH - e, 32, 20_000)
        fd = (up - dn) / (2 * h)
        np.testing.assert_allclose(J[:, i], fd, atol=1e-6 * np.abs(fd).max())


@needs_core
def test_curve_fit_recovers_parameters_and_knots():
    smiles = curve_data(20_000)
    fit = rb.calibrate_curve(smiles, n_steps=32, n_paths=20_000)
    m = fit.model
    assert (m.H, m.eta, m.rho) == pytest.approx(TRUTH[:3], abs=1e-4)
    np.testing.assert_allclose(m.xi.xi, TRUTH[3:], rtol=1e-4)
    assert fit.rmse.shape == (3,) and fit.rmse.max() < 1e-3


def test_curve_fit_by_differences_without_the_core():
    smiles = curve_data(4_000, backend="numpy", n_steps=16)
    fit = rb.calibrate_curve(smiles, n_steps=16, n_paths=4_000, jac="fd", backend="numpy")
    m = fit.model
    assert (m.H, m.eta, m.rho) == pytest.approx(TRUTH[:3], abs=1e-3)
    np.testing.assert_allclose(m.xi.xi, TRUTH[3:], rtol=1e-3)


def test_atm_forward_variance_bootstraps_flat_smiles():
    smiles = [
        surface.Smile(np.datetime64("2027-01-01"), T, 1.0, 1.0, K, iv, iv, iv, K, K)
        for T, v in ((0.1, 0.2), (0.3, 0.3))
        for K, iv in [(np.array([0.9, 1.0, 1.1]), np.full(3, v))]
    ]
    np.testing.assert_allclose(rb.atm_forward_variance(smiles), [0.04, (0.027 - 0.004) / 0.2])


def test_curve_fit_rejects_bad_options():
    with pytest.raises(ValueError, match="jac"):
        rb.calibrate_curve([], jac="bfgs")
    with pytest.raises(ValueError, match="core"):
        rb.calibrate_curve([], backend="numpy")
