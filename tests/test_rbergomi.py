import numpy as np
import pytest
from scipy.integrate import quad

from vollab import rbergomi as rb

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


def test_rejects_bad_input():
    with pytest.raises(ValueError, match="H"):
        rb.RoughBergomi(xi=0.04, eta=1.0, H=0.5, rho=0.0)
    with pytest.raises(ValueError, match="scheme"):
        rb.volterra(0.1, 1.0, 4, 10, "euler")
