import numpy as np
import pytest
from backends import BACKENDS
from scipy.stats import ncx2

from vollab import heston_mc as hm
from vollab.heston import Heston
from vollab.mc import estimate

CASES = {
    "I": (Heston(v0=0.04, kappa=0.5, theta=0.04, xi=1.0, rho=-0.9), 10.0),
    "II": (Heston(v0=0.04, kappa=0.3, theta=0.04, xi=0.9, rho=-0.5), 15.0),
    "III": (Heston(v0=0.09, kappa=1.0, theta=0.09, xi=1.0, rho=-0.3), 5.0),
}
STRIKES = np.array([70.0, 100.0, 140.0])

ANDERSEN_CASE_I_DT_1 = {
    ("euler", False): ([-3.955, -6.394, -4.273], [0.038, 0.029, 0.019]),
    ("qe", False): ([-0.853, -1.022, 0.077], [0.023, 0.013, 0.002]),
    ("qe", True): ([-0.114, -0.233, 0.086], [0.022, 0.013, 0.002]),
}


def calls(ST, K):
    return [estimate(np.maximum(ST - k, 0.0)) for k in K]


@pytest.mark.parametrize("v", [0.001, 0.04, 0.3])
@pytest.mark.parametrize("dt", [0.01, 0.5, 2.0])
def test_variance_moments_match_noncentral_chi_square(v, dt):
    h = CASES["I"][0]
    e = np.exp(-h.kappa * dt)
    n = 4 * h.kappa * e / (h.xi**2 * (1 - e))
    exact = ncx2(4 * h.kappa * h.theta / h.xi**2, v * n, scale=e / n)
    m, s2 = hm.variance_moments(h, np.array([v]), dt)
    assert m[0] == pytest.approx(exact.mean(), rel=1e-12)
    assert s2[0] == pytest.approx(exact.var(), rel=1e-10)


@pytest.mark.parametrize("v, dt", [(0.04, 0.05), (0.002, 0.5)])
def test_qe_sample_has_the_exact_mean_and_variance(v, dt):
    h = CASES["I"][0]
    n = 400_000
    m, s2 = hm.variance_moments(h, np.array([v]), dt)
    psi = s2[0] / m[0] ** 2
    rng = np.random.default_rng(3)
    out, _ = hm.qe_variance(h, np.full(n, v), dt, rng.random(n))
    assert (psi <= 1.5) == (v == 0.04)
    assert abs(out.mean() - m[0]) < 4 * out.std() / np.sqrt(n)
    assert out.var() == pytest.approx(s2[0], rel=0.03)
    assert out.min() >= 0.0


@pytest.mark.parametrize("backend", BACKENDS)
def test_reproduces_andersen_table_2(backend):
    h, T = CASES["I"]
    exact = h.price(100.0, STRIKES, T, N=4096)
    for (scheme, mart), (bias, se) in ANDERSEN_CASE_I_DT_1.items():
        if backend == "cpp" and scheme == "euler":
            continue
        ST, _ = hm.terminal(h, 100.0, T, 10, 1_000_000, scheme, mart, seed=1, backend=backend)
        for r, c, b, s in zip(calls(ST, STRIKES), exact, bias, se, strict=True):
            assert abs((c - r.price) - b) < 4 * np.hypot(r.stderr, s)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("case", CASES)
def test_qe_converges_to_the_cos_price(case, backend):
    h, T = CASES[case]
    exact = h.price(100.0, STRIKES, T, N=4096)
    ST, _ = hm.terminal(h, 100.0, T, round(4 * T), 200_000, seed=7, backend=backend)
    for r, c in zip(calls(ST, STRIKES), exact, strict=True):
        assert abs(r.price - c) < 4 * r.stderr


def test_euler_bias_is_first_order():
    h, T = CASES["I"]
    exact = h.price(100.0, 100.0, T)[0]
    bias = []
    for n_steps in (40, 80):
        ST, _ = hm.terminal(h, 100.0, T, n_steps, 200_000, "euler", seed=5)
        bias.append(calls(ST, [100.0])[0].price - exact)
    assert 1.7 < bias[0] / bias[1] < 2.2


@pytest.mark.parametrize("backend", BACKENDS)
def test_martingale_correction_keeps_the_forward(backend):
    h, T = CASES["I"]
    plain, _ = hm.terminal(h, 100.0, T, 10, 400_000, martingale=False, seed=2, backend=backend)
    fixed, _ = hm.terminal(h, 100.0, T, 10, 400_000, seed=2, backend=backend)
    se = fixed.std() / np.sqrt(len(fixed))
    assert abs(fixed.mean() - 100.0) < 4 * se
    assert plain.mean() - 100.0 > 6 * se


@pytest.mark.parametrize("backend", BACKENDS)
def test_control_variate_makes_parity_exact(backend):
    h, T = CASES["III"]
    D, K = 0.97, 90.0
    args = dict(D=D, n_steps=10, n_paths=20_000, control=True, seed=4, backend=backend)
    call = hm.european(h, 100.0, K, T, kind="call", **args)
    put = hm.european(h, 100.0, K, T, kind="put", **args)
    assert call.price - put.price == pytest.approx(D * (100.0 - K), abs=1e-9)


@pytest.mark.parametrize("backend", BACKENDS)
def test_antithetic_and_control_shrink_the_error(backend):
    h, T = CASES["III"]
    args = dict(n_steps=10, n_paths=100_000, seed=8, backend=backend)
    plain = hm.european(h, 100.0, 70.0, T, **args)
    anti = hm.european(h, 100.0, 70.0, T, antithetic=True, **args)
    cv = hm.european(h, 100.0, 70.0, T, control=True, **args)
    assert anti.n == 50_000
    assert anti.stderr < 0.95 * plain.stderr
    assert cv.stderr < 0.3 * plain.stderr
    assert abs(cv.price - plain.price) < 4 * plain.stderr


@pytest.mark.parametrize("backend", BACKENDS)
def test_variance_never_goes_negative_under_qe(backend):
    h, T = CASES["I"]
    _, v = hm.terminal(h, 100.0, T, 10, 50_000, seed=6, backend=backend)
    assert v.min() >= 0.0
    assert np.mean(v == 0.0) > 0.05


@pytest.mark.parametrize("backend", BACKENDS)
def test_correction_undefined_for_extreme_positive_rho(backend):
    h = Heston(v0=0.04, kappa=4.0, theta=0.04, xi=4.0, rho=0.9)
    with pytest.raises(ValueError, match="martingale"):
        hm.terminal(h, 100.0, 4.0, 1, 1000, seed=0, backend=backend)
    hm.terminal(h, 100.0, 4.0, 16, 1000, seed=0, backend=backend)


@pytest.mark.parametrize("scheme", ["qe", "euler"])
def test_paths_end_where_terminal_does(scheme):
    h = CASES["III"][0]
    S, v = hm.paths(h, 100.0, 1.0, 12, 1000, scheme, antithetic=True, seed=3)
    ST, vT = hm.terminal(h, 100.0, 1.0, 12, 1000, scheme, antithetic=True, seed=3)
    assert S.shape == v.shape == (13, 1000)
    assert np.all(S[0] == 100.0) and np.all(v[0] == h.v0)
    np.testing.assert_array_equal(S[-1], ST)
    np.testing.assert_array_equal(v[-1], vT)


def test_paths_are_martingales_with_mean_reverting_variance():
    h = Heston(v0=0.0276, kappa=3.55, theta=0.0505, xi=1.48, rho=-0.67)
    S, v = hm.paths(h, 100.0, 0.5, 50, 200_000, seed=4)
    t = np.linspace(0.0, 0.5, 51)[[10, 25, 50]]
    for i, ti in zip([10, 25, 50], t, strict=True):
        m = estimate(S[i])
        assert m.price == pytest.approx(100.0, abs=4 * m.stderr)
        m = estimate(v[i])
        expected = h.theta + (h.v0 - h.theta) * np.exp(-h.kappa * ti)
        assert m.price == pytest.approx(expected, abs=4 * m.stderr)
