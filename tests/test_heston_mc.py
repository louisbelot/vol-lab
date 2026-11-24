from dataclasses import replace

import numpy as np
import pytest
from backends import BACKENDS, needs_core
from scipy.stats import ncx2

from vollab import heston_mc as hm
from vollab.heston import Heston, HestonTerm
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


GREEK_MODEL = HestonTerm.buckets(Heston(0.04, 1.5, 0.04, 0.9, -0.7), [0.03, 0.06], 1.0)
GREEK_K = np.array([80.0, 100.0, 120.0])


def cos_greeks(term, F, K, T):
    out = []
    for name in ("F", "v0", "kappa", "xi", "rho", "theta0", "theta1"):
        e = 1e-5 * (F if name == "F" else 1.0)
        if name == "F":
            up, dn = term.price(F + e, K, T), term.price(F - e, K, T)
        elif name.startswith("theta"):
            j = int(name[-1])
            th = np.array(term.theta)
            th[j] += e
            up = replace(term, theta=tuple(th)).price(F, K, T)
            th[j] -= 2 * e
            dn = replace(term, theta=tuple(th)).price(F, K, T)
        else:
            x = getattr(term, name)
            up = replace(term, **{name: x + e}).price(F, K, T)
            dn = replace(term, **{name: x - e}).price(F, K, T)
        out.append((up - dn) / (2 * e))
    return np.array(out).T


@needs_core
def test_adjoint_greeks_match_cos():
    g = hm.greeks(GREEK_MODEL, 100.0, GREEK_K, 1.0, n_steps=64, n_paths=400_000, seed=5)
    assert g.names == ("F", "v0", "kappa", "xi", "rho", "theta1", "theta2")
    ref = cos_greeks(GREEK_MODEL, 100.0, GREEK_K, 1.0)
    assert np.all(np.abs(g.price - GREEK_MODEL.price(100.0, GREEK_K, 1.0)) < 4 * g.price_se)
    assert np.all(np.abs(g.grad - ref) < 4 * g.grad_se + 1e-3 * np.abs(ref))


@needs_core
def test_mixed_adjoint_greeks_match_cos_with_smaller_errors():
    kw = dict(n_steps=64, n_paths=200_000, seed=6)
    plain = hm.greeks(GREEK_MODEL, 100.0, GREEK_K, 1.0, **kw)
    g = hm.greeks(GREEK_MODEL, 100.0, GREEK_K, 1.0, mixed=True, **kw)
    ref = cos_greeks(GREEK_MODEL, 100.0, GREEK_K, 1.0)
    assert np.all(np.abs(g.grad - ref) < 4 * g.grad_se + 1e-3 * np.abs(ref))
    assert np.all(g.grad_se < plain.grad_se)


@needs_core
def test_adjoint_and_forward_agree():
    a = hm.greeks(GREEK_MODEL, 100.0, GREEK_K, 1.0, n_paths=5000, seed=2)
    f = hm.greeks(GREEK_MODEL, 100.0, GREEK_K, 1.0, n_paths=5000, method="forward", seed=2)
    np.testing.assert_allclose(a.price, f.price, rtol=1e-13)
    np.testing.assert_allclose(a.grad, f.grad, rtol=1e-9, atol=1e-9)


@needs_core
def test_flat_heston_greeks_have_one_theta():
    h = Heston(0.04, 1.5, 0.04, 0.9, -0.7)
    g = hm.greeks(h, 100.0, 100.0, 1.0, n_paths=2000, seed=1)
    assert g.grad.shape == (1, 6) and g.names[-1] == "theta"


def test_greeks_reject_uneven_buckets():
    term = HestonTerm(0.04, 1.5, 0.9, -0.7, (0.03, 0.06), (0.3, 1.0))
    with pytest.raises(ValueError, match="evenly"):
        hm.greeks(term, 100.0, 100.0, 1.0)


@needs_core
def test_gamma_and_cross_gammas_match_cos():
    kw = dict(n_steps=64, n_paths=200_000, seed=8)
    g = hm.greeks(GREEK_MODEL, 100.0, GREEK_K, 1.0, mixed=True, second="F", **kw)
    e = 0.05
    ref = cos_greeks(GREEK_MODEL, 100 + e, GREEK_K, 1.0) - cos_greeks(
        GREEK_MODEL, 100 - e, GREEK_K, 1.0
    )
    ref /= 2 * e
    assert np.all(g.hess[:, 0] > 0)
    assert np.all(np.abs(g.hess - ref) < 4 * g.hess_se + 2e-3 * np.abs(ref))


@needs_core
def test_second_order_needs_the_mixed_estimator():
    with pytest.raises(ValueError, match="mixed"):
        hm.greeks(GREEK_MODEL, 100.0, 100.0, 1.0, n_paths=1000, second="F")
    with pytest.raises(ValueError, match="aad tape"):
        hm.greeks(GREEK_MODEL, 100.0, 100.0, 1.0, 32, 1000, "forward", mixed=True, second="v0")
    with pytest.raises(ValueError, match="second must be"):
        hm.greeks(GREEK_MODEL, 100.0, 100.0, 1.0, n_paths=1000, mixed=True, second="vega")
    assert hm.greeks(GREEK_MODEL, 100.0, 100.0, 1.0, n_paths=1000).hess is None


def cos_hessian_row(term, F, K, T, name, e=1e-3):
    x = getattr(term, name)
    up, dn = replace(term, **{name: x + e}), replace(term, **{name: x - e})
    return (cos_greeks(up, F, K, T) - cos_greeks(dn, F, K, T)) / (2 * e)


@needs_core
def test_hessian_rows_match_cos():
    kw = dict(n_steps=64, n_paths=200_000, mixed=True, seed=9)
    cases = (
        (GREEK_MODEL, "rho"),
        (replace(GREEK_MODEL, xi=0.3), "v0"),
        (replace(GREEK_MODEL, xi=0.5), "v0"),
    )
    for model, name in cases:
        g = hm.greeks(model, 100.0, GREEK_K, 1.0, second=name, **kw)
        ref = cos_hessian_row(model, 100.0, GREEK_K, 1.0, name)
        assert np.all(np.abs(g.hess - ref) < 4 * g.hess_se + 2e-3 * np.abs(ref)), name


@needs_core
def test_v0_likelihood_ratio_matches_cos():
    g = hm.v0_greeks(GREEK_MODEL, 100.0, GREEK_K, 1.0, n_steps=64, n_paths=400_000, seed=3)
    ref = cos_hessian_row(GREEK_MODEL, 100.0, GREEK_K, 1.0, "v0")
    slope = cos_greeks(GREEK_MODEL, 100.0, GREEK_K, 1.0)[:, 1]
    for est, se, want in ((g.dv0, g.dv0_se, slope), (g.dv0dv0, g.dv0dv0_se, ref[:, 1])):
        assert np.all(np.abs(est - want) < 4 * se + 2e-3 * np.abs(want))
    assert np.all(np.abs(g.dv0dF - ref[:, 0]) < 4 * g.dv0dF_se + 1e-3)


@needs_core
def test_kink_term_fixes_the_v0_row():
    model = replace(GREEK_MODEL, xi=0.5)
    kw = dict(n_steps=64, n_paths=200_000, mixed=True, method="aad", seed=9, second="v0")
    ref = cos_hessian_row(model, 100.0, GREEK_K, 1.0, "v0")[:, 1]
    plain = hm.greeks(model, 100.0, GREEK_K, 1.0, kink=False, **kw)
    assert np.abs(plain.hess[1, 1] - ref[1]) > 8 * plain.hess_se[1, 1]


@needs_core
def test_likelihood_ratio_rows_match_cos_below_half_feller():
    kw = dict(n_steps=64, n_paths=200_000, method="lr", mixed=True, seed=4)
    ref_grad = cos_greeks(GREEK_MODEL, 100.0, GREEK_K, 1.0)
    for name in ("kappa", "xi"):
        g = hm.greeks(GREEK_MODEL, 100.0, GREEK_K, 1.0, second=name, **kw)
        ref = cos_hessian_row(GREEK_MODEL, 100.0, GREEK_K, 1.0, name)
        assert np.all(np.abs(g.grad - ref_grad) < 4 * g.grad_se + 1e-3 * np.abs(ref_grad))
        assert np.all(np.abs(g.hess - ref) < 4 * g.hess_se + 2e-3 * np.abs(ref)), name


@needs_core
def test_likelihood_ratio_needs_the_mixed_estimator():
    with pytest.raises(ValueError, match="mixed"):
        hm.greeks(GREEK_MODEL, 100.0, 100.0, 1.0, n_paths=1000, method="lr")
