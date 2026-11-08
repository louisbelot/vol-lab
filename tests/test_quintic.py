import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from vollab import bergomi as bg
from vollab import quintic as qn
from vollab import varswap

ALPHA = (0.59, 1.0, 0.29, 0.055)
CURVE = varswap.ForwardVariance(np.array([0.05, 0.12, 0.3]), np.array([0.003, 0.0072, 0.0162]))


def test_variance_is_the_squared_kernel_integral():
    m = qn.Quintic(0.04, -0.7, -0.036, ALPHA)
    K = bg.OneFactor(1.0, m.H, m.eps)
    for t in (0.003, 0.05, 0.4):
        ref = quad(lambda s: K(s) ** 2, 0.0, t, epsrel=1e-12)[0]
        assert m.var(t) == pytest.approx(ref, rel=1e-10)


def test_normalizer_matches_direct_integration():
    m = qn.Quintic(0.04, -0.7, 0.1, ALPHA)
    t = 0.07
    sd = np.sqrt(m.var(t))
    ref = quad(lambda x: m.p(x) ** 2 * norm.pdf(x, scale=sd), -12 * sd, 12 * sd, epsrel=1e-12)[0]
    assert m.g(t) == pytest.approx(ref, rel=1e-12)
    assert m.g(0.0) == pytest.approx(ALPHA[0] ** 2, rel=1e-14)


def test_time_grid_lands_on_every_maturity():
    T = np.array([0.01, 0.05, 0.051])
    t, at = qn.time_grid(T, 365.0)
    assert t[at] == pytest.approx(T, abs=1e-15)
    assert np.all(np.diff(t) > 0.0) and np.diff(t).max() <= 1 / 365 + 1e-15
    with pytest.raises(ValueError):
        qn.time_grid([0.05, 0.01], 365.0)


def test_constant_polynomial_is_black_scholes():
    m = qn.Quintic(0.04, -0.7, 0.1, (1.0, 0.0, 0.0, 0.0))
    K = np.array([0.8, 1.0, 1.1])
    for est in ("mixed", "base"):
        (s,) = qn.smiles(m, [K], [0.25], 20_000, seed=1, estimator=est)
        assert s.iv == pytest.approx(0.2, abs=4 * s.iv_stderr.max())


def test_spot_and_variance_are_unbiased():
    m = qn.Quintic(CURVE, -0.7, 0.05, ALPHA)
    T = [0.05, 0.2]
    for Ti, p in zip(T, qn.terminals(m, T, 200_000, seed=4), strict=True):
        pairs = [0.5 * (x[: len(x) // 2] + x[len(x) // 2 :]) for x in (np.exp(p.log_s), p.qv)]
        S, qv = pairs
        assert S.mean() == pytest.approx(1.0, abs=4 * S.std() / np.sqrt(len(S)))
        assert qv.mean() == pytest.approx(CURVE.integral(Ti), abs=4 * qv.std() / np.sqrt(len(qv)))


def test_mixed_and_base_estimators_agree():
    m = qn.Quintic(0.04, -0.7, 0.05, ALPHA)
    K = np.array([0.85, 0.95, 1.0, 1.05])
    a, b = (qn.smiles(m, [K], [0.1], 200_000, seed=5, estimator=e)[0] for e in ("mixed", "base"))
    se = np.hypot(a.iv_stderr, b.iv_stderr)
    assert np.all(np.abs(a.iv - b.iv) <= 4 * se)
    assert np.all(a.iv_stderr < b.iv_stderr)


def test_negative_rho_puts_the_put_wing_above_the_call_wing():
    m = qn.Quintic(0.04, -0.7, 0.05, ALPHA)
    (s,) = qn.smiles(m, [np.array([0.9, 1.0, 1 / 0.9])], [0.1], 50_000, seed=6)
    assert s.iv[0] > s.iv[2] > s.iv[1]


def test_every_maturity_keeps_its_own_paths():
    m = qn.Quintic(CURVE, -0.7, 0.05, (1.0, 0.0, 0.0, 0.0))
    T = [0.05, 0.12, 0.2]
    for Ti, p in zip(T, qn.terminals(m, T, 100, seed=0), strict=True):
        assert p.qv == pytest.approx(float(CURVE.integral(Ti)), rel=1e-12)


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        qn.Quintic(0.04, -1.2, 0.0, ALPHA)
    with pytest.raises(ValueError):
        qn.Quintic(0.04, -0.7, 0.5, ALPHA)
    with pytest.raises(ValueError):
        qn.Quintic(0.04, -0.7, 0.0, (0.0, 1.0, 0.0, 0.0))
    with pytest.raises(ValueError):
        qn.smiles(qn.Quintic(0.04, -0.7, 0.0, ALPHA), [[1.0]], [0.1], 100, estimator="x")
