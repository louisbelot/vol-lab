import numpy as np
import pytest

from vollab import pdv

DT = pdv.DT


def test_kernels_are_normalized_and_decreasing():
    for w in (pdv.tspl(1.1, 0.02), pdv.expo(20.0), pdv.exp2((50.0, 3.0), 0.4)):
        assert len(w) == pdv.LAGS
        assert w.sum() == pytest.approx(1.0, abs=1e-12)
        assert np.all(np.diff(w) < 0)
    assert np.allclose(pdv.tspl(0.0, 0.05), 1.0 / pdv.LAGS)


def test_expo_matches_interval_weights():
    lam = 50.0
    w = pdv.expo(lam)
    k = np.arange(5)
    assert np.allclose(w[:5], (1 - np.exp(-lam * DT)) * np.exp(-lam * k * DT), rtol=1e-12)


def test_features_match_naive_sums():
    rng = np.random.default_rng(3)
    r = 0.01 * rng.standard_normal(1300)
    w1, w2 = pdv.tspl(1.2, 0.03), pdv.expo(15.0)
    R1, R2 = pdv.features(r, w1, w2)
    assert len(R1) == len(r) - pdv.LAGS + 1
    for j in (0, 77, len(R1) - 1):
        t = j + pdv.LAGS - 1
        past = r[t - np.arange(pdv.LAGS)]
        assert R1[j] == pytest.approx(w1 @ past / DT, rel=1e-12)
        assert R2[j] == pytest.approx(w2 @ past**2 / DT, rel=1e-12)


def test_expo_features_follow_the_ewma_recursion():
    lam = 40.0
    rng = np.random.default_rng(4)
    r = 0.01 * rng.standard_normal(3000)
    a = np.exp(-lam * DT)
    R = 0.0
    out = []
    for x in r:
        R = a * R + (1 - a) * x / DT
        out.append(R)
    R1, _ = pdv.features(r, pdv.expo(lam), pdv.expo(lam))
    assert np.allclose(R1[-500:], out[-500:], rtol=1e-10, atol=1e-12)


def synthetic(family, x, beta, n=5000, noise=0.002, seed=5):
    rng = np.random.default_rng(seed)
    r = 0.012 * rng.standard_t(5, n) / np.sqrt(5 / 3)
    y = pdv.design(r, *pdv.weights(family, x)) @ beta
    y = y + noise * rng.standard_normal(len(y))
    return r, np.r_[np.zeros(pdv.LAGS - 1), y]


def test_fit_recovers_tspl():
    x = np.array([1.1, 0.02, 1.6, 0.05])
    beta = np.array([0.05, -0.09, 0.85])
    r, y = synthetic("tspl", x, beta)
    f = pdv.fit(r, y, family="tspl")
    assert np.allclose(f.x, x, rtol=0.05)
    assert np.allclose(f.beta, beta, rtol=0.05, atol=2e-3)
    assert f.r2 > 0.95


def test_fit_recovers_exp2_kernels_up_to_labels():
    x = np.array([60.0, 4.0, 0.7, 15.0, 1.5, 0.4])
    beta = np.array([0.05, -0.08, 0.87])
    r, y = synthetic("exp2", x, beta)
    f = pdv.fit(r, y, family="exp2")
    for got, want in zip(pdv.weights("exp2", f.x), pdv.weights("exp2", x), strict=True):
        assert np.max(np.abs(got - want)) < 0.05 * want[0]
    assert np.allclose(f.beta, beta, rtol=0.05, atol=2e-3)


def test_fit_uses_only_the_mask():
    x = np.array([1.1, 0.02, 1.6, 0.05])
    r, y = synthetic("tspl", x, np.array([0.05, -0.09, 0.85]))
    mask = np.arange(len(y)) < 3500
    y[3500:] = 99.0
    f = pdv.fit(r, y, mask, "tspl")
    assert f.r2 > 0.95
    assert np.allclose(f.x, x, rtol=0.05)


def test_unknown_family_and_non_markov_model():
    with pytest.raises(ValueError):
        pdv.weights("gamma", np.ones(4))
    f = pdv.Fit("tspl", np.array([1.1, 0.02, 1.6, 0.05]), np.array([0.05, -0.09, 0.85]), 0.9)
    with pytest.raises(ValueError):
        pdv.model(f)


def test_factors_on_constant_returns():
    m = pdv.GL_TABLE8
    R = pdv.factors(m, np.full(1500, 0.002))
    assert np.allclose(R[:2], 0.002 / DT)
    assert np.allclose(R[2:], 0.002**2 / DT)


def test_factors_agree_with_features():
    m = pdv.GL_TABLE8
    r = 0.01 * np.random.default_rng(6).standard_normal(2000)
    R = pdv.factors(m, r)
    R1, R2 = pdv.features(r, pdv.expo(m.lam1[1]), pdv.expo(m.lam2[0]))
    assert R[1] == pytest.approx(R1[-1], rel=1e-12)
    assert R[2] == pytest.approx(R2[-1], rel=1e-12)


def test_vol_is_floored_and_capped():
    m = pdv.GL_TABLE8._replace(beta12=0.5)
    R = np.array([[5.0, -50.0], [5.0, -50.0], [0.04, 0.04], [0.04, 0.04]])
    s = pdv.vol(m._replace(beta12=0.0), R)
    assert s[0] == 0.0
    assert s[1] == m.sigma_max
    assert pdv.vol(m, R)[0] == m.sigma_max
