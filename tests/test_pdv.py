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
