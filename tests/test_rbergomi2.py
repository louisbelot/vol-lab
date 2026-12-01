from dataclasses import replace

import numpy as np
import pytest

from vollab import rbergomi as rb
from vollab import rbergomi2 as r2

ONE = rb.RoughBergomi(0.04, eta=1.9, H=0.1, rho=-0.8)
TWO = r2.RoughTwoFactor(0.04, nu=2.5, eta=1.2, rho=0.3, chi=0.5, H=0.1, rho1=-0.7, rho2=-0.4)


def test_chi_one_is_rough_bergomi_path_by_path():
    a = rb.terminal(ONE, 0.1, 64, 2_000, antithetic=True, seed=3)
    b = r2.terminal(r2.one_factor(ONE), 0.1, 64, 2_000, antithetic=True, seed=3)
    assert b.log_s1 == pytest.approx(a.log_s1, abs=1e-14)
    assert b.qv == pytest.approx(a.qv, rel=1e-13)


def test_identical_factors_collapse_for_any_chi():
    m = replace(r2.one_factor(ONE), chi=0.3)
    a = rb.terminal(ONE, 0.1, 64, 2_000, seed=5)
    b = r2.terminal(m, 0.1, 64, 2_000, seed=5)
    assert b.qv == pytest.approx(a.qv, rel=1e-13)


def test_spot_noise_on_w2_does_not_matter_when_chi_is_one():
    m = replace(r2.one_factor(ONE), rho1=-0.6, rho2=0.5)
    a = r2.smile(m, [0.95, 1.0, 1.05], 0.1, 64, 40_000, seed=1)
    b = rb.smile(
        replace(ONE, rho=-0.6),
        [0.95, 1.0, 1.05],
        0.1,
        64,
        40_000,
        seed=2,
        estimator="mixed",
        antithetic=True,
    )
    z = (a.iv - b.iv) / np.hypot(a.iv_stderr, b.iv_stderr)
    assert np.all(np.abs(z) < 4.0)


def test_variance_is_a_martingale():
    Y1, _, var = rb.volterra(TWO.H, 0.2, 32, 100_000, seed=11)
    Y2, _, _ = rb.volterra(TWO.H, 0.2, 32, 100_000, seed=12)
    V = TWO.variance(np.linspace(0.0, 0.2, 33), Y1, Y2, var)
    se = V.std(axis=0)[1:] / np.sqrt(len(V))
    assert np.all(np.abs(V.mean(axis=0)[1:] - 0.04) < 4.0 * se)


def test_mixed_estimator_agrees_with_plain_monte_carlo():
    K = np.exp(np.linspace(-0.15, 0.08, 7))
    a = r2.smile(TWO, K, 0.1, 128, 40_000, seed=1)
    b = r2.smile(TWO, K, 0.1, 128, 40_000, seed=2, estimator="base")
    z = (a.iv - b.iv) / np.hypot(a.iv_stderr, b.iv_stderr)
    assert np.all(np.abs(z) < 4.0)
    assert np.all(a.iv_stderr < 0.6 * b.iv_stderr)


def test_put_wing_is_steeper_with_negative_spot_vol_correlation():
    K = np.array([0.9, 1.1])
    neg = r2.smile(TWO, K, 0.1, 64, 20_000, seed=4).iv
    pos = r2.smile(replace(TWO, rho1=0.7, rho2=0.4), K, 0.1, 64, 20_000, seed=4).iv
    assert neg[0] - neg[1] > 0.03
    assert pos[0] - pos[1] < -0.03


@pytest.mark.parametrize(
    "kw",
    [dict(H=0.5), dict(chi=1.2), dict(rho=-1.1), dict(rho1=0.8, rho2=0.7)],
)
def test_rejects_bad_parameters(kw):
    with pytest.raises(ValueError):
        replace(TWO, **kw)


def test_rejects_unknown_estimator():
    with pytest.raises(ValueError, match="estimator"):
        r2.smile(TWO, [1.0], 0.1, 8, 100, estimator="lsm")


def test_explicit_equal_h2_is_the_tied_model():
    a = r2.terminal(TWO, 0.1, 32, 2_000, antithetic=True, seed=3)
    b = r2.terminal(replace(TWO, H2=TWO.H), 0.1, 32, 2_000, antithetic=True, seed=3)
    assert b.log_s1 == pytest.approx(a.log_s1, abs=1e-14)


def test_split_variance_is_a_martingale():
    Y1, _, v1 = rb.volterra(0.08, 0.2, 32, 100_000, seed=11)
    Y2, _, v2 = rb.volterra(0.35, 0.2, 32, 100_000, seed=12)
    V = replace(TWO, H=0.08, H2=0.35).variance(np.linspace(0.0, 0.2, 33), Y1, Y2, v1, v2)
    se = V.std(axis=0)[1:] / np.sqrt(len(V))
    assert np.all(np.abs(V.mean(axis=0)[1:] - 0.04) < 4.0 * se)


def test_rejects_h2_outside_the_rough_range():
    with pytest.raises(ValueError, match="H2"):
        replace(TWO, H2=0.6)
