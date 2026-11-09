import numpy as np
import pytest

from vollab import bs, dmldata
from vollab.bs import norm_pdf


def conditional_mean(sample, S0, n=400_000, seed=0, **kw):
    s = sample(n, spot=S0, vol_mult=1e-12, T0=1e-12, seed=seed, **kw)
    return s.y.mean(), s.dydx.mean(axis=0), s.dydx.std(axis=0) / np.sqrt(n)


@pytest.mark.parametrize("S0", [0.9, 1.1, 1.3])
def test_call_labels_unbiased(S0):
    y, d, se = conditional_mean(dmldata.call, S0)
    g = bs.greeks(S0, 1.1, 1.0, 0.0, 0.2)
    assert y == pytest.approx(float(bs.price(S0, 1.1, 1.0, 0.0, 0.2)), abs=2e-3)
    assert abs(d[0] - g.delta) < 4 * se[0]


def test_surface_labels_are_bs_greeks():
    n = 400_000
    s = dmldata.call_surface(n, sigma=(0.25, 0.25), T=(0.5, 0.5), spread=1e-12, seed=1)
    g = bs.greeks(1.0, 1.0, 0.5, 0.0, 0.25)
    se = s.dydx.std(axis=0) / np.sqrt(n)
    expected = [g.delta, g.vega, -g.theta]
    assert np.all(np.abs(s.dydx.mean(axis=0) - expected) < 4 * se)


@pytest.mark.parametrize("S0", [0.95, 1.1, 1.25])
def test_digital_lr_unbiased_and_pathwise_zero(S0):
    y, d, se = conditional_mean(dmldata.digital, S0)
    p, delta = dmldata.digital_price(S0, 1.1, 0.2, 1.0)
    assert y == pytest.approx(float(p), abs=3e-3)
    assert abs(d[0] - delta) < 4 * se[0]
    assert not dmldata.digital(100, labels="pathwise", seed=1).dydx.any()


def test_down_out_quadrature_against_fd_and_limits():
    S = np.array([0.8, 0.9, 1.0, 1.2])
    p, d = dmldata.down_out_price(S)
    h = 1e-5
    fd = (dmldata.down_out_price(S + h)[0] - dmldata.down_out_price(S - h)[0]) / (2 * h)
    assert np.allclose(fd, d, atol=1e-8)
    vanilla = bs.price(S, 1.0, 1.0, 0.0, 0.2)
    assert np.allclose(dmldata.down_out_price(S, B=1e-8)[0], vanilla, atol=1e-12)
    assert np.all(p < vanilla)
    assert dmldata.down_out_price(0.3)[0][0] < 1e-9


@pytest.mark.parametrize("S0", [0.85, 1.0, 1.2])
def test_down_out_labels(S0):
    p, delta = dmldata.down_out_price(S0)
    y, d_lr, se = conditional_mean(dmldata.down_out, S0, labels="lr")
    _, d_pw, se_pw = conditional_mean(dmldata.down_out, S0, labels="pathwise")
    assert y == pytest.approx(float(p[0]), abs=4 * 0.2 / np.sqrt(400_000))
    assert abs(d_lr[0] - delta[0]) < 4 * se[0]
    vol_b = 0.2 * np.sqrt(0.5)
    zb = (np.log(0.85 / S0) + 0.5 * vol_b**2) / vol_b
    edge = bs.price(0.85, 1.0, 0.5, 0.0, 0.2) * norm_pdf(zb) / (S0 * vol_b)
    assert abs(d_pw[0] - (delta[0] - edge)) < 4 * se_pw[0]
    assert edge > 0.0
    _, d_mix, se_mix = conditional_mean(dmldata.down_out, S0, labels="mixed")
    assert abs(d_mix[0] - delta[0]) < 4 * se_mix[0]
    assert se_mix[0] < se[0]


@pytest.mark.parametrize("K", [0.8, 1.0])
def test_down_out_strike_below_barrier(K):
    p, delta = dmldata.down_out_price(0.9, K=K)
    _, d, se = conditional_mean(dmldata.down_out, 0.9, K=K, labels="mixed")
    assert abs(d[0] - delta[0]) < 4 * se[0]


def test_basket_market_is_valid():
    m = dmldata.basket(8, seed=3)
    assert m.w.sum() == pytest.approx(1.0)
    assert np.allclose(np.diag(m.corr), 1.0)
    assert np.all(np.linalg.eigvalsh(m.corr) > 0)


def test_bachelier_against_mc():
    market = dmldata.basket(5, seed=4)
    S0 = np.full((1, 5), 1.05)
    s = dmldata.basket_call(400_000, market, spot=1.05, vol_mult=1e-12, T0=1e-12, seed=5)
    p, d = dmldata.bachelier(S0, market)
    se = s.y.std() / np.sqrt(len(s.y))
    assert abs(s.y.mean() - p[0]) < 4 * se
    assert np.allclose(s.dydx.mean(axis=0), d[0], atol=4e-3)
    assert np.allclose(d[0] / market.w, d[0, 0] / market.w[0])
