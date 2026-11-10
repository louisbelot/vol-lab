import numpy as np

from vollab import lsv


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
