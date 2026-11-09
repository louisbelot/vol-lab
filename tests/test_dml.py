import numpy as np
import pytest

from vollab import bs, dml, dmldata, nn


def numeric_grad(f, arr, h=1e-6):
    g = np.zeros_like(arr)
    for i in np.ndindex(arr.shape):
        o = arr[i]
        arr[i] = o + h
        up = f()
        arr[i] = o - h
        dn = f()
        arr[i] = o
        g[i] = (up - dn) / (2 * h)
    return g


@pytest.mark.parametrize("alpha", [1.0, 0.3])
def test_loss_grad_matches_fd(alpha):
    rng = np.random.default_rng(0)
    p = nn.init([3, 5, 4, 1], 1)
    x, y, d = rng.normal(size=(7, 3)), rng.normal(size=7), rng.normal(size=(7, 3))
    lam = np.array([1.0, 2.0, 0.5])
    _, g = dml.loss_grad(p, x, y, d, alpha, lam)
    for (W, b), (gW, gb) in zip(p, g, strict=True):
        for arr, ga in ((W, gW), (b, gb)):
            fd = numeric_grad(lambda: dml.loss_grad(p, x, y, d, alpha, lam)[0], arr)
            assert np.allclose(fd, ga, atol=1e-8)


def test_twin_is_input_gradient():
    rng = np.random.default_rng(2)
    p = nn.init([4, 6, 6, 1], 3)
    x = rng.normal(size=(5, 4))
    _, d = dml.twin(p, x)
    for j in range(4):
        e = 1e-6 * np.eye(4)[j]
        fd = (dml.twin(p, x + e)[0] - dml.twin(p, x - e)[0]) / 2e-6
        assert np.allclose(fd, d[:, j], atol=1e-8)


def test_alpha_one_ignores_labels():
    rng = np.random.default_rng(4)
    p = nn.init([2, 3, 1], 5)
    x, y = rng.normal(size=(6, 2)), rng.normal(size=6)
    a = dml.loss_grad(p, x, y)
    b = dml.loss_grad(p, x, y, rng.normal(size=(6, 2)), 1.0)
    assert a[0] == b[0]
    assert all(np.array_equal(u[0], v[0]) for u, v in zip(a[1], b[1], strict=True))


def test_one_cycle_endpoints():
    assert dml.schedule(0.0) == pytest.approx(1e-8)
    assert dml.schedule(0.2) == pytest.approx(0.1)
    assert dml.schedule(0.4) == pytest.approx(0.055)
    assert dml.schedule(1.0) == pytest.approx(1e-8)


def test_predict_undoes_scaling():
    x = np.linspace(-1, 1, 2000)[:, None] * 50 + 100
    y = 3.0 * x[:, 0] - 7.0
    model = dml.fit(x, y, np.full_like(x, 3.0), hidden=(8,), seed=0)
    py, pd = dml.predict(model, x)
    assert np.abs(py - y).max() < 0.5
    assert np.abs(pd - 3.0).max() < 0.05


def call_errors(dydx: bool, m: int, seed: int):
    s = dmldata.call(m, seed=seed)
    model = dml.fit(s.x, s.y, s.dydx if dydx else None, seed=seed)
    S = np.linspace(0.5, 1.6, 60)
    py, pd = dml.predict(model, S)
    rmse_p = np.sqrt(np.mean((py - bs.price(S, 1.1, 1.0, 0.0, 0.2)) ** 2))
    rmse_d = np.sqrt(np.mean((pd[:, 0] - bs.greeks(S, 1.1, 1.0, 0.0, 0.2).delta) ** 2))
    return rmse_p, rmse_d


def test_differential_beats_standard_on_call():
    std = np.array([call_errors(False, 1024, s) for s in range(4)]).mean(axis=0)
    dif = np.array([call_errors(True, 1024, s) for s in range(4)]).mean(axis=0)
    assert dif[0] < 0.75 * std[0]
    assert dif[1] < 0.6 * std[1]


def test_differential_call_converges():
    rmse_p, rmse_d = call_errors(True, 8192, 0)
    assert rmse_p < 0.006
    assert rmse_d < 0.025


def test_lr_labels_fix_digital():
    S = np.linspace(0.7, 1.5, 50)
    true_p, true_d = dmldata.digital_price(S, 1.1, 0.2, 1.0)
    err = {}
    for labels in ("lr", "pathwise"):
        s = dmldata.digital(2048, labels=labels, seed=7)
        py, pd = dml.predict(dml.fit(s.x, s.y, s.dydx, seed=7), S)
        err[labels] = (
            np.sqrt(np.mean((py - true_p) ** 2)),
            np.sqrt(np.mean((pd[:, 0] - true_d) ** 2)),
        )
    assert err["lr"][1] < 0.3
    assert err["lr"][0] < 0.5 * err["pathwise"][0]
    assert err["lr"][1] < 0.3 * err["pathwise"][1]


def test_basket_in_ten_dimensions():
    market = dmldata.basket(10, seed=1)
    s = dmldata.basket_call(4096, market, seed=2)
    test = dmldata.basket_call(500, market, seed=3).x
    true_p, true_d = dmldata.bachelier(test, market)
    py, pd = dml.predict(dml.fit(s.x, s.y, s.dydx, seed=4), test)
    assert np.sqrt(np.mean((py - true_p) ** 2)) < 0.01
    assert np.sqrt(np.mean((pd - true_d) ** 2)) < 0.02
