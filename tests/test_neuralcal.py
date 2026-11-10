import numpy as np
import pytest

from vollab import dml, nn
from vollab import neuralcal as nc
from vollab import rbergomi as rb
from vollab.rbergomi import RoughBergomi


def toy_net(seed=0):
    rng = np.random.default_rng(seed)
    mean = np.array([-4.0, 1.5, -0.5, 0.2, -0.5])
    std = np.array([1.5, 1.0, 0.25, 0.13, 1.4])
    return dml.Model(nn.init([5, 8, 8, 1], rng), mean, std, 1.0, 0.2)


def smooth_smile(u):
    logw, nu, rho, H, x = u.T
    return 1.0 + 0.08 * nu * rho * x + 0.03 * nu**2 * (0.6 - H) * x**2 + 0.01 * logw * (1 + H)


@pytest.mark.parametrize("T", [0.05, 0.4, 1.7])
def test_maturity_scales_out(T):
    m = RoughBergomi(xi=0.05, eta=2.0, H=0.1, rho=-0.7)
    k = np.linspace(-0.25, 0.15, 5) * np.sqrt(T)
    ref = rb.smile(m, np.exp(k), T, 32, 4000, seed=3, estimator="mixed", antithetic=True)
    u = nc.reduce(m.xi, m.eta, m.rho, m.H, T, k)
    y, se = nc.unit_smile(np.exp(u[0, 0]), u[0, 1], m.rho, m.H, u[:, 4], 32, 4000, seed=3)
    assert np.allclose(np.sqrt(m.xi) * y, ref.iv, rtol=1e-10)
    assert np.allclose(np.sqrt(m.xi) * se, ref.iv_stderr, rtol=1e-6)


def test_sample_fills_the_box():
    p = nc.sample(1024, seed=0)
    assert np.all(p >= nc.LO) and np.all(p <= nc.HI)
    assert np.allclose(p[:, :4].mean(axis=0), 0.5 * (nc.LO + nc.HI)[:4], rtol=0.02)
    assert np.median(p[:, 4]) == pytest.approx(np.sqrt(nc.LO[4] * nc.HI[4]), rel=0.05)


def test_labels_and_clean():
    p = nc.sample(4, seed=1)
    d = nc.labels(p, n_x=6, n_steps=16, n_paths=2000, seed=2)
    assert d.u.shape == (24, 5) and d.y.shape == d.se.shape == (24,)
    assert np.allclose(d.u[::6, 0], np.log(p[:, 0] * p[:, 4]))
    assert np.allclose(d.u[::6, 1], p[:, 1] * p[:, 4] ** p[:, 3])
    assert np.all((d.u[:, 4] >= nc.X_RANGE[0]) & (d.u[:, 4] <= nc.X_RANGE[1]))
    assert np.all(np.abs(d.y - 1.0) < 1.0)
    dirty = nc.Labels(d.u, d.y.copy(), d.se.copy())
    dirty.y[0], dirty.se[1], dirty.y[2] = np.nan, 1.0, -0.5
    kept = nc.clean(dirty)
    assert len(kept.y) == 21
    assert np.array_equal(kept.u, d.u[3:])


def test_vols_jac_matches_fd():
    net = toy_net()
    p = np.array([0.05, 1.8, -0.6, 0.12])
    k, T = np.meshgrid(np.linspace(-0.2, 0.1, 4), [0.1, 0.5, 1.5])
    iv, J = nc.vols_jac(net, p, k.ravel(), T.ravel())
    m = RoughBergomi(p[0], p[1], p[3], p[2])
    assert np.allclose(iv, nc.vols(net, m, k.ravel(), T.ravel()), rtol=1e-14)
    for j in range(4):
        h = 1e-6 * np.eye(4)[j]
        up = nc.vols_jac(net, p + h, k.ravel(), T.ravel())[0]
        dn = nc.vols_jac(net, p - h, k.ravel(), T.ravel())[0]
        assert np.allclose((up - dn) / 2e-6, J[:, j], atol=1e-8)


def test_calibrate_recovers_a_surface_the_network_knows():
    rng = np.random.default_rng(0)
    p = nc.sample(4096, seed=3)
    x = rng.uniform(*nc.X_RANGE, len(p))
    u = nc.reduce(*p.T, x * np.sqrt(p[:, 0] * p[:, 4]))
    data = nc.Labels(u, smooth_smile(u), np.zeros(len(u)))
    net = nc.fit(data, hidden=(24, 24), epochs=150, batches=8, seed=1)
    grid = nc.reduce(*nc.sample(512, seed=9).T, 0.0)
    grid[:, 4] = rng.uniform(-2.0, 1.5, 512)
    assert np.sqrt(np.mean((dml.predict(net, grid)[0] - smooth_smile(grid)) ** 2)) < 0.02

    true = RoughBergomi(xi=0.06, eta=2.2, H=0.2, rho=-0.55)
    T = np.repeat([0.08, 0.25, 0.75, 1.5], 7)
    k = np.tile(np.linspace(-1.5, 1.0, 7), 4) * np.sqrt(true.xi * T)
    iv = nc.vols(net, true, k, T)
    fit = nc.calibrate(net, k, T, iv)
    assert fit.rmse < 1e-6
    got = fit.model
    assert (got.xi, got.eta, got.rho, got.H) == pytest.approx(
        (true.xi, true.eta, true.rho, true.H), rel=1e-3
    )


def test_term_calibration_frees_one_level_per_expiry():
    net = toy_net(4)
    T = np.repeat([0.1, 0.4, 1.0], 6)
    slot = np.repeat([0, 1, 2], 6)
    xi = np.array([0.03, 0.05, 0.045])[slot]
    k = np.tile(np.linspace(-1.2, 0.8, 6), 3) * np.sqrt(xi * T)
    iv, _ = nc.vols_jac(net, (xi, 1.6, -0.5, 0.2), k, T)
    fit = nc.calibrate(net, k, T, iv, term=True)
    assert fit.rmse < 1e-5
    assert np.allclose(fit.iv, iv, atol=1e-5)
    assert np.array_equal(fit.model.xi.T, [0.1, 0.4, 1.0])
    flat = nc.calibrate(net, k, T, iv)
    assert flat.rmse > 100 * fit.rmse
    assert isinstance(flat.model.xi, float)
