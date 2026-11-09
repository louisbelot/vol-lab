import numpy as np
import pytest

from vollab import har

BETA = np.array([0.1, 0.35, 0.3, 0.25])


def simulate(n, rng, beta=BETA, s=0.5):
    x = np.ones(n + 22)
    eps = np.exp(s * rng.standard_normal(len(x)) - 0.5 * s * s)
    for t in range(22, len(x)):
        avg = [x[t - 1], x[t - 5 : t].mean(), x[t - 22 : t].mean()]
        x[t] = (beta[0] + beta[1:] @ avg) * eps[t]
    return x[22:]


@pytest.fixture(scope="module")
def series():
    return simulate(6000, np.random.default_rng(7))


def test_trailing_and_ahead():
    x = np.arange(1.0, 8.0)
    assert np.allclose(har.trailing(x, 3)[2:], [2, 3, 4, 5, 6])
    assert np.isnan(har.trailing(x, 3)[:2]).all()
    y = har.ahead(x, 2)
    assert np.allclose(y[:5], [2.5, 3.5, 4.5, 5.5, 6.5])
    assert np.isnan(y[5:]).all()


def test_ols_matches_lstsq_and_white():
    rng = np.random.default_rng(1)
    X = np.column_stack([np.ones(500), rng.standard_normal((500, 2))])
    y = X @ [1.0, 2.0, -1.0] + rng.standard_normal(500) * (1 + np.abs(X[:, 1]))
    f = har.ols(X, y)
    assert np.allclose(f.beta, np.linalg.lstsq(X, y, rcond=None)[0])
    u = y - X @ f.beta
    Q = np.linalg.inv(X.T @ X)
    white = Q @ (X.T * u**2) @ X @ Q
    assert np.allclose(f.se, np.sqrt(np.diag(white)))


def test_long_run_variance_ar1():
    rng = np.random.default_rng(2)
    phi, n = 0.5, 400_000
    e = rng.standard_normal(n)
    u = np.empty(n)
    u[0] = e[0]
    for t in range(1, n):
        u[t] = phi * u[t - 1] + e[t]
    assert har.long_run_variance(u, 60) == pytest.approx(1 / (1 - phi) ** 2, rel=0.05)


def test_fit_recovers_har(series):
    f = har.fit(series, h=1)
    assert np.all(np.abs(f.beta - BETA) < 4 * f.se)
    assert f.beta[1:].sum() == pytest.approx(BETA[1:].sum(), abs=0.05)


def refit(x, T, h, extra, log, window):
    X, y = har.design(x, har.LAGS, extra), har.ahead(x, h)
    if log:
        X[:, 1:], y = np.log(X[:, 1:]), np.log(y)
    rows = np.arange(len(x))
    use = np.isfinite(y) & np.isfinite(X).all(axis=1) & (rows <= T - h)
    if window:
        use &= rows > T - h - window
    b = np.linalg.lstsq(X[use], y[use], rcond=None)[0]
    f = X[T] @ b
    if log:
        u = y[use] - X[use] @ b
        f = np.exp(f + 0.5 * u @ u / (use.sum() - X.shape[1]))
    return f


@pytest.mark.parametrize("log", [False, True])
@pytest.mark.parametrize("window", [None, 700])
def test_forecast_equals_refit(series, log, window):
    x = series[:2500]
    extra = np.r_[np.nan, x[:-1]] * 1.5 + 0.2
    f = har.forecast(x, h=10, extra=extra, log=log, min_obs=500, window=window)
    first = np.flatnonzero(np.isfinite(f))[0]
    assert 500 <= first < 600
    for T in (first, 1300, 2499):
        assert f[T] == pytest.approx(refit(x, T, 10, extra, log, window), rel=1e-9)


def test_forecast_has_no_lookahead(series):
    x = series[:3000].copy()
    f = har.forecast(x, h=22, min_obs=800)
    x[2001:] *= 3.0
    g = har.forecast(x, h=22, min_obs=800)
    assert np.array_equal(f[:2001], g[:2001], equal_nan=True)
    assert not np.allclose(f[2001:], g[2001:])


def test_only_extra_regressor(series):
    x = series[:2000]
    f = har.forecast(x, h=1, lags=(), extra=x, min_obs=300)
    T = 1500
    b = np.polyfit(x[:T], x[1 : T + 1], 1)
    assert f[T] == pytest.approx(np.polyval(b, x[T]), rel=1e-9)


def test_losses_and_dm():
    y = np.array([1.0, 2.0, 4.0])
    assert np.allclose(har.qlike(y, y), 0.0)
    assert np.all(har.qlike(y, 2 * y) > 0) and np.all(har.qlike(y, y / 2) > 0)
    rng = np.random.default_rng(3)
    y = rng.exponential(size=5000)
    good, bad = har.qlike(y, np.ones(5000)), har.qlike(y, np.full(5000, 1.5))
    stat, p = har.diebold_mariano(bad, good, 0)
    assert stat > 3 and p < 0.01
    mz = har.mincer_zarnowitz(2.0 + 0.5 * y, y)
    assert np.allclose(mz.beta, [2.0, 0.5])
