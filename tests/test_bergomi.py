import numpy as np
import pytest

from vollab import bergomi as bg

KERNELS = [
    bg.OneFactor(eta=0.75, H=-0.36),
    bg.TwoFactor(eta=0.43, H=-0.5, eta_l=0.98),
    bg.PathDependent(eta=0.026, H=-1.28),
]
IDS = ["one", "two", "path"]


def exp_cov(factors, s, t):
    lo = np.minimum(s, t)
    out = 0.0
    for a in factors:
        for b in factors:
            ca, cb = a.eta * a.eps ** (a.H - 0.5), b.eta * b.eps ** (b.H - 0.5)
            la, lb = a.decay, b.decay
            out = out + ca * cb * np.exp(-la * s - lb * t) * np.expm1((la + lb) * lo) / (la + lb)
    return out


@pytest.mark.parametrize("K", [KERNELS[0], KERNELS[1]], ids=IDS[:2])
def test_grid_covariance_matches_the_exponential_closed_form(K):
    T, n = 0.2, 48
    t = np.arange(n) * T / n
    factors = K.factors if isinstance(K, bg.TwoFactor) else (K,)
    ref = exp_cov(factors, t[:, None], t[None, :])
    g = bg.grid(K, T, n)
    assert np.abs(g.cov - ref).max() <= 1e-13 * np.abs(ref).max()


def test_path_dependent_grid_matches_closed_forms():
    K = KERNELS[2]
    T, n = 0.1, 40
    t = np.arange(n) * T / n
    g = bg.grid(K, T, n)
    a = K.H + 0.5
    var = K.eta**2 * ((t + K.eps) ** (2 * K.H) - K.eps ** (2 * K.H)) / (2 * K.H)
    xw = K.eta * ((t + K.eps) ** a - K.eps**a) / a
    assert np.diag(g.cov) == pytest.approx(var, rel=1e-12, abs=1e-15)
    assert g.load.sum(axis=1) * np.sqrt(g.dt) == pytest.approx(xw, rel=1e-12, abs=1e-15)


@pytest.mark.parametrize("K", KERNELS, ids=IDS)
def test_grid_factor_reproduces_the_covariance(K):
    g = bg.grid(K, 0.08, 64)
    scale = np.abs(g.cov).max()
    assert np.abs(g.load @ g.load.T + g.root @ g.root - g.cov).max() < 1e-13 * scale
    assert np.linalg.eigvalsh(g.cov - g.load @ g.load.T).min() > -1e-13 * scale
    assert np.all(np.triu(g.load) == 0.0)
