import numpy as np
import pytest

from vollab import nfactor as nf
from vollab import ssr, surface
from vollab.history import Series


def fast(xi=0.04, **kw):
    p = dict(nu=3.0, eta=1.0, rho=0.3, chi=0.5, nu0=6.0, k0=50.0, k1=8.0, k2=0.35)
    p |= dict(rho0=-0.7, rho1=-0.5, rho2=-0.2) | kw
    return nf.FastMixture(xi, **p)


def two(scale=1.0, xi=0.04):
    return nf.OUBergomi(xi, [1.0], [[0.3 * scale, 0.1 * scale]], [8.0, 0.35], [-0.6, -0.3])


@pytest.mark.parametrize("H", [0.05, 0.1, 0.3, 0.5])
def test_power_law_is_h_plus_three_halves(H):
    R = ssr.first_order(lambda u: u ** (H - 0.5), [0.01, 0.25, 2.0])
    assert R == pytest.approx(H + 1.5, rel=1e-7)


def test_exponential_limits():
    k = 10.0
    R = ssr.first_order(lambda u: np.exp(-k * u), [1e-5, 100.0])
    assert R[0] == pytest.approx(2.0, abs=1e-4)
    assert R[1] == pytest.approx(1000.0 / 999.0, rel=1e-9)


def test_shock_on_one_term_is_a_new_curve():
    m = two()
    h = np.array([0.4, -0.3])
    b = m.B[0]

    def curve(u):
        return 0.04 * np.exp(np.exp(-np.multiply.outer(np.asarray(u), m.k)) @ (b * h))

    moved = nf.OUBergomi(curve, m.w, m.B, m.k, m.rho)
    K = np.exp(np.linspace(-0.2, 0.1, 5))
    a = nf.smooth_iv(nf.shock(m, h), K, 0.4, 32, 4000, seed=3)
    assert a == pytest.approx(nf.smooth_iv(moved, K, 0.4, 32, 4000, seed=3), rel=1e-12)


def test_zero_shock_changes_nothing():
    m = fast()
    K = np.exp([-0.05, 0.0, 0.05])
    a = nf.smooth_iv(nf.shock(m, np.zeros(3)), K, 0.1, 32, 4000, seed=1)
    assert a == pytest.approx(nf.smooth_iv(m, K, 0.1, 32, 4000, seed=1), rel=1e-14)


def test_shock_shape_checked():
    with pytest.raises(ValueError, match="shape"):
        nf.shock(two(), [0.1])


def series(d, x):
    return Series(np.asarray(d, dtype="datetime64[D]"), np.asarray(x, dtype=float))


def test_beta_recovers_exact_linear_relation():
    rng = np.random.default_rng(0)
    d = np.arange("2025-01-01", "2025-03-01", dtype="datetime64[D]")
    x = np.cumsum(rng.normal(0.0, 0.01, len(d)))
    spot = series(d, 100.0 * np.exp(x))
    vol = series(d, 0.2 - 1.3 * x)
    b = ssr.beta(vol, spot, d[0], d[-1])
    assert b.beta == pytest.approx(-1.3, rel=1e-10)
    assert b.se < 1e-10 and b.n == len(d) - 1


def test_beta_window_and_alignment():
    rng = np.random.default_rng(1)
    d = np.arange("2025-01-01", "2026-01-01", dtype="datetime64[D]")
    x = np.cumsum(rng.normal(0.0, 0.01, len(d)))
    noise = rng.normal(0.0, 0.004, len(d))
    spot = series(d, np.exp(x))
    vol = series(d[::2], (0.2 - 0.9 * x + noise)[::2])
    b = ssr.beta(vol, spot, d[30], d[300])
    assert abs(b.beta + 0.9) < 4 * b.se
    assert b.n == len(range(30, 301, 2)) - 1


def test_beta_needs_data():
    d = np.arange("2025-01-01", "2025-01-10", dtype="datetime64[D]")
    s = series(d, np.linspace(1, 2, len(d)))
    with pytest.raises(ValueError, match="at least 3"):
        ssr.beta(s, s, d[0], d[2])


def smile(T, skew):
    K = 100.0 * np.exp(np.linspace(-0.3, 0.2, 61))
    k = np.log(K / 100.0)
    iv = 0.2 + skew * k + 0.4 * k**2
    return surface.Smile(np.datetime64("2026-12-01"), T, 100.0, 1.0, K, iv, iv, iv, K, K)


def test_smile_skew_reads_linear_coefficient():
    assert ssr.smile_skew(smile(0.1, -0.7)) == pytest.approx(-0.7, rel=1e-10)


def test_skew_at_interpolates_power_law():
    T = np.array([0.02, 0.08, 0.32])
    smiles = [smile(t, -0.2 * t**-0.4) for t in T[::-1]]
    assert ssr.skew_at(smiles, [0.04, 0.16]) == pytest.approx(-0.2 * np.array([0.04, 0.16]) ** -0.4)
