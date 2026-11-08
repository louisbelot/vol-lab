import numpy as np
import pytest
import synthetic
from scipy.stats import lognorm

from vollab import bs, sabr
from vollab.iv import implied_vol
from vollab.mc import estimate
from vollab.sabr import SABR

QUANTLIB = [
    (
        (0.04, 2.0),
        SABR(0.03, 0.5, -0.3, 0.4),
        [
            0.25339799401608887,
            0.18083121345462685,
            0.15285531249999998,
            0.14029802064918356,
            0.16086683400981597,
        ],
    ),
    (
        (100.0, 5.0),
        SABR(2.0, 0.5, -0.25, 0.6),
        [
            0.37981283173833613,
            0.26612078465385824,
            0.22385416666666666,
            0.21044846457205535,
            0.25446790841274064,
        ],
    ),
    (
        (100.0, 0.25),
        SABR(0.25, 1.0, -0.7, 1.5),
        [
            0.5922039888990788,
            0.36867909214079386,
            0.24900390625,
            0.19937463844518588,
            0.3289056996105419,
        ],
    ),
    (
        (0.03, 1.0),
        SABR(0.01, 0.0, 0.2, 0.3),
        [
            0.4640735844779601,
            0.3718894265886308,
            0.33722654320987655,
            0.3096951835604662,
            0.2740854613179635,
        ],
    ),
]

FD_STRIKES = np.array([60.0, 80.0, 100.0, 125.0, 160.0])
FD_PRICES = np.array([0.26339, 1.81897, 8.03223, 1.12812, 0.03629])


@pytest.mark.parametrize("market, p, expected", QUANTLIB)
def test_hagan_matches_quantlib(market, p, expected):
    F, T = market
    K = F * np.array([0.5, 0.8, 1.0, 1.25, 2.0])
    np.testing.assert_allclose(p.vol(F, K, T), expected, rtol=1e-13)


@pytest.mark.parametrize("rho", [-0.95, -0.3, 0.0, 0.6])
def test_z_over_x_series_joins_the_closed_form(rho):
    z = np.array([-2e-7, -1.01e-7, -0.99e-7, 0.0, 0.99e-7, 1.01e-7, 2e-7])
    got = sabr.z_over_x(z, rho)
    assert np.abs(np.diff(got)).max() < 1e-7
    assert got[3] == 1.0


def test_z_over_x_is_accurate_far_out_with_strong_correlation():
    z = np.array([-50.0, -5.0, 5.0, 50.0])
    for rho in (-0.999, 0.999):
        x = z / sabr.z_over_x(z, rho)
        dx = 1.0 / np.sqrt(1.0 - 2.0 * rho * z + z * z)
        h = 1e-6
        slope = (z + h) / sabr.z_over_x(z + h, rho) - (z - h) / sabr.z_over_x(z - h, rho)
        np.testing.assert_allclose(slope / (2 * h), dx, rtol=1e-6)
        assert np.all(np.isfinite(x))


@pytest.mark.parametrize("formula", ["hagan", "obloj"])
@pytest.mark.parametrize("beta", [0.0, 0.5, 0.9, 1.0])
def test_vol_is_smooth_through_the_money(formula, beta):
    p = SABR(0.3 * 100.0 ** (1 - beta), beta, -0.4, 0.8)
    K = 100.0 * np.exp(np.array([-1e-6, -1e-12, 0.0, 1e-12, 1e-6]))
    v = p.vol(100.0, K, 1.0, formula)
    assert np.abs(np.diff(v)).max() < 1e-6
    assert v[2] == pytest.approx(0.3 * p.correction(100.0, 100.0, 1.0), rel=1e-14)


def test_obloj_and_hagan_agree_when_beta_is_one():
    p = SABR(0.2, 1.0, -0.6, 1.1)
    K = np.linspace(40.0, 250.0, 30)
    np.testing.assert_allclose(p.vol(100.0, K, 0.5, "obloj"), p.vol(100.0, K, 0.5), rtol=1e-13)


def test_obloj_differs_away_from_the_money_for_beta_below_one():
    p = SABR(2.0, 0.5, -0.25, 0.6)
    gap = p.vol(100.0, [40.0, 100.0, 250.0], 1.0, "obloj") - p.vol(100.0, [40.0, 100.0, 250.0], 1.0)
    assert gap[1] == 0.0
    assert abs(gap[0]) > 1e-4 and abs(gap[2]) > 1e-4


@pytest.mark.parametrize("formula", ["hagan", "obloj"])
def test_lognormal_limit_is_flat(formula):
    p = SABR(0.25, 1.0, -0.5, 0.0)
    np.testing.assert_allclose(p.vol(100.0, np.linspace(50, 200, 9), 2.0, formula), 0.25)


@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("rho", [-0.8, 0.0, 0.5])
def test_alpha_from_atm_round_trips(beta, rho):
    F, T, nu = 100.0, 2.0, 0.9
    alpha = sabr.alpha_from_atm(F, T, 0.23, beta, rho, nu)
    assert SABR(alpha, beta, rho, nu).vol(F, F, T) == pytest.approx(0.23, rel=1e-12)


def test_alpha_from_atm_picks_the_smallest_root():
    F, T, beta, rho, nu = 0.03, 30.0, 0.5, -0.6, 0.9
    alpha = sabr.alpha_from_atm(F, T, 0.4, beta, rho, nu)
    f = F ** (1 - beta)
    c = [(1 - beta) ** 2 * T / (24 * f * f), rho * beta * nu * T / (4 * f)]
    c += [1 + (2 - 3 * rho**2) * nu**2 * T / 24, -0.4 * f]
    roots = np.roots(c)
    positive = roots[(np.abs(roots.imag) < 1e-12) & (roots.real > 0)].real
    assert len(positive) > 1
    assert alpha == pytest.approx(positive.min())


def otm_vols(prices, F, K, T):
    kinds = np.where(K >= F, "call", "put")
    return np.array(
        [implied_vol(c, F, k, T, 0.0, kind=w) for c, k, w in zip(prices, K, kinds, strict=True)]
    )


def test_hagan_against_finite_differences_for_beta_one_half():
    p = SABR(2.0, 0.5, -0.3, 0.4)
    fd = otm_vols(FD_PRICES, 100.0, FD_STRIKES, 1.0)
    err = 1e4 * (p.vol(100.0, FD_STRIKES, 1.0) - fd)
    assert abs(err[2]) < 2.0
    assert np.abs(err).max() < 15.0
    assert np.abs(1e4 * (p.vol(100.0, FD_STRIKES, 1.0, "obloj") - fd)).max() < 20.0


def mixing(p, F, K, T, n_paths, n_steps, seed):
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    W = np.cumsum(rng.standard_normal((n_steps, n_paths)) * np.sqrt(dt), axis=0)
    t = dt * np.arange(1, n_steps + 1)[:, None]
    sig = p.alpha * np.exp(p.nu * W - 0.5 * p.nu**2 * t)
    V = dt * (0.5 * p.alpha**2 + (sig[:-1] ** 2).sum(axis=0) + 0.5 * sig[-1] ** 2)
    Fe = F * np.exp(p.rho / p.nu * (sig[-1] - p.alpha) - 0.5 * p.rho**2 * V)
    vol = np.sqrt((1.0 - p.rho**2) * V / T)
    kinds = np.where(K >= F, "call", "put")
    return [
        estimate(bs.price(Fe, k, T, 0.0, vol, kind=w), Fe, F) for k, w in zip(K, kinds, strict=True)
    ]


def test_hagan_against_mixing_simulation_for_beta_one():
    p, F, T = SABR(0.2, 1.0, -0.5, 0.3), 100.0, 1.0
    K = F * np.exp(0.2 * np.array([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5]))
    res = mixing(p, F, K, T, 100_000, 100, seed=3)
    iv = otm_vols([r.price for r in res], F, K, T)
    se = np.array([r.stderr for r in res]) / bs.greeks(F, K, T, 0.0, iv).vega
    err = p.vol(F, K, T) - iv
    assert abs(err[3]) < 4 * se[3]
    assert np.abs(err).max() < 1e-3


def test_density_goes_negative_at_low_strikes():
    p, F, T = SABR(0.026, 0.5, -0.1, 0.4), 0.0488, 10.0
    K = np.linspace(0.0005, 0.03, 600)
    for formula in ("hagan", "obloj"):
        q = p.density(F, K, T, formula)
        assert q[: len(K) // 10].min() < 0.0
        assert q[K > 0.012].min() > 0.0


def test_density_of_a_flat_smile_is_lognormal():
    K = np.linspace(20.0, 400.0, 50)
    q = SABR(0.25, 1.0, 0.0, 0.0).density(100.0, K, 2.0)
    sd = 0.25 * np.sqrt(2.0)
    expected = lognorm.pdf(K, sd, scale=100.0 * np.exp(-0.5 * sd * sd))
    np.testing.assert_allclose(q, expected, rtol=1e-5)


def test_arbitrage_strike():
    assert sabr.arbitrage_strike(SABR(0.2, 1.0, -0.5, 0.3), 100.0, 1.0) == 0.0
    p, F, T = SABR(0.026, 0.5, -0.1, 0.4), 0.0488, 10.0
    k = sabr.arbitrage_strike(p, F, T)
    assert 0.003 < k < 0.012
    assert p.density(F, k, T) < 0.0
    assert p.density(F, np.linspace(1.001 * k, F, 500), T).min() > 0.0


@pytest.mark.parametrize("beta", [0.5, 1.0])
def test_calibration_recovers_a_sabr_smile(beta):
    true = SABR(0.2 * 100.0 ** (1 - beta), beta, -0.6, 1.4)
    T = 0.4
    (s,) = synthetic.smiles(lambda k, t: true.vol(100.0, 100.0 * np.exp(k), t) ** 2 * t, [T])
    fit = sabr.calibrate(s, beta)
    assert fit.rho == pytest.approx(true.rho, abs=1e-3)
    assert fit.nu == pytest.approx(true.nu, rel=1e-3)
    assert fit.alpha == pytest.approx(true.alpha, rel=5e-4)


def test_unknown_formula():
    with pytest.raises(ValueError, match="formula"):
        SABR(0.2, 1.0, 0.0, 0.5).vol(100.0, 100.0, 1.0, "west")


LOGNORMAL = SABR(0.2, 1.0, -0.5, 0.6)


def test_paths_keep_the_forward_a_martingale():
    F, alpha = sabr.paths(LOGNORMAL, 100.0, 1.0, 64, 200_000, seed=4)
    assert F.shape == alpha.shape == (65, 200_000)
    for x, x0 in ((F[-1], 100.0), (alpha[-1], 0.2), (F[32], 100.0)):
        assert x.mean() == pytest.approx(x0, abs=4 * x.std() / np.sqrt(len(x)))


def test_paths_match_hagan_for_mild_vol_of_vol():
    p = SABR(0.25, 1.0, -0.3, 0.3)
    F, _ = sabr.paths(p, 100.0, 0.5, 64, 200_000, seed=5)
    for K in (90.0, 100.0, 110.0):
        res = estimate(np.maximum(F[-1] - K, 0.0))
        hagan = bs.price(100.0, K, 0.5, 0.0, p.vol(100.0, K, 0.5))
        assert res.price == pytest.approx(hagan, abs=4 * res.stderr + 2e-3)


def test_paths_need_beta_one():
    with pytest.raises(ValueError, match="beta = 1"):
        sabr.paths(SABR(0.03, 0.5, -0.3, 0.4), 0.04, 1.0, 8, 10)
