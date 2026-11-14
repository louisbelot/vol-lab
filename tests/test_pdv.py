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


def synthetic(family, x, beta, n=5000, noise=0.002, seed=5):
    rng = np.random.default_rng(seed)
    r = 0.012 * rng.standard_t(5, n) / np.sqrt(5 / 3)
    y = pdv.design(r, *pdv.weights(family, x)) @ beta
    y = y + noise * rng.standard_normal(len(y))
    return r, np.r_[np.zeros(pdv.LAGS - 1), y]


def test_fit_recovers_tspl():
    x = np.array([1.1, 0.02, 1.6, 0.05])
    beta = np.array([0.05, -0.09, 0.85])
    r, y = synthetic("tspl", x, beta)
    f = pdv.fit(r, y, family="tspl")
    assert np.allclose(f.x, x, rtol=0.05)
    assert np.allclose(f.beta, beta, rtol=0.05, atol=2e-3)
    assert f.r2 > 0.95


def test_fit_recovers_exp2_kernels_up_to_labels():
    x = np.array([60.0, 4.0, 0.7, 15.0, 1.5, 0.4])
    beta = np.array([0.05, -0.08, 0.87])
    r, y = synthetic("exp2", x, beta)
    f = pdv.fit(r, y, family="exp2")
    for got, want in zip(pdv.weights("exp2", f.x), pdv.weights("exp2", x), strict=True):
        assert np.max(np.abs(got - want)) < 0.05 * want[0]
    assert np.allclose(f.beta, beta, rtol=0.05, atol=2e-3)


def test_fit_uses_only_the_mask():
    x = np.array([1.1, 0.02, 1.6, 0.05])
    r, y = synthetic("tspl", x, np.array([0.05, -0.09, 0.85]))
    mask = np.arange(len(y)) < 3500
    y[3500:] = 99.0
    f = pdv.fit(r, y, mask, "tspl")
    assert f.r2 > 0.95
    assert np.allclose(f.x, x, rtol=0.05)


def test_unknown_family_and_non_markov_model():
    with pytest.raises(ValueError):
        pdv.weights("gamma", np.ones(4))
    f = pdv.Fit("tspl", np.array([1.1, 0.02, 1.6, 0.05]), np.array([0.05, -0.09, 0.85]), 0.9)
    with pytest.raises(ValueError):
        pdv.model(f)


def test_factors_on_constant_returns():
    m = pdv.GL_TABLE8
    R = pdv.factors(m, np.full(1500, 0.002))
    assert np.allclose(R[:2], 0.002 / DT)
    assert np.allclose(R[2:], 0.002**2 / DT)


def test_factors_agree_with_features():
    m = pdv.GL_TABLE8
    r = 0.01 * np.random.default_rng(6).standard_normal(2000)
    R = pdv.factors(m, r)
    R1, R2 = pdv.features(r, pdv.expo(m.lam1[1]), pdv.expo(m.lam2[0]))
    assert R[1] == pytest.approx(R1[-1], rel=1e-12)
    assert R[2] == pytest.approx(R2[-1], rel=1e-12)


def test_vol_is_floored_and_capped():
    m = pdv.GL_TABLE8._replace(beta12=0.5)
    R = np.array([[5.0, -50.0], [5.0, -50.0], [0.04, 0.04], [0.04, 0.04]])
    s = pdv.vol(m._replace(beta12=0.0), R)
    assert s[0] == 0.0
    assert s[1] == m.sigma_max
    assert pdv.vol(m, R)[0] == m.sigma_max


def flat(sigma):
    return pdv.Model(sigma, 0.0, 0.0, (30.0, 3.0), 0.5, (10.0, 1.0), 0.5)


def test_constant_vol_gives_flat_smile():
    p = pdv.simulate(flat(0.2), np.zeros(4), [21, 63], 100_000, steps_per_day=2, seed=1)
    for d, x in zip(p.days, p.x, strict=True):
        iv = pdv.smile_iv(x, np.linspace(-0.15, 0.15, 7), d * DT)
        assert np.allclose(iv, 0.2, atol=3e-3)


def test_constant_vol_vix_is_exact():
    law = pdv.vix_law(flat(0.2), np.zeros(4), 10, 21, 2000, steps_per_day=2)
    assert np.allclose(law.vix, 0.2 * np.sqrt(21 * DT * 365 / 30), rtol=1e-10)


def test_r2_fixed_point_keeps_vol_constant():
    c = 0.0441
    m = pdv.Model(0.0, 0.0, 1.0, (30.0, 3.0), 0.0, (10.0, 1.0), 0.3)
    R0 = np.array([0.0, 0.0, c, c])
    p = pdv.simulate(m, R0, [15], 4000, steps_per_day=2)
    assert np.allclose(p.R[0, 2:], c, rtol=1e-12)
    assert np.allclose(pdv.vol(m, p.R[0]), 0.21, rtol=1e-12)


def test_simulation_is_a_martingale():
    m = pdv.GL_TABLE8._replace(beta12=0.1)
    p = pdv.simulate(m, np.array([0.0, 0.0, 0.04, 0.04]), [21, 84], 100_000, seed=2)
    for x in p.x:
        ST = np.exp(x)
        assert abs(ST.mean() - 1.0) < 4 * ST.std() / np.sqrt(len(ST)) + 1e-4


def test_days_must_increase():
    with pytest.raises(ValueError):
        pdv.simulate(pdv.GL_TABLE8, np.zeros(4), [10, 5], 100)
    with pytest.raises(ValueError):
        pdv.simulate(pdv.GL_TABLE8, np.zeros(4), [0], 100)


def test_odd_path_count():
    p = pdv.simulate(pdv.GL_TABLE8, np.array([0.0, 0.0, 0.04, 0.04]), [3], 101)
    assert p.x.shape == (1, 101)


B0, B1, LAM = 0.2, -0.1, 10.0


def one_factor():
    return pdv.Model(B0, B1, 0.0, (LAM, 5.0), 0.0, (10.0, 1.0), 0.5)


def moments(s0, t):
    a, c = LAM, B1 * LAM
    k = c * c - 2 * a
    m1 = B0 + (s0 - B0) * np.exp(-a * t)
    m2 = np.exp(k * t) * s0**2 + 2 * a * B0 * (
        B0 * (np.exp(k * t) - 1) / k + (s0 - B0) * (np.exp(k * t) - np.exp(-a * t)) / (k + a)
    )
    return m1, m2


def integrated_m2(s0, W):
    a, c = LAM, B1 * LAM
    k = c * c - 2 * a
    ek = (np.exp(k * W) - 1) / k
    ea = (1 - np.exp(-a * W)) / a
    return s0**2 * ek + 2 * a * B0 * (B0 * (ek - W) / k + (s0 - B0) * (ek - ea) / (k + a))


def test_one_factor_moments_match_closed_form():
    m = one_factor()
    R0 = np.array([0.5, 0.0, 0.04, 0.04])
    s0 = float(pdv.vol(m, R0[:, None])[0])
    days = 25
    p = pdv.simulate(m, R0, [days], 200_000, steps_per_day=8, seed=3)
    s = pdv.vol(m, p.R[0])
    m1, m2 = moments(s0, days * DT)
    assert s.mean() == pytest.approx(m1, abs=4 * s.std() / np.sqrt(len(s)) + 1e-3 * m1)
    assert (s * s).mean() == pytest.approx(m2, rel=0.01)


def test_regression_vix_matches_closed_form():
    m = one_factor()
    p = pdv.simulate(m, np.array([0.5, 0.0, 0.04, 0.04]), [21], 100_000, steps_per_day=8)
    R = p.R[0]
    window = 21
    v2 = pdv.vix_squared(m, R, window, steps_per_day=8)
    exact = integrated_m2(pdv.vol(m, R), window * DT) / (30 / 365)
    vix, ref = np.sqrt(v2), np.sqrt(exact)
    assert abs(np.mean(vix - ref)) < 2e-3
    assert np.mean(np.abs(vix - ref)) < 4e-3


def test_regression_vix_matches_nested_monte_carlo():
    m = pdv.GL_TABLE8._replace(beta12=0.1)
    p = pdv.simulate(m, np.array([0.0, 0.0, 0.04, 0.04]), [15], 40_000, steps_per_day=2)
    R = p.R[0]
    window = 21
    vix = np.sqrt(pdv.vix_squared(m, R, window, steps_per_day=2))
    rng = np.random.default_rng(11)
    err = []
    for i in rng.choice(len(vix), 12, replace=False):
        inner = np.repeat(R[:, i : i + 1], 20_000, axis=1)
        _, _, var = pdv.evolve(m, inner, window * 2, DT / 2, rng)
        nested = np.sqrt(var.mean() / (30 / 365))
        assert vix[i] == pytest.approx(nested, rel=0.06)
        err.append(vix[i] - nested)
    assert np.sqrt(np.mean(np.square(err))) < 0.01


def test_frozen_variance_is_exact_without_noise():
    m = pdv.Model(0.0, 0.0, 1.0, (30.0, 3.0), 0.0, (10.0, 1.0), 0.3)
    R = np.array([[0.0], [0.0], [0.04], [0.04]])
    assert pdv.frozen_variance(m, R, 40, DT / 2)[0] == pytest.approx(0.04 * 20 * DT, rel=1e-12)


def test_calibrate_recovers_betas_with_common_numbers():
    truth = pdv.GL_TABLE8._replace(beta12=0.1)
    R0 = np.array([0.0, 0.0, 0.04, 0.04])
    k = np.linspace(-0.12, 0.06, 7)
    days = [10, 30]
    kw = dict(n_paths=20_000, steps_per_day=2, seed=4)
    shell = [pdv.Slice(d, d * DT, k, k) for d in days]
    ivs = pdv.model_ivs(truth, R0, shell, **kw)
    slices = [s._replace(iv=iv) for s, iv in zip(shell, ivs, strict=True)]
    start = truth._replace(beta0=0.04, beta1=-0.08)
    got = pdv.calibrate(start, R0, slices, free=("beta0", "beta1"), **kw)
    assert got.beta0 == pytest.approx(truth.beta0, abs=1e-4)
    assert got.beta1 == pytest.approx(truth.beta1, abs=1e-3)
