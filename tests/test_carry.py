from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
from backends import needs_core

from vollab import bs, chains
from vollab import carry as cy
from vollab import dividends as dv

CURVE = cy.NelsonSiegel(np.array([0.045, -0.006, 0.004]), 1.0, np.zeros((3, 3)))
T_DIV = np.array([0.12, 0.37, 0.62, 0.87])
D_TRUE = np.array([0.51, 0.53, 0.53, 0.55])
KNOTS = (0.0, 0.25, 0.5)
B_TRUE = np.array([0.004, 0.012, -0.003])
EXPIRIES = np.array([0.05, 0.2, 0.3, 0.45, 0.55, 0.7, 0.8, 1.0])


def flat(r):
    return lambda T: np.full_like(np.asarray(T, dtype=float), r)


def test_box_rate_recovers_rate_and_forward_from_european_quotes():
    K = np.linspace(80.0, 120.0, 21)
    S, T, r, q = 100.0, 0.75, 0.047, 0.013
    c = bs.price(S, K, T, r, 0.22, q, "call")
    p = bs.price(S, K, T, r, 0.22, q, "put")
    box = cy.box_rate(K, c, p, T)
    assert box.r == pytest.approx(r, abs=1e-12)
    assert box.F == pytest.approx(S * np.exp((r - q) * T), rel=1e-12)
    assert box.n == 21


def test_box_rate_error_bar_covers_the_truth():
    rng = np.random.default_rng(7)
    K = np.linspace(80.0, 120.0, 15)
    S, T, r = 100.0, 0.5, 0.05
    diff = bs.price(S, K, T, r, 0.2, 0.0, "call") - bs.price(S, K, T, r, 0.2, 0.0, "put")
    spread = 0.02 + 0.002 * np.abs(K - S)
    z = []
    for _ in range(400):
        noisy = diff + spread * rng.standard_normal(len(K))
        box = cy.box_rate(K, noisy, np.zeros_like(K), T, spread**-2.0)
        z.append((box.r - r) / box.sd_r)
    assert 0.85 < np.std(z) < 1.15
    assert abs(np.mean(z)) < 0.15


def test_box_rate_needs_three_strikes():
    with pytest.raises(ValueError):
        cy.box_rate([90.0, 110.0], [12.0, 2.0], [2.0, 12.0], 0.5)


def box_chain():
    now = datetime(2026, 11, 13, 20, 0, tzinfo=timezone.utc)
    t0 = np.datetime64("2026-11-13T20:00:00")
    rows = []
    for days, r, root in (
        (5, 0.04, "SPXW"),
        (40, 0.043, "SPXW"),
        (130, 0.048, "SPXW"),
        (40, 0.1, "SPX"),
    ):
        expiry = t0 + np.timedelta64(days * 86400, "s")
        T = (expiry - t0).astype(float) / chains.SECONDS_PER_YEAR
        K = np.arange(6000.0, 7000.0, 50.0)
        for is_call in (True, False):
            mid = bs.price(6700.0, K, T, r, 0.18, 0.012, "call" if is_call else "put")
            for k, m in zip(K, mid, strict=True):
                rows.append((expiry, is_call, k, m, root))
    expiry, is_call, K, mid, root = (np.array(c) for c in zip(*rows, strict=True))
    zero = np.zeros(len(K))
    return chains.Chain(
        "SPX", 6700.0, now, expiry, is_call, K, mid - 0.05, mid + 0.05, zero, zero, zero, root
    )


def test_box_rates_read_each_weekly_expiry_past_two_weeks():
    T, r, sd = cy.box_rates(box_chain())
    assert T * 365 == pytest.approx([40.0, 130.0])
    assert r == pytest.approx([0.043, 0.048], abs=1e-10)
    assert np.all(sd < 1e-8)
    _, r_all, _ = cy.box_rates(box_chain(), min_T=0.0, root=None)
    assert len(r_all) == 3


def test_nelson_siegel_limits_and_exact_refit():
    assert CURVE(1e-9) == pytest.approx(0.045 - 0.006, abs=1e-9)
    assert CURVE(1e6) == pytest.approx(0.045, abs=1e-6)
    T = np.linspace(0.05, 3.0, 12)
    fit = cy.fit_nelson_siegel(T, CURVE(T), np.full(12, 1e-4), tau=1.0)
    assert fit.beta == pytest.approx(CURVE.beta, abs=1e-12)
    assert np.all(fit.sd(T) > 0.0)


def test_nelson_siegel_picks_the_decay_from_the_data():
    true = cy.NelsonSiegel(np.array([0.05, -0.01, 0.006]), 0.1, np.zeros((3, 3)))
    T = np.geomspace(0.02, 2.0, 20)
    fit = cy.fit_nelson_siegel(T, true(T), np.full(20, 1e-4))
    assert fit.tau == pytest.approx(0.1, rel=1e-9)
    assert fit(T) == pytest.approx(true(T), abs=1e-12)


def test_exposure_splits_time_across_buckets():
    L = cy.exposure([0.1, 0.3, 0.9], [0.0, 0.25, 0.5])
    assert L == pytest.approx(np.array([[0.1, 0, 0], [0.25, 0.05, 0], [0.25, 0.25, 0.4]]))


def test_forward_curve_recovers_a_turn_of_year_step():
    knots = [0.0, 0.13, 0.5]
    f = np.array([0.043, 0.049, 0.051])
    T = np.array([0.04, 0.08, 0.11, 0.15, 0.2, 0.4, 0.6, 1.0])
    r = cy.exposure(T, knots) @ f / T
    curve = cy.fit_forward_curve(T, r, np.full(8, 1e-4), knots)
    assert curve.f == pytest.approx(f, abs=1e-12)
    assert curve(0.05) == pytest.approx(0.043, abs=1e-12)
    assert curve(T) == pytest.approx(r, abs=1e-12)
    assert curve(np.array([0.3])).shape == (1,)
    assert np.all(curve.sd(T) > 0.0)


def test_flat_carry_matches_the_dividend_forward():
    divs = dv.Dividends.of(T_DIV, D_TRUE)
    F = cy.forwards(100.0, EXPIRIES, flat(0.04), T_DIV, D_TRUE, (0.0,), [0.007])
    expected = [dv.forward(100.0, T, 0.04, divs, 0.007) for T in EXPIRIES]
    assert F == pytest.approx(expected, rel=1e-14)


def test_jacobian_matches_central_differences():
    x = np.r_[D_TRUE, B_TRUE]
    J = cy.forward_jacobian(100.0, EXPIRIES, CURVE, T_DIV, D_TRUE, KNOTS, B_TRUE)
    h = 1e-6
    for k in range(len(x)):
        up, dn = x.copy(), x.copy()
        up[k] += h
        dn[k] -= h
        f_up = cy.forwards(100.0, EXPIRIES, CURVE, T_DIV, up[:4], KNOTS, up[4:])
        f_dn = cy.forwards(100.0, EXPIRIES, CURVE, T_DIV, dn[:4], KNOTS, dn[4:])
        assert J[:, k] == pytest.approx((f_up - f_dn) / (2 * h), abs=1e-7)


def test_noiseless_forwards_give_back_dividends_and_borrow():
    F = cy.forwards(100.0, EXPIRIES, CURVE, T_DIV, D_TRUE, KNOTS, B_TRUE)
    fit = cy.fit_forwards(
        100.0, EXPIRIES, F, np.full(8, 1e-5), CURVE, T_DIV, 0.5, 0.1, KNOTS, sd_b=0.05
    )
    assert fit.D == pytest.approx(D_TRUE, abs=1e-5)
    assert fit.b == pytest.approx(B_TRUE, abs=1e-5)
    assert fit.borrow(0.5) == pytest.approx((0.25 * B_TRUE[0] + 0.25 * B_TRUE[1]) / 0.5, abs=1e-5)


def test_dividends_after_the_last_expiry_are_left_out():
    T = EXPIRIES[:4]
    F = cy.forwards(100.0, T, CURVE, T_DIV, D_TRUE, KNOTS, B_TRUE)
    fit = cy.fit_forwards(100.0, T, F, np.full(4, 1e-4), CURVE, T_DIV, D_TRUE, 0.1, KNOTS)
    assert list(fit.t_div) == [0.12, 0.37]
    assert fit.dividends().D == pytest.approx(D_TRUE[:2], abs=1e-4)


def test_error_bars_are_calibrated_on_noisy_forwards():
    rng = np.random.default_rng(11)
    clean = cy.forwards(100.0, EXPIRIES, CURVE, T_DIV, D_TRUE, KNOTS, B_TRUE)
    sd = np.full(8, 0.01)
    z, chi2 = [], []
    for _ in range(300):
        noisy = clean + sd * rng.standard_normal(8)
        fit = cy.fit_forwards(100.0, EXPIRIES, noisy, sd, CURVE, T_DIV, D_TRUE, 1.0, KNOTS, 1.0)
        z.append(np.r_[(fit.D - D_TRUE) / fit.sd_D, (fit.b - B_TRUE) / fit.sd_b])
        chi2.append(fit.chi2)
    z = np.array(z)
    assert np.all((np.std(z, axis=0) > 0.8) & (np.std(z, axis=0) < 1.2))
    assert np.mean(chi2) == pytest.approx(8 - 7, abs=0.3)


def test_bad_knots_raise():
    with pytest.raises(ValueError):
        cy.fit_forwards(100.0, [0.5], [101.0], [0.1], CURVE, [0.2], 0.5, 0.1, (0.1, 0.5))


AMERICAN = dict(S=100.0, r=0.045, t_div=np.array([0.15, 0.4]))


@pytest.fixture(scope="module")
def american_slices():
    S, r = AMERICAN["S"], AMERICAN["r"]
    divs = dv.Dividends.of(AMERICAN["t_div"], [0.9, 1.1])
    slices = []
    for T in (0.1, 0.3, 0.55):
        K = np.array([94.0, 98.0, 100.0, 102.0, 106.0])
        call = dv.price(S, K, T, r, 0.25, divs, 0.006, "call", n=120)
        put = dv.price(S, K, T, r, 0.25, divs, 0.006, "put", n=120)
        slices.append(cy.Slice(T, K, call, put, np.full(5, 0.02)))
    return slices


def fit_american(slices, backend="numpy"):
    S, r, t_div = AMERICAN["S"], AMERICAN["r"], AMERICAN["t_div"]
    return cy.fit_chain(
        S, slices, flat(r), t_div, [1.0, 1.0], 0.5, n=120, sd_b=0.05, backend=backend
    )


def test_chain_fit_reads_carry_off_american_quotes(american_slices):
    out = fit_american(american_slices)
    assert out.fit.D == pytest.approx([0.9, 1.1], abs=1e-4)
    assert out.fit.b == pytest.approx([0.006], abs=1e-5)
    assert out.iterations <= 5


@needs_core
def test_chain_fit_on_the_cpp_lattice_matches_numpy(american_slices):
    fast = fit_american(american_slices, "cpp")
    assert fast.F == pytest.approx(fit_american(american_slices).F, abs=1e-9)
    assert fast.iterations == fit_american(american_slices).iterations


def test_free_spot_absorbs_a_stale_quote():
    F = cy.forwards(100.0, EXPIRIES, CURVE, T_DIV, D_TRUE, KNOTS, B_TRUE)
    sd = np.full(8, 1e-5)
    fixed = cy.fit_forwards(100.7, EXPIRIES, F, sd, CURVE, T_DIV, D_TRUE, 0.1, KNOTS, 0.05)
    free = cy.fit_forwards(100.7, EXPIRIES, F, sd, CURVE, T_DIV, D_TRUE, 0.1, KNOTS, 0.05, sd_S=2.0)
    assert free.S == pytest.approx(100.0, abs=1e-5)
    assert free.b == pytest.approx(B_TRUE, abs=1e-5)
    assert fixed.S == 100.7 and fixed.sd_S == 0.0
    assert fixed.b[0] > B_TRUE[0] + 0.05


def test_chain_slices_take_strikes_nearest_the_forward():
    c = chains.load_snapshot(Path(__file__).parent / "data" / "spy_sample.json")
    slices = cy.chain_slices(c, min_T=0.0, m=6)
    assert len(slices) == len(c.expiries())
    for s in slices:
        assert len(s.K) == 6 and np.all(np.diff(s.K) > 0)
        assert np.all(s.spread > 0)
        assert np.max(np.abs(s.call - s.put)) < 0.05 * c.spot
    assert cy.chain_slices(c, min_T=10.0) == []


def test_forward_bucket_past_the_last_expiry_raises():
    with pytest.raises(ValueError, match="bucket"):
        cy.fit_forward_curve([0.1, 0.4], [0.04, 0.045], [1e-4, 1e-4], [0.0, 0.5])
