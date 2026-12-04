import numpy as np
import pytest
from backends import needs_core

from vollab import bs, lsm, trees
from vollab import dividends as dv

PAPER = dv.Dividends.of([1.0, 2.0, 3.0], 2.0)
SKEWED = dict(S=165.0, T=0.6, r=0.04)
QUARTERLY = dv.Dividends.of([0.02, 0.31, 0.52], 1.03)


def test_schedule_sorts_and_drops_dates_outside_the_option():
    d = dv.Dividends.of([0.5, 0.1, 1.2, 0.0], [3.0, 1.0, 4.0, 9.0])
    assert list(d.t) == [0.0, 0.1, 0.5, 1.2]
    assert list(d.before(1.0).D) == [1.0, 3.0]
    assert d.pv(1.0, 0.05) == pytest.approx(np.exp(-0.005) + 3.0 * np.exp(-0.025))


def test_forward_grows_net_spot_at_carry():
    d = dv.Dividends.of([0.25, 0.75], 1.5)
    F = dv.forward(100.0, 1.0, 0.04, d, 0.01)
    expected = 100.0 * np.exp(0.03) - 1.5 * np.exp(0.03 * 0.75) - 1.5 * np.exp(0.03 * 0.25)
    assert F == pytest.approx(expected, rel=1e-14)


def test_exact_european_without_dividends_is_black_scholes():
    K = np.array([80.0, 100.0, 125.0])
    for kind in ("call", "put"):
        got = dv.european(100.0, K, 1.0, 0.03, 0.25, dv.Dividends.of(), 0.01, kind)
        assert got == pytest.approx(bs.price(100.0, K, 1.0, 0.03, 0.25, 0.01, kind), rel=1e-13)


def test_exact_european_satisfies_parity_with_discrete_dividends():
    K = np.array([70.0, 100.0, 140.0])
    c = dv.european(100.0, K, 3.0, 0.05, 0.2, PAPER, 0.004, "call")
    p = dv.european(100.0, K, 3.0, 0.05, 0.2, PAPER, 0.004, "put")
    F = dv.forward(100.0, 3.0, 0.05, PAPER, 0.004)
    assert c - p == pytest.approx(np.exp(-0.15) * (F - K), abs=1e-10)


def test_exact_european_agrees_with_monte_carlo():
    K = np.array([90.0, 100.0, 115.0])
    big = dv.Dividends.of([0.3, 0.7], [6.0, 4.0])
    ST = dv.terminal(100.0, 1.0, 0.05, 0.35, big, n_paths=400_000, rng=np.random.default_rng(3))
    pay = np.maximum(ST[:, None] - K, 0.0) * np.exp(-0.05)
    mc, se = pay.mean(axis=0), pay.std(axis=0) / np.sqrt(len(ST))
    exact = dv.european(100.0, K, 1.0, 0.05, 0.35, big)
    assert np.all(np.abs(mc - exact) < 4 * se)


def test_dividend_larger_than_the_stock_takes_it_to_zero():
    huge = dv.Dividends.of([0.5], 1e6)
    put = dv.european(100.0, 90.0, 1.0, 0.05, 0.3, huge, kind="put")
    call = dv.european(100.0, 90.0, 1.0, 0.05, 0.3, huge)
    assert put == pytest.approx(90.0 * np.exp(-0.05), rel=1e-12)
    assert call == pytest.approx(0.0, abs=1e-12)
    amer = dv.price(100.0, 90.0, 1.0, 0.05, 0.3, huge, kind="put", n=200)
    assert float(amer) == pytest.approx(90.0 * np.exp(-0.025), rel=1e-12)


def test_escrowed_misprices_and_bos_vandermark_fixes_most_of_it():
    K = np.linspace(60.0, 160.0, 11)
    exact = dv.european(100.0, K, 3.0, 0.05, 0.2, PAPER)
    escrowed = dv.escrowed(100.0, K, 3.0, 0.05, 0.2, PAPER)
    bv = dv.bos_vandermark(100.0, K, 3.0, 0.05, 0.2, PAPER)
    assert np.all(escrowed < exact)
    assert np.max(exact - escrowed) > 0.25
    assert np.max(np.abs(bv - exact)) < 0.015


@pytest.mark.parametrize("kind", ["call", "put"])
def test_lattice_european_converges_to_the_integral(kind):
    K = np.array([140.0, 165.0, 190.0])
    exact = dv.european(**SKEWED, K=K, sigma=0.3, divs=QUARTERLY, q=0.007, kind=kind)
    errs = [
        np.max(
            np.abs(
                dv.price(
                    **SKEWED,
                    K=K,
                    sigma=0.3,
                    divs=QUARTERLY,
                    q=0.007,
                    kind=kind,
                    n=n,
                    american=False,
                )
                - exact
            )
        )
        for n in (100, 400)
    ]
    assert errs[1] < 1e-5
    assert errs[1] < errs[0]


def test_lattice_without_dividends_matches_the_crr_american_put():
    args = dict(S=100.0, K=105.0, T=1.0, r=0.05, sigma=0.3, q=0.02)
    ref = trees.binomial(**args, kind="put", n=8000, american=True)
    got = dv.price(
        args["S"],
        args["K"],
        args["T"],
        args["r"],
        args["sigma"],
        dv.Dividends.of(),
        args["q"],
        "put",
        n=800,
    )
    assert float(got) == pytest.approx(ref, abs=2e-3)


@pytest.mark.parametrize("S, ref", [(80.0, 7.180), (100.0, 18.526), (120.0, 34.033)])
def test_paper_benchmark_american_calls(S, ref):
    assert float(dv.price(S, 100.0, 3.0, 0.05, 0.2, PAPER)) == pytest.approx(ref, abs=1.5e-3)


def test_call_is_never_exercised_when_dividend_is_below_interest_on_strike():
    amer = dv.price(100.0, 100.0, 3.0, 0.05, 0.2, PAPER, n=400)
    euro = dv.european(100.0, 100.0, 3.0, 0.05, 0.2, PAPER)
    assert 2.0 < 100.0 * (1.0 - np.exp(-0.05))
    assert float(amer) == pytest.approx(float(euro), abs=2e-5)


def test_flat_yield_with_the_paper_numbers_misses_by_31_cents():
    flat = trees.binomial(100.0, 100.0, 3.0, 0.05, 0.2, 0.013, n=4000, american=True)
    assert flat == pytest.approx(18.213, abs=2e-3)
    assert float(dv.price(100.0, 100.0, 3.0, 0.05, 0.2, PAPER)) - flat > 0.3


def test_big_dividend_makes_early_exercise_worth_something():
    big = dv.Dividends.of([0.5], 5.0)
    amer = float(dv.price(100.0, 100.0, 1.0, 0.05, 0.3, big))
    euro = float(dv.european(100.0, 100.0, 1.0, 0.05, 0.3, big))
    assert amer - euro > 0.2


def test_odd_ex_dates_converge_without_oscillation():
    K = np.array([140.0, 165.0, 190.0])
    ref = dv.price(**SKEWED, K=K, sigma=0.3, divs=QUARTERLY, q=0.007, n=6000)
    errs = np.array(
        [
            dv.price(**SKEWED, K=K, sigma=0.3, divs=QUARTERLY, q=0.007, n=n) - ref
            for n in range(200, 240, 7)
        ]
    )
    assert np.max(np.abs(errs)) < 5e-4


@pytest.mark.parametrize("kind", ["call", "put"])
def test_bermudan_lattice_sits_inside_the_lsm_interval(kind):
    big = dv.Dividends.of([0.5], 5.0)
    dates = np.arange(1, 51) / 50
    tree = float(dv.price(100.0, 100.0, 1.0, 0.05, 0.3, big, kind=kind, n=800, exercise=dates))
    model = lsm.DividendGBM(r=0.05, sigma=0.3, divs=big)
    b = lsm.price(
        model,
        100.0,
        100.0,
        1.0,
        n_dates=50,
        kind=kind,
        n_fit=50_000,
        n_paths=50_000,
        n_outer=300,
        n_inner=100,
        seed=1,
    )
    lo, hi = b.interval()
    assert lo < tree < hi


def test_bermudan_below_american_above_european():
    big = dv.Dividends.of([0.5], 5.0)
    args = (100.0, 100.0, 1.0, 0.05, 0.3, big)
    amer = float(dv.price(*args, kind="put"))
    berm = float(dv.price(*args, kind="put", exercise=[0.25, 0.5, 0.75]))
    euro = float(dv.european(*args, kind="put"))
    assert euro < berm < amer


def test_lsm_european_restarts_the_dividend_clock():
    big = dv.Dividends.of([0.5, 0.8], [3.0, 2.0])
    model = lsm.DividendGBM(r=0.05, sigma=0.3, divs=big)
    state = np.vstack([np.log([90.0, 110.0]), [0.25, 0.25]])
    got = model.european(state, 100.0, 0.75, "call")
    rest = dv.Dividends.of([0.25, 0.55], [3.0, 2.0])
    want = dv.european(np.array([90.0, 110.0]), 100.0, 0.75, 0.05, 0.3, rest, n=32)
    assert got == pytest.approx(want, rel=1e-12)
    on_ex = np.vstack([np.log([90.0]), [0.5]])
    shifted = dv.european(87.0, 100.0, 0.5, 0.05, 0.3, dv.Dividends.of([0.3], 2.0), n=32)
    assert model.european(on_ex, 100.0, 0.5, "call")[0] == pytest.approx(float(shifted))


def smile(K):
    x = np.log(K / SKEWED["S"])
    return 0.25 - 0.4 * x + 0.3 * x * x


def test_implied_vol_round_trips_american_prices():
    K = np.arange(140.0, 195.0, 5.0)
    for kind in ("call", "put"):
        px = dv.price(**SKEWED, K=K, sigma=smile(K), divs=QUARTERLY, q=0.007, kind=kind, n=200)
        iv = dv.implied_vol(px, **SKEWED, K=K, divs=QUARTERLY, q=0.007, kind=kind, n=200)
        assert iv == pytest.approx(smile(K), abs=1e-7)


def test_implied_vol_is_nan_below_intrinsic():
    iv = dv.implied_vol([10.0, 8.0], **SKEWED, K=[150.0, 160.0], divs=QUARTERLY, kind="call")
    assert np.isnan(iv[0])
    assert np.isfinite(iv[1])
    warm = dv.implied_vol(
        [10.0, 8.0], **SKEWED, K=[150.0, 160.0], divs=QUARTERLY, kind="call", guess=0.3
    )
    assert np.isnan(warm[0])
    assert warm[1] == pytest.approx(iv[1], abs=1e-7)


def counting(monkeypatch):
    calls = []
    price = dv.price

    def counted(*args, **kwargs):
        calls.append(1)
        return price(*args, **kwargs)

    monkeypatch.setattr(dv, "price", counted)
    return calls


@pytest.mark.parametrize("guess", [0.3, 0.05, 2.5, 9.0, [0.3, 0.25, 0.2]])
def test_any_guess_lands_on_the_cold_answer(guess):
    K = np.array([150.0, 165.0, 180.0])
    px = dv.price(**SKEWED, K=K, sigma=smile(K), divs=QUARTERLY, q=0.007, kind="put")
    cold = dv.implied_vol(px, **SKEWED, K=K, divs=QUARTERLY, q=0.007, kind="put")
    warm = dv.implied_vol(px, **SKEWED, K=K, divs=QUARTERLY, q=0.007, kind="put", guess=guess)
    assert warm == pytest.approx(cold, abs=1e-7)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_close_guess_halves_the_lattice_calls(monkeypatch, kind):
    K = np.arange(140.0, 195.0, 5.0)
    px = dv.price(**SKEWED, K=K, sigma=smile(K), divs=QUARTERLY, q=0.007, kind=kind)
    calls = counting(monkeypatch)
    dv.implied_vol(px, **SKEWED, K=K, divs=QUARTERLY, q=0.007, kind=kind)
    cold = len(calls)
    guess = smile(K) + 0.002
    dv.implied_vol(px, **SKEWED, K=K, divs=QUARTERLY, q=0.007, kind=kind, guess=guess)
    assert len(calls) - cold <= cold // 2


@pytest.fixture(scope="module")
def chain():
    K = np.arange(140.0, 195.0, 5.0)
    c = dv.price(**SKEWED, K=K, sigma=smile(K), divs=QUARTERLY, q=0.007, kind="call", n=1600)
    p = dv.price(**SKEWED, K=K, sigma=smile(K), divs=QUARTERLY, q=0.007, kind="put", n=1600)
    i = dv.near_forward(c, p)
    return K[i], c[i], p[i]


def test_near_forward_picks_the_strikes_around_the_forward(chain):
    K, _, _ = chain
    F = dv.forward(SKEWED["S"], SKEWED["T"], SKEWED["r"], QUARTERLY, 0.007)
    assert len(K) == 6
    assert K.min() < F < K.max()


def test_implied_borrow_recovers_the_carry(chain):
    q = dv.implied_borrow(SKEWED["S"], *chain, SKEWED["T"], SKEWED["r"], QUARTERLY)
    assert q == pytest.approx(0.007, abs=5e-5)


def test_implied_dividend_recovers_the_scale(chain):
    scale = dv.implied_dividend(SKEWED["S"], *chain, SKEWED["T"], SKEWED["r"], QUARTERLY, q=0.007)
    assert scale == pytest.approx(1.0, abs=5e-3)


def test_implied_dividend_sees_a_raise():
    K = np.arange(150.0, 185.0, 5.0)
    raised = dv.Dividends(QUARTERLY.t, 1.25 * QUARTERLY.D)
    c = dv.price(**SKEWED, K=K, sigma=smile(K), divs=raised, kind="call", n=800)
    p = dv.price(**SKEWED, K=K, sigma=smile(K), divs=raised, kind="put", n=800)
    scale = dv.implied_dividend(SKEWED["S"], K, c, p, SKEWED["T"], SKEWED["r"], QUARTERLY)
    assert scale == pytest.approx(1.25, abs=5e-3)


def test_implied_dividend_needs_a_dividend():
    with pytest.raises(ValueError):
        dv.implied_dividend(165.0, [160.0], [8.0], [3.0], 0.01, 0.04, QUARTERLY)


def test_weights_ignore_a_bad_quote(chain):
    K, c, p = chain
    c = c.copy()
    c[0] += 0.5
    w = np.ones_like(K)
    w[0] = 1e-9
    q = dv.implied_borrow(SKEWED["S"], K, c, p, SKEWED["T"], SKEWED["r"], QUARTERLY, weights=w)
    biased = dv.implied_borrow(SKEWED["S"], K, c, p, SKEWED["T"], SKEWED["r"], QUARTERLY)
    assert q == pytest.approx(0.007, abs=5e-5)
    assert abs(biased - 0.007) > 5e-4


def test_european_equivalent_strips_the_lattice_premium():
    S, T, r, q, sigma = 100.0, 0.5, 0.045, 0.004, 0.3
    K = np.array([85.0, 95.0, 100.0, 105.0, 115.0])
    d = dv.Dividends.of([0.1, 0.35], 1.2)
    for kind in ("call", "put"):
        amer = dv.price(S, K, T, r, sigma, d, q, kind, n=200)
        euro = dv.european_equivalent(amer, S, K, T, r, d, q, kind, n=200)
        assert euro == pytest.approx(dv.european(S, K, T, r, sigma, d, q, kind), abs=2e-3)
        assert np.all(euro <= amer + 1e-12)


def test_european_equivalent_is_nan_below_intrinsic():
    d = dv.Dividends.of([0.2], 1.0)
    out = dv.european_equivalent([1.0, 32.0], 100.0, [80.0, 70.0], 0.5, 0.04, d, kind="call")
    assert np.isnan(out[0]) and np.isfinite(out[1])


def test_implied_carry_inverts_the_forward():
    F = dv.forward(100.0, 0.8, 0.04, QUARTERLY, 0.0123)
    assert dv.implied_carry(F, 100.0, 0.8, 0.04, QUARTERLY) == pytest.approx(0.0123, abs=1e-12)


def test_root_evaluates_each_point_once():
    seen = []

    def g(q):
        seen.append(q)
        return np.tanh(q - 0.013)

    assert dv._root(g, -0.05, 0.05, 0.1, 1e-12) == pytest.approx(0.013, abs=1e-12)
    assert len(seen) == len(set(seen))


def test_implied_borrow_from_a_narrow_start_matches_the_default(chain):
    args = (SKEWED["S"], *chain, SKEWED["T"], SKEWED["r"], QUARTERLY)
    wide = dv.implied_borrow(*args)
    assert dv.implied_borrow(*args, q0=0.03, width=0.002) == pytest.approx(wide, abs=1e-7)


@needs_core
@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize(
    "american, exercise", [(True, None), (False, None), (True, [0.1, 0.31, 0.45])]
)
def test_cpp_lattice_matches_numpy(kind, american, exercise):
    K = np.arange(120.0, 215.0, 5.0)
    args = dict(**SKEWED, K=K, sigma=smile(K), divs=QUARTERLY, q=0.007, kind=kind, n=150)
    args.update(american=american, exercise=exercise)
    want = dv.price(**args)
    got = dv.price(**args, backend="cpp")
    assert got == pytest.approx(want, rel=1e-12, abs=1e-12)


@needs_core
def test_cpp_lattice_handles_a_dividend_bigger_than_the_stock():
    big = dv.Dividends.of([0.5, 0.5], [40.0, 30.0])
    K = np.array([60.0, 100.0])
    want = dv.price(100.0, K, 1.0, 0.05, 0.3, big, kind="put", n=120)
    assert dv.price(100.0, K, 1.0, 0.05, 0.3, big, kind="put", n=120, backend="cpp") == (
        pytest.approx(want, rel=1e-12)
    )


@needs_core
def test_cpp_borrow_matches_numpy(chain):
    args = (SKEWED["S"], *chain, SKEWED["T"], SKEWED["r"], QUARTERLY)
    assert dv.implied_borrow(*args, backend="cpp") == pytest.approx(
        dv.implied_borrow(*args), abs=1e-10
    )


@needs_core
def test_cpp_lattice_rejects_a_zero_vol():
    with pytest.raises(ValueError, match="sigma"):
        dv.price(100.0, 100.0, 1.0, 0.05, 0.0, QUARTERLY, backend="cpp")


def test_root_pulls_an_endpoint_in_from_where_no_vol_exists():
    def g(q):
        return q - 0.01 if q > -0.03 else np.nan

    assert dv._root(g, -0.05, 0.05, 0.1, 1e-12) == pytest.approx(0.01, abs=1e-12)
    with pytest.raises(ValueError, match="both"):
        dv._root(lambda q: np.nan, -0.05, 0.05, 0.1, 1e-12)
