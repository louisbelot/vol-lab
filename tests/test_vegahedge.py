import numpy as np
import pytest

from vollab import heston_mc as hm
from vollab import vegahedge as vh
from vollab.heston import Heston

SPY = Heston(v0=0.0276, kappa=3.55, theta=0.0505, xi=1.48, rho=-0.67)
T = 0.1
OPTIONS = [
    vh.Option(95.0, T, "put"),
    vh.Option(100.0, 0.25),
    vh.Option(92.0, 0.25, "put"),
    vh.Option(106.0, 0.25),
]
RUNS = {
    "bs_delta": (),
    "heston_delta": (),
    "mv_delta": (),
    "bs_vega": (1,),
    "heston_vega": (1,),
    "vanna_volga": (2, 1, 3),
}


@pytest.fixture(scope="module")
def book():
    S, v = hm.paths(SPY, 100.0, T, 32, 1000, seed=11)
    return vh.book(SPY, S, v, np.linspace(0.0, T, 33), OPTIONS, N=512)


def test_marks_settle_at_expiry(book):
    m, S = book.marks[0], book.S[-1]
    np.testing.assert_array_equal(m.price[-1], np.maximum(95.0 - S, 0.0))
    np.testing.assert_array_equal(m.delta[-1], -1.0 * (S < 95.0))
    assert np.all(np.isnan(m.iv[-1])) and np.all(np.isfinite(m.iv[:-1]))
    assert np.all(m.iv[:-1] > 0.0)


@pytest.mark.parametrize(
    "strategy, hedges", [("heston_vega", (0,)), ("bs_vega", (0,)), ("vanna_volga", (0, 1, 3))]
)
def test_hedging_with_the_target_itself_is_flat(book, strategy, hedges):
    np.testing.assert_allclose(vh.pnl(SPY, book, strategy, hedges), 0.0, atol=1e-9)


@pytest.mark.parametrize("strategy", list(RUNS))
def test_every_strategy_has_zero_mean_under_q(book, strategy):
    p = vh.pnl(SPY, book, strategy, RUNS[strategy])
    assert abs(p.mean()) < 4 * p.std() / np.sqrt(len(p))


def test_model_hedge_error_halves_with_four_times_the_rebalancing(book):
    fine = vh.pnl(SPY, book, "heston_vega", (1,)).std()
    coarse = vh.pnl(SPY, vh.thin(book, 4), "heston_vega", (1,)).std()
    assert 0.4 < fine / coarse < 0.65


def test_vega_hedges_and_minimum_variance_delta_cut_the_error(book):
    sd = {s: vh.pnl(SPY, book, s, hedges).std() for s, hedges in RUNS.items()}
    assert sd["mv_delta"] < sd["heston_delta"]
    assert sd["bs_vega"] < 0.6 * sd["bs_delta"]
    assert sd["heston_vega"] < sd["bs_vega"]


def test_short_and_long_are_mirror_images(book):
    short = vh.pnl(SPY, book, "vanna_volga", (2, 1, 3))
    long = vh.pnl(SPY, book, "vanna_volga", (2, 1, 3), side=1.0)
    np.testing.assert_allclose(long, -short, atol=1e-12)


def test_thin_keeps_every_kth_date(book):
    b = vh.thin(book, 8)
    assert len(b.t) == 5 and b.t[-1] == T
    np.testing.assert_array_equal(b.marks[2].price, book.marks[2].price[::8])
    with pytest.raises(ValueError):
        vh.thin(book, 5)


def test_pnl_checks_its_hedges(book):
    with pytest.raises(ValueError, match="needs 3"):
        vh.pnl(SPY, book, "vanna_volga", (1,))
    early = book._replace(options=(OPTIONS[1], OPTIONS[0]))
    with pytest.raises(ValueError, match="expire"):
        vh.pnl(SPY, early, "bs_vega", (1,))
