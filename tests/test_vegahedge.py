import numpy as np
import pytest

from vollab import bs, sabr
from vollab import heston_mc as hm
from vollab import vegahedge as vh
from vollab.heston import Heston
from vollab.sabr import SABR

SPY = Heston(v0=0.0276, kappa=3.55, theta=0.0505, xi=1.48, rho=-0.67)
RHO_XI = SPY.rho * SPY.xi
T = 0.1
OPTIONS = [
    vh.Option(95.0, T, "put"),
    vh.Option(100.0, 0.25),
    vh.Option(92.0, 0.25, "put"),
    vh.Option(106.0, 0.25),
]
RUNS = {
    "bs_delta": (),
    "model_delta": (),
    "mv_delta": (),
    "bs_vega": (1,),
    "model_vega": (1,),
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
    "strategy, hedges", [("model_vega", (0,)), ("bs_vega", (0,)), ("vanna_volga", (0, 1, 3))]
)
def test_hedging_with_the_target_itself_is_flat(book, strategy, hedges):
    np.testing.assert_allclose(vh.pnl(book, strategy, hedges), 0.0, atol=1e-9)


@pytest.mark.parametrize("strategy", list(RUNS))
def test_every_strategy_has_zero_mean_under_q(book, strategy):
    p = vh.pnl(book, strategy, RUNS[strategy], rho_xi=RHO_XI)
    assert abs(p.mean()) < 4 * p.std() / np.sqrt(len(p))


def test_model_hedge_error_halves_with_four_times_the_rebalancing(book):
    fine = vh.pnl(book, "model_vega", (1,)).std()
    coarse = vh.pnl(vh.thin(book, 4), "model_vega", (1,)).std()
    assert 0.4 < fine / coarse < 0.65


def test_vega_hedges_and_minimum_variance_delta_cut_the_error(book):
    sd = {s: vh.pnl(book, s, hedges, rho_xi=RHO_XI).std() for s, hedges in RUNS.items()}
    assert sd["mv_delta"] < sd["model_delta"]
    assert sd["bs_vega"] < 0.7 * sd["bs_delta"]
    assert sd["model_vega"] < sd["bs_vega"]


def test_short_and_long_are_mirror_images(book):
    short = vh.pnl(book, "vanna_volga", (2, 1, 3))
    long = vh.pnl(book, "vanna_volga", (2, 1, 3), side=1.0)
    np.testing.assert_allclose(long, -short, atol=1e-12)


def test_thin_keeps_every_kth_date(book):
    b = vh.thin(book, 8)
    assert len(b.t) == 5 and b.t[-1] == T
    np.testing.assert_array_equal(b.marks[2].price, book.marks[2].price[::8])
    with pytest.raises(ValueError):
        vh.thin(book, 5)


def test_pnl_checks_its_hedges(book):
    with pytest.raises(ValueError, match="needs 3"):
        vh.pnl(book, "vanna_volga", (1,))
    early = book._replace(options=(OPTIONS[1], OPTIONS[0]))
    with pytest.raises(ValueError, match="expire"):
        vh.pnl(early, "bs_vega", (1,))


SABR_WORLD = SABR(0.2, 1.0, -0.6, 1.0)


@pytest.fixture(scope="module")
def sabr_book():
    F, alpha = sabr.paths(SABR_WORLD, 100.0, T, 32, 1000, seed=12)
    return vh.sabr_book(SABR_WORLD, F, alpha, np.linspace(0.0, T, 33), OPTIONS)


def test_sabr_marks(sabr_book):
    m, F = sabr_book.marks[0], sabr_book.S
    iv = SABR_WORLD.vol(100.0, 95.0, T)
    assert m.iv[0, 0] == pytest.approx(iv, rel=1e-12)
    assert m.price[0, 0] == pytest.approx(bs.price(100.0, 95.0, T, 0.0, iv, kind="put"), rel=1e-12)
    np.testing.assert_array_equal(m.price[-1], np.maximum(95.0 - F[-1], 0.0))
    assert np.all(m.dv[:-1] > -1e-8) and np.all(m.delta[:-1] <= 0.0)


def test_sabr_vanna_volga_with_the_target_is_flat(sabr_book):
    np.testing.assert_allclose(vh.pnl(sabr_book, "vanna_volga", (0, 1, 3)), 0.0, atol=1e-9)


def test_sabr_hedge_ranking(sabr_book):
    rho_nu = SABR_WORLD.rho * SABR_WORLD.nu
    sd = {s: vh.pnl(sabr_book, s, h, rho_xi=rho_nu).std() for s, h in RUNS.items()}
    assert sd["mv_delta"] < sd["model_delta"]
    assert max(sd["bs_vega"], sd["model_vega"], sd["vanna_volga"]) < 0.7 * sd["bs_delta"]
