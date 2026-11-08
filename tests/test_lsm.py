import numpy as np
import pytest

from vollab import bs, lsm
from vollab.heston import Heston

LS = dict(S0=36.0, K=40.0, T=1.0)
GBM = lsm.GBM(r=0.06, sigma=0.2)
SMALL = dict(n_fit=20_000, n_paths=20_000, n_outer=200, n_inner=100)

IT = Heston(v0=0.0625, kappa=5.0, theta=0.16, xi=0.9, rho=0.1)
IKONEN_TOIVANEN = {9.0: 1.107629, 10.0: 0.520038, 11.0: 0.213681}


def bermudan_put(S, K, T, r, sigma, n_dates, per=100):
    n = n_dates * per
    dt = T / n
    u = np.exp(sigma * np.sqrt(dt))
    p = (np.exp(r * dt) - 1 / u) / (u - 1 / u)
    disc = np.exp(-r * dt)
    V = np.maximum(K - S * u ** (2 * np.arange(n + 1) - n), 0.0)
    for i in range(n - 1, -1, -1):
        V = disc * (p * V[1:] + (1 - p) * V[:-1])
        if i and i % per == 0:
            V = np.maximum(V, K - S * u ** (2 * np.arange(i + 1) - i))
    return V[0]


@pytest.fixture(scope="module")
def ls_policy():
    return lsm.fit(GBM, **LS, n_dates=50, n_paths=20_000, seed=11)


def test_bermudan_tree_reproduces_longstaff_schwartz_benchmark():
    assert bermudan_put(36.0, 40.0, 1.0, 0.06, 0.2, 50) == pytest.approx(4.478, abs=5e-4)


@pytest.mark.parametrize("seed", [1, 2])
def test_interval_contains_bermudan_put(seed):
    ref = bermudan_put(36.0, 40.0, 1.0, 0.06, 0.2, 50)
    b = lsm.price(GBM, **LS, n_dates=50, **SMALL, seed=seed)
    lo, hi = b.interval()
    assert lo <= ref <= hi
    assert b.lower.price < ref < b.upper
    assert hi - lo < 0.03


@pytest.mark.parametrize("S0", IKONEN_TOIVANEN)
def test_heston_interval_brackets_ikonen_toivanen(S0):
    ref = IKONEN_TOIVANEN[S0]
    model = lsm.HestonQE(IT, r=0.1)
    b = lsm.price(model, S0, 10.0, 0.25, n_dates=50, **SMALL, seed=3)
    lo, hi = b.interval()
    assert lo <= ref
    assert hi >= ref - 2e-3
    assert hi - lo < 1e-2


def test_single_exercise_date_is_european():
    b = lsm.price(GBM, **LS, n_dates=1, **SMALL, control=False, seed=5)
    euro = bs.price(36.0, 40.0, 1.0, 0.06, 0.2, kind="put")
    assert b.gap.price == 0.0
    assert b.lower.price == pytest.approx(euro, abs=4 * b.lower.stderr)


def test_call_without_dividends_is_european():
    b = lsm.price(GBM, 40.0, 40.0, 1.0, n_dates=20, kind="call", **SMALL, seed=6)
    euro = bs.price(40.0, 40.0, 1.0, 0.06, 0.2, kind="call")
    lo, hi = b.interval()
    assert lo <= euro <= hi
    assert b.gap.price < 0.01


def test_dual_bound_holds_for_a_bad_policy(ls_policy):
    never = lsm.Policy(GBM, 36.0, 40.0, 1.0, "put", np.full_like(ls_policy.coef, np.nan))
    euro = bs.price(36.0, 40.0, 1.0, 0.06, 0.2, kind="put")
    low = lsm.lower(never, 20_000, seed=7, control=True)
    assert low.price == pytest.approx(euro, abs=1e-9)
    b = lsm.Bounds(low, lsm.gap(never, 200, 100, seed=8, control=True))
    assert b.upper > bermudan_put(36.0, 40.0, 1.0, 0.06, 0.2, 50) + 0.1


def test_european_control_shrinks_lower_stderr(ls_policy):
    plain = lsm.lower(ls_policy, 20_000, seed=9)
    ctl = lsm.lower(ls_policy, 20_000, seed=9, control=True)
    assert ctl.stderr < 0.15 * plain.stderr
    assert ctl.price == pytest.approx(plain.price, abs=4 * plain.stderr)


def test_inner_control_shrinks_gap(ls_policy):
    plain = lsm.gap(ls_policy, 200, 100, seed=10)
    ctl = lsm.gap(ls_policy, 200, 100, seed=10, control=True)
    assert ctl.price < 0.25 * plain.price
    assert ctl.stderr < 0.5 * plain.stderr


def test_more_inner_paths_tighten_the_gap(ls_policy):
    coarse = lsm.gap(ls_policy, 300, 20, seed=12)
    fine = lsm.gap(ls_policy, 300, 400, seed=12)
    assert fine.price < 0.5 * coarse.price


def test_heston_european_matches_cos():
    model = lsm.HestonQE(IT, r=0.1)
    S = np.array([8.0, 9.5, 10.0, 12.0])
    v = np.array([0.0, 0.01, 0.0625, 0.4])
    tau = 0.2
    got = model.european(np.vstack([np.log(S), v]), 10.0, tau, "put")
    for i in range(len(S)):
        h = Heston(v[i], IT.kappa, IT.theta, IT.xi, IT.rho)
        ref = h.price(S[i] * np.exp(0.1 * tau), 10.0, tau, np.exp(-0.1 * tau), "put")[0]
        assert got[i] == pytest.approx(ref, abs=1e-8)


def test_heston_european_short_maturity_mixed_variance():
    rng = np.random.default_rng(0)
    state = np.vstack([np.log(rng.uniform(7.0, 13.0, 2000)), rng.gamma(2.0, 0.04, 2000)])
    model = lsm.HestonQE(IT, r=0.1)
    fine = lsm.HestonQE(IT, r=0.1, N=1024)
    for tau in (0.005, 0.05):
        np.testing.assert_allclose(
            model.european(state, 10.0, tau, "call"),
            fine.european(state, 10.0, tau, "call"),
            atol=1e-6,
        )


def test_policy_exercises_deep_in_the_money(ls_policy):
    state = GBM.initial(1.0, 3)
    state[0] = np.log([20.0, 38.0, 45.0])
    h = ls_policy.payoff(25, state)
    assert ls_policy.stop(25, state, h).tolist() == [True, False, False]
