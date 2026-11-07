import numpy as np
import pytest
from backends import BACKENDS

from vollab import barrier, bs

HAUG = dict(S=100.0, T=0.5, r=0.08, q=0.04, sigma=0.25, rebate=3.0)
HAUG_TABLE = [
    ("down-out", "call", 95, (9.0246, 6.7924, 4.8759)),
    ("down-out", "call", 100, (3.0, 3.0, 3.0)),
    ("up-out", "call", 105, (2.6789, 2.3580, 2.3453)),
    ("down-in", "call", 95, (7.7627, 4.0109, 2.0576)),
    ("down-in", "call", 100, (13.8333, 7.8494, 3.9795)),
    ("up-in", "call", 105, (14.1112, 8.4482, 4.5910)),
    ("down-out", "put", 95, (2.2798, 2.2947, 2.6252)),
    ("down-out", "put", 100, (3.0, 3.0, 3.0)),
    ("up-out", "put", 105, (3.7760, 5.4932, 7.5187)),
    ("down-in", "put", 95, (2.9586, 6.5677, 11.9752)),
    ("down-in", "put", 100, (2.2845, 5.9085, 11.6465)),
    ("up-in", "put", 105, (1.4653, 3.3721, 7.0846)),
]
KINDS = [(b, k, H) for b, H in [("down-out", 90.0), ("up-out", 115.0)] for k in ("call", "put")]
CASE = dict(S=100.0, T=0.5, r=0.05, q=0.02, sigma=0.3)


@pytest.mark.parametrize("bar,kind,H,expected", HAUG_TABLE)
def test_haug_table(bar, kind, H, expected):
    got = [barrier.price(K=K, H=H, kind=kind, barrier=bar, **HAUG) for K in (90, 100, 110)]
    np.testing.assert_allclose(got, expected, atol=5e-5)


def test_nag_down_in_put():
    v = barrier.price(100, 100, 95, 0.5, 0.08, 0.3, 0.04, "put", "down-in", 3.0)
    assert v == pytest.approx(7.7988, abs=5e-5)


def test_beta_is_the_bgk_constant():
    assert barrier.BETA == pytest.approx(0.5826, abs=5e-5)


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("K", [80.0, 95.0, 100.0, 125.0])
@pytest.mark.parametrize("side,H", [("down", 90.0), ("up", 115.0)])
def test_in_plus_out_is_vanilla(kind, K, side, H):
    kw = dict(S=100.0, K=K, H=H, T=0.75, r=0.03, sigma=0.35, q=0.01, kind=kind)
    total = barrier.price(**kw, barrier=f"{side}-in") + barrier.price(**kw, barrier=f"{side}-out")
    vanilla = bs.price(100.0, K, 0.75, 0.03, 0.35, 0.01, kind)
    assert total == pytest.approx(float(vanilla), abs=1e-12)


def test_distant_barrier_is_vanilla():
    for bar, H in [("down-out", 1e-3), ("up-out", 1e5)]:
        v = barrier.price(100.0, 100.0, H, 1.0, 0.05, 0.2, kind="call", barrier=bar)
        assert v == pytest.approx(float(bs.price(100.0, 100.0, 1.0, 0.05, 0.2)), rel=1e-10)


def test_breached_spot():
    kw = dict(S=90.0, K=100.0, H=95.0, T=1.0, r=0.05, sigma=0.2, kind="put")
    assert barrier.price(**kw, barrier="down-out", rebate=2.0) == 2.0
    vanilla = float(bs.price(90.0, 100.0, 1.0, 0.05, 0.2, kind="put"))
    assert barrier.price(**kw, barrier="down-in", rebate=2.0) == vanilla
    with pytest.raises(ValueError, match="through"):
        barrier.mc(**kw, barrier="down-out")


def test_rejects_unknown_barrier():
    with pytest.raises(ValueError, match="barrier"):
        barrier.price(100.0, 100.0, 90.0, 1.0, 0.05, 0.2, barrier="double-out")


def test_bgk_moves_the_barrier_away_from_spot():
    assert barrier.bgk(90.0, 0.2, 1 / 252, "down-out") < 90.0
    assert barrier.bgk(110.0, 0.2, 1 / 252, "up-in") > 110.0


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("bar,kind,H", KINDS + [("down-in", "call", 90.0), ("up-in", "put", 115)])
def test_bridge_mc_is_unbiased_on_a_coarse_grid(backend, bar, kind, H):
    kw = dict(**CASE, K=100.0, H=H, kind=kind, barrier=bar)
    sim = barrier.mc(
        **kw, n_steps=8, n_paths=200_000, bridge=True, control=True, seed=7, backend=backend
    )
    assert abs(sim.price - barrier.price(**kw)) < 4 * sim.stderr


@pytest.mark.parametrize("backend", BACKENDS)
def test_grid_mc_overprices_a_knock_out(backend):
    kw = dict(**CASE, K=100.0, H=90.0, barrier="down-out")
    sim = barrier.mc(**kw, n_steps=8, n_paths=100_000, seed=7, backend=backend)
    assert sim.price - barrier.price(**kw) > 10 * sim.stderr


def test_control_and_antithetic_shrink_the_error():
    kw = dict(**CASE, K=100.0, H=80.0, barrier="down-out", n_steps=16, n_paths=100_000, seed=1)
    plain = barrier.mc(**kw, bridge=True)
    cv = barrier.mc(**kw, bridge=True, control=True)
    anti = barrier.mc(**kw, bridge=True, antithetic=True)
    assert anti.n == 50_000
    assert cv.stderr < 0.5 * plain.stderr
    assert anti.stderr < plain.stderr
