import numpy as np
import pytest

from vollab import alo, american, bs

ANDERSEN = 0.10695270275


def test_andersen_benchmark_premium():
    euro = bs.price(100.0, 100.0, 1.0, 0.05, 0.25, 0.05, "put")
    fine = alo.price(100.0, 100.0, 1.0, 0.05, 0.25, 0.05, n=32, h=0.125, tol=1e-13, m=200)
    assert fine - euro == pytest.approx(ANDERSEN, abs=5e-11)
    fast = alo.price(100.0, 100.0, 1.0, 0.05, 0.25, 0.05)
    assert fast - euro == pytest.approx(ANDERSEN, abs=5e-9)


CASES = [
    (1.0, 0.05, 0.0, 0.25, "put"),
    (0.5, 0.03, 0.06, 0.3, "put"),
    (3.0, 0.08, 0.02, 0.2, "put"),
    (0.1, 0.02, 0.0, 0.15, "put"),
    (1.0, 0.1, 0.0, 0.05, "put"),
    (2.0, 0.03, 0.07, 0.3, "call"),
    (0.75, 0.01, 0.04, 0.2, "call"),
]


@pytest.mark.parametrize(("T", "r", "q", "sigma", "kind"), CASES)
def test_matches_ten_thousand_step_tree(T, r, q, sigma, kind):
    K = np.array([80.0, 95.0, 100.0, 105.0, 120.0])
    px = alo.price(100.0, K, T, r, sigma, q, kind)
    coarse, _ = american.lr_pair(100.0, K, T, r, sigma, q, kind, 2501)
    tree, _ = american.lr_pair(100.0, K, T, r, sigma, q, kind, 10001)
    np.testing.assert_allclose(px, tree, rtol=2.5e-5, atol=2.5e-4)
    assert np.all(np.abs(px - tree) <= np.abs(px - coarse) + 1e-9)


def test_hull_put():
    px = alo.price(50.0, 50.0, 5 / 12, 0.1, 0.4, kind="put")
    tree, _ = american.lr_pair(50.0, 50.0, 5 / 12, 0.1, 0.4, 0.0, "put", 10001)
    assert px == pytest.approx(tree, abs=2e-5)
    assert px == pytest.approx(4.2842, abs=1e-4)


@pytest.mark.parametrize(("T", "r", "q", "sigma"), [(1.0, 0.05, 0.0, 0.25), (3.0, 0.08, 0.02, 0.2)])
def test_value_matching_at_the_boundary(T, r, q, sigma):
    b = alo.solve(T, r, q, sigma, h=0.0625, tol=1e-13, m=200)
    x = float(b(T))
    v = bs.price(x, 1.0, T, r, sigma, q, "put") + b.premium(x)
    assert v == pytest.approx(1.0 - x, abs=1e-12)


def test_smooth_pasting():
    b = alo.solve(1.0, 0.05, 0.01, 0.3, n=24, tol=1e-12, m=200)
    x, dx = float(b(1.0)), 1e-5

    def v(y):
        return bs.price(y, 1.0, 1.0, 0.05, 0.3, 0.01, "put") + b.premium(y)

    assert (v(x + dx) - v(x)) / dx == pytest.approx(-1.0, abs=2e-4)


@pytest.mark.parametrize(("r", "q"), [(0.05, 0.0), (0.05, 0.02), (0.03, 0.06)])
def test_boundary_shape(r, q):
    b = alo.solve(2.0, r, q, 0.3)
    tau = np.linspace(0.0, 2.0, 201)
    B = b(tau)
    assert B[0] == pytest.approx(min(1.0, r / q) if q else 1.0, abs=1e-8)
    assert np.all(np.diff(B) < 0.0)
    assert np.all(B > alo.perpetual(r, q, 0.3))


def test_long_dated_boundary_approaches_perpetual():
    r, q, sigma = 0.06, 0.01, 0.3
    b = alo.solve(200.0, r, q, sigma, n=32)
    assert float(b(200.0)) == pytest.approx(alo.perpetual(r, q, sigma), rel=2e-3)


def test_perpetual_put_boundary():
    r, sigma = 0.05, 0.3
    lam = -2.0 * r / sigma**2
    assert alo.perpetual(r, 0.0, sigma) == pytest.approx(lam / (lam - 1.0), rel=1e-14)


@pytest.mark.parametrize(("T", "r", "q", "sigma"), [(1.0, 0.05, 0.05, 0.25), (2.0, 0.05, 0.0, 0.3)])
def test_schemes_agree(T, r, q, sigma):
    a = alo.solve(T, r, q, sigma, scheme="A", n=32, h=0.0625, tol=1e-12, m=300)
    b = alo.solve(T, r, q, sigma, scheme="B", n=32, h=0.0625, tol=1e-12, m=300)
    assert a(T) == pytest.approx(b(T), rel=5e-8)
    x = np.linspace(0.8, 1.3, 11)
    np.testing.assert_allclose(a.put(x), b.put(x), atol=1e-11)
    assert b.iterations < a.iterations


def test_no_arbitrage_shape():
    K = np.linspace(60.0, 160.0, 101)
    for kind in ("call", "put"):
        px = alo.price(100.0, K, 1.5, 0.04, 0.3, 0.03, kind)
        euro = bs.price(100.0, K, 1.5, 0.04, 0.3, 0.03, kind)
        intrinsic = np.maximum(bs.payoff_sign(kind) * (100.0 - K), 0.0)
        assert np.all(px >= euro - 1e-12)
        assert np.all(px >= intrinsic - 1e-12)
        assert np.all(np.diff(px, 2) > -1e-10)
    lo = alo.price(100.0, K, 1.5, 0.04, 0.25, 0.03, "put")
    hi = alo.price(100.0, K, 1.5, 0.04, 0.35, 0.03, "put")
    assert np.all(hi >= lo)


def test_put_call_symmetry():
    call = alo.price(100.0, 90.0, 1.0, 0.03, 0.25, 0.06, "call")
    put = alo.price(90.0, 100.0, 1.0, 0.06, 0.25, 0.03, "put")
    assert call == pytest.approx(put, rel=1e-13)


def test_european_cases():
    K = np.array([90.0, 100.0, 110.0])
    call = alo.price(100.0, K, 1.0, 0.05, 0.2, 0.0, "call")
    np.testing.assert_allclose(call, bs.price(100.0, K, 1.0, 0.05, 0.2), rtol=1e-14)
    put = alo.price(100.0, K, 1.0, -0.01, 0.2, 0.0, "put")
    np.testing.assert_allclose(put, bs.price(100.0, K, 1.0, -0.01, 0.2, 0.0, "put"), rtol=1e-14)
    with pytest.raises(ValueError, match="two exercise"):
        alo.price(100.0, 100.0, 1.0, -0.01, 0.2, -0.02, "put")


def test_deep_itm_is_exercised():
    assert alo.price(40.0, 100.0, 1.0, 0.05, 0.2) == 60.0


def test_call_boundary_in_spot_terms():
    tau = np.array([0.25, 0.5, 1.0])
    Sb = alo.exercise_boundary(tau, 100.0, 1.0, 0.02, 0.25, 0.05, "call")
    assert np.all(Sb > 100.0)
    px = alo.price(Sb[-1] * 1.001, 100.0, 1.0, 0.02, 0.25, 0.05, "call")
    assert px == pytest.approx(Sb[-1] * 1.001 - 100.0, abs=1e-12)


def test_unknown_scheme():
    with pytest.raises(ValueError, match="scheme"):
        alo.solve(1.0, 0.05, 0.0, 0.2, scheme="C")
