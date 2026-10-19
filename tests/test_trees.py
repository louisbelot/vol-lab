import numpy as np
import pytest

from vollab import bs, trees

HULL_PUT = dict(S=50.0, K=50.0, T=5 / 12, r=0.1, sigma=0.4, kind="put")


def test_hull_five_step_american_put():
    # Hull's worked 5-step CRR tree for this put gives 4.49 (4.488459 to six places).
    assert trees.binomial(**HULL_PUT, n=5, american=True) == pytest.approx(4.488459, abs=1e-6)


def test_leisen_reimer_is_second_order():
    exact = bs.price(50, 50, 5 / 12, 0.1, 0.4, kind="put")
    err = [abs(trees.binomial(**HULL_PUT, n=n, method="lr") - exact) for n in (101, 201, 401)]
    assert err[2] < 1e-5
    for coarse, fine in zip(err, err[1:], strict=False):
        assert 3.5 < coarse / fine < 4.5


@pytest.mark.parametrize("kind", ["call", "put"])
def test_european_trees_converge_to_black_scholes(kind):
    args = dict(S=100.0, K=95.0, T=0.8, r=0.04, sigma=0.25, q=0.01, kind=kind)
    exact = bs.price(**args)
    assert trees.binomial(**args, n=1000) == pytest.approx(exact, abs=5e-3)
    assert trees.binomial(**args, n=301, method="lr") == pytest.approx(exact, abs=1e-5)
    assert trees.trinomial(**args, n=500) == pytest.approx(exact, abs=5e-3)


def test_american_call_without_dividends_is_european():
    args = dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2, kind="call")
    for method in ("crr", "lr"):
        euro = trees.binomial(**args, n=301, method=method)
        assert trees.binomial(**args, n=301, method=method, american=True) == pytest.approx(euro)
    euro = trees.trinomial(**args, n=300)
    assert trees.trinomial(**args, n=300, american=True) == pytest.approx(euro)


def test_put_call_symmetry_is_exact_on_crr():
    # McDonald-Schroder: C(S, K, r, q) = P(K, S, q, r). The two CRR trees map node by node.
    c = trees.binomial(50, 45, 0.75, 0.02, 0.3, 0.08, kind="call", n=300, american=True)
    p = trees.binomial(45, 50, 0.75, 0.08, 0.3, 0.02, kind="put", n=300, american=True)
    assert c == pytest.approx(p, rel=1e-12)


@pytest.mark.parametrize("S", [30.0, 45.0, 50.0, 60.0])
def test_american_put_bounds(S):
    args = dict(S=S, K=50.0, T=1.0, r=0.06, sigma=0.3, kind="put")
    euro = bs.price(**args)
    for v in (
        trees.binomial(**args, n=400, american=True),
        trees.binomial(**args, n=401, american=True, method="lr"),
        trees.trinomial(**args, n=400, american=True),
    ):
        assert v >= max(50.0 - S, euro)


def test_methods_agree_on_american_put():
    vals = [
        trees.binomial(**HULL_PUT, n=2000, american=True),
        trees.binomial(**HULL_PUT, n=2001, american=True, method="lr"),
        trees.trinomial(**HULL_PUT, n=2000, american=True),
    ]
    assert np.ptp(vals) < 1.5e-3


def test_rejects_unknown_method():
    with pytest.raises(ValueError):
        trees.binomial(**HULL_PUT, method="jr")
