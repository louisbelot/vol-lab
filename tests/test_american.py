import numpy as np
import pytest

from vollab import american, bs, pde, trees
from vollab.iv import implied_vol


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("K", [70.0, 100.0, 135.0])
def test_lr_pair_matches_scalar_tree(kind, K):
    args = (100.0, K, 1.5, 0.05, 0.3, 0.02, kind, 201)
    amer, euro = american.lr_pair(*args)
    assert amer == pytest.approx(trees.binomial(*args, american=True, method="lr"), abs=1e-12)
    assert euro == pytest.approx(trees.binomial(*args, american=False, method="lr"), abs=1e-12)


def test_lr_pair_broadcasts():
    K = np.array([[80.0, 90.0], [110.0, 120.0]])
    amer, euro = american.lr_pair(100.0, K, 1.0, 0.04, np.array([0.2, 0.3]), 0.01, "put")
    assert amer.shape == euro.shape == (2, 2)
    assert np.all(amer > euro)
    single, _ = american.lr_pair(100.0, 120.0, 1.0, 0.04, 0.3, 0.01, "put")
    assert amer[1, 1] == pytest.approx(single, rel=1e-14)


def test_call_without_dividends_is_never_exercised():
    amer, euro = american.lr_pair(100.0, np.linspace(60, 160, 11), 2.0, 0.05, 0.25, 0.0, "call")
    np.testing.assert_allclose(amer, euro, rtol=1e-13)
    px = bs.price(100.0, 110.0, 2.0, 0.05, 0.25)
    E, n_iter = american.european_equivalent(px, 100.0, 110.0, 2.0, 0.05, 0.0, "call")
    assert E == pytest.approx(px, rel=1e-13)
    assert n_iter == 1


@pytest.mark.parametrize(
    ("K", "kind"), [(60.0, "put"), (80.0, "put"), (95.0, "put"), (115.0, "call")]
)
def test_recovers_vol_from_pde_american_prices(K, kind):
    S, T, r, q, sigma = 100.0, 2.0, 0.045, 0.013, 0.22
    amer = pde.price(S, K, T, r, sigma, q, kind=kind, american=True, nx=1500, nt=1500).price
    E, n_iter = american.european_equivalent(amer, S, K, T, r, q, kind)
    assert implied_vol(E, S, K, T, r, q, kind) == pytest.approx(sigma, abs=1e-4)
    assert E == pytest.approx(bs.price(S, K, T, r, sigma, q, kind), abs=2e-3)
    assert n_iter <= 10


def test_ignoring_early_exercise_overstates_put_vol():
    S, K, T, r, q, sigma = 100.0, 95.0, 2.0, 0.045, 0.013, 0.22
    amer = trees.binomial(S, K, T, r, sigma, q, "put", 2001, american=True, method="lr")
    naive = implied_vol(amer, S, K, T, r, q, "put")
    E, _ = american.european_equivalent(amer, S, K, T, r, q, "put")
    assert naive - sigma > 0.01
    assert abs(implied_vol(E, S, K, T, r, q, "put") - sigma) < 5e-5


def test_error_shrinks_with_steps():
    S, K, T, r, q, sigma = 100.0, 80.0, 2.0, 0.045, 0.013, 0.22
    amer = trees.binomial(S, K, T, r, sigma, q, "put", 4001, american=True, method="lr")
    errs = []
    for n in (51, 201, 801):
        E, _ = american.european_equivalent(amer, S, K, T, r, q, "put", n=n)
        errs.append(abs(implied_vol(E, S, K, T, r, q, "put") - sigma))
    assert errs[0] > 3 * errs[1] > 9 * errs[2]
