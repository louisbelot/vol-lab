import numpy as np
import pytest

from vollab import barrier, bs, localvol, ssvi
from vollab import double_barrier as db

MW = dict(S=100.0, K=110.0, L=80.0, U=130.0, T=0.5, r=0.05, sigma=0.25)
CASES = [
    dict(S=100.0, K=100.0, L=90.0, U=110.0, T=0.25, r=0.05, sigma=0.2, q=0.0),
    dict(S=100.0, K=95.0, L=70.0, U=140.0, T=1.0, r=0.03, sigma=0.35, q=0.02),
    dict(S=50.0, K=55.0, L=40.0, U=65.0, T=2.0, r=0.01, sigma=0.15, q=0.03),
    dict(S=100.0, K=105.0, L=95.0, U=112.0, T=0.05, r=0.04, sigma=0.3, q=0.01),
]
T_KNOTS = np.linspace(0.02, 2.5, 125)
SURF = ssvi.SSVI(T_KNOTS, 0.03 * T_KNOTS + 0.01 * T_KNOTS**1.5, rho=-0.6, eta=1.0, gamma=0.4)


def grid_mc(S, K, L, U, T, r, sigma, q, n_mon, n_paths, seed):
    rng = np.random.default_rng(seed)
    dt = T / n_mon
    x = np.full(n_paths, np.log(S))
    alive = np.ones(n_paths, dtype=bool)
    for _ in range(n_mon):
        x += (r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * rng.standard_normal(n_paths)
        alive &= (x > np.log(L)) & (x < np.log(U))
    y = np.exp(-r * T) * np.maximum(np.exp(x) - K, 0.0) * alive
    return y.mean(), y.std() / np.sqrt(n_paths)


def test_mathworks_flat():
    assert db.price(**MW) == pytest.approx(1.1073, abs=5e-5)


def test_mathworks_curved():
    assert db.price(**MW, curv=(-0.05, 0.05)) == pytest.approx(1.4548, abs=5e-5)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("kind", ["call", "put"])
def test_image_matches_eigen(case, kind):
    a = db.price(**case, kind=kind)
    b = db.price(**case, kind=kind, method="eigen")
    assert a == pytest.approx(b, rel=1e-8, abs=1e-12)


@pytest.mark.parametrize("case", CASES)
def test_no_touch_image_matches_eigen(case):
    args = {k: v for k, v in case.items() if k != "K"}
    assert db.no_touch(**args) == pytest.approx(db.no_touch(**args, method="eigen"), rel=1e-9)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_far_upper_barrier_is_down_out(kind):
    v = db.price(100.0, 100.0, 85.0, 1e6, 0.75, 0.04, 0.25, 0.01, kind)
    ref = barrier.price(100.0, 100.0, 85.0, 0.75, 0.04, 0.25, 0.01, kind, "down-out")
    assert v == pytest.approx(ref, rel=1e-12)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_far_lower_barrier_is_up_out(kind):
    v = db.price(100.0, 100.0, 1e-4, 120.0, 0.75, 0.04, 0.25, 0.01, kind)
    ref = barrier.price(100.0, 100.0, 120.0, 0.75, 0.04, 0.25, 0.01, kind, "up-out")
    assert v == pytest.approx(ref, rel=1e-10)


def test_no_touch_far_barriers_is_discount():
    assert db.no_touch(100.0, 1e-3, 1e6, 1.0, 0.05, 0.2) == pytest.approx(np.exp(-0.05), rel=1e-12)


def test_knock_out_bounds():
    rng = np.random.default_rng(3)
    for _ in range(200):
        S, T = 100.0, rng.uniform(0.05, 2.0)
        L, U = S * rng.uniform(0.5, 0.97), S * rng.uniform(1.03, 1.8)
        K, r, q = S * rng.uniform(0.8, 1.2), rng.uniform(0, 0.08), rng.uniform(0, 0.04)
        sigma = rng.uniform(0.08, 0.6)
        for kind in ("call", "put"):
            dko = db.price(S, K, L, U, T, r, sigma, q, kind)
            down = barrier.price(S, K, L, T, r, sigma, q, kind, "down-out")
            up = barrier.price(S, K, U, T, r, sigma, q, kind, "up-out")
            assert -1e-12 <= dko <= min(down, up) + 1e-10
            assert down + up - dko <= float(bs.price(S, K, T, r, sigma, q, kind)) + 1e-10


def test_knock_in_parity():
    out = db.price(**MW, q=0.02, kind="put")
    inn = db.price(**MW, q=0.02, kind="put", knock="in")
    assert out + inn == pytest.approx(float(bs.price(100, 110, 0.5, 0.05, 0.25, 0.02, "put")))


@pytest.mark.parametrize("case", CASES[:3])
@pytest.mark.parametrize("kind", ["call", "put"])
def test_pde_matches_series(case, kind):
    got = db.pde(**case, kind=kind, nx=800, nt=800).price
    assert got == pytest.approx(db.price(**case, kind=kind), rel=1e-5, abs=1e-6)


def test_pde_converges_at_second_order():
    ref = db.price(**MW)
    err = [abs(db.pde(**MW, nx=n, nt=n).price - ref) for n in (100, 200, 400)]
    assert 3.0 < err[0] / err[1] < 5.5
    assert 3.0 < err[1] / err[2] < 5.5


def test_pde_greeks_match_bumped_series():
    res = db.pde(**MW, nx=800, nt=800)
    h = 0.01
    up, mid, dn = (db.price(**{**MW, "S": 100.0 + d}) for d in (h, 0.0, -h))
    assert res.delta == pytest.approx((up - dn) / (2 * h), abs=1e-4)
    assert res.gamma == pytest.approx((up - 2 * mid + dn) / h**2, abs=1e-4)


def test_pde_no_touch():
    args = dict(S=100.0, L=90.0, U=110.0, T=0.25, r=0.05, sigma=0.2)
    got = db.pde(K=None, **args, nx=800, nt=800).price
    assert got == pytest.approx(db.no_touch(**args), rel=1e-4)


def test_discrete_pde_matches_monte_carlo():
    v = db.pde(**MW, n_mon=12, nt=480).price
    m, se = grid_mc(**MW, q=0.0, n_mon=12, n_paths=400_000, seed=11)
    assert abs(v - m) < 4 * se


def test_discrete_pde_converges_to_continuous():
    cont = db.price(**MW)
    gaps = [db.pde(**MW, n_mon=n, nt=8 * n).price - cont for n in (16, 64, 256)]
    assert gaps[0] > gaps[1] > gaps[2] > 0
    assert gaps[0] / gaps[1] == pytest.approx(2.0, rel=0.15)


def test_bgk_shift_closes_most_of_the_gap():
    disc = db.pde(**MW, n_mon=50, nt=400).price
    shifted = db.price(**{**MW, **dict(zip("LU", db.bgk(80.0, 130.0, 0.25, 0.01), strict=True))})
    assert abs(shifted - disc) < 0.15 * abs(db.price(**MW) - disc)


def test_constant_local_vol_matches_flat():
    flat = db.pde(**MW, nx=200, nt=200)
    lv = db.pde(**{**MW, "sigma": lambda S, t: np.full_like(S, 0.25)}, nx=200, nt=200)
    np.testing.assert_allclose(lv, flat, rtol=1e-13)


@pytest.mark.parametrize("K", [85.0, 100.0, 115.0])
def test_local_vol_pde_reprices_the_surface(K):
    S, T, r, q = 100.0, 0.5, 0.03, 0.01
    sigma = localvol.spot_vol(SURF.w, S, r, q)
    v = db.pde(S, K, 20.0, 500.0, T, r, sigma, q, "put", nx=1200, nt=400).price
    k = np.log(K / S) - (r - q) * T
    iv = np.sqrt(SURF.w(k, T) / T)
    assert v == pytest.approx(float(bs.price(S, K, T, r, iv, q, "put")), rel=1e-3)


def test_rejects_spot_outside_band():
    with pytest.raises(ValueError):
        db.price(100.0, 100.0, 100.0, 120.0, 1.0, 0.0, 0.2)
    with pytest.raises(ValueError):
        db.pde(130.0, 100.0, 80.0, 120.0, 1.0, 0.0, 0.2)


def test_eigen_needs_flat_barriers():
    with pytest.raises(ValueError):
        db.price(**MW, curv=(0.0, 0.1), method="eigen")
