import numpy as np
import pytest
import synthetic
from scipy.special import ndtr

from vollab import bs, localvol, slices, ssvi, svi
from vollab import double_barrier as db

SURF = ssvi.SSVI(
    np.array([0.1, 0.25, 0.5, 1.0]), np.array([0.004, 0.009, 0.017, 0.033]), -0.6, 1.2, 0.4
)
SS = slices.SliceSurface(SURF.T, tuple(SURF.slice(t) for t in SURF.T))
K = np.linspace(-0.4, 0.25, 9)


def test_otm_black_matches_textbook_and_survives_the_far_wing():
    k = np.array([-2.0, -0.3, 0.0, 0.2, 1.5])
    w = np.array([0.01, 0.04, 0.09, 0.02, 0.05])
    d1 = -k / np.sqrt(w) + 0.5 * np.sqrt(w)
    textbook = ndtr(d1) - np.exp(k) * ndtr(d1 - np.sqrt(w))
    np.testing.assert_allclose(slices.black(k, w), textbook, atol=1e-15)
    far = slices.otm(np.array([3.0, -3.0]), np.array([0.01, 0.01]))
    np.testing.assert_allclose(far[0], bs.black_otm(0.0, 3.0, 0.01), rtol=1e-12)
    assert 0.0 < far[1] < 1e-150


def test_slices_are_reproduced_at_their_expiries():
    for T, p in zip(SS.T, SS.slices, strict=True):
        np.testing.assert_allclose(SS.w(K, T), p.w(K), atol=1e-13)


def test_before_the_first_slice_the_smile_scales():
    np.testing.assert_allclose(SS.w(K, 0.04), SS.slices[0].w(K) * 0.4, rtol=1e-9)


def test_interpolation_stays_between_neighbours():
    w = SS.w(K, 0.35)
    assert np.all(w > SS.slices[1].w(K)) and np.all(w < SS.slices[2].w(K))


@pytest.mark.parametrize("T", [0.05, 0.17, 0.3, 0.7, 1.3])
def test_analytic_local_variance_matches_dupire_by_differences(T):
    k = np.linspace(-0.25, 0.15, 7)
    np.testing.assert_allclose(
        SS.local_variance(k, T), localvol.price_local_variance(SS.call, k, T, dk=5e-4), rtol=5e-4
    )


def test_flat_term_structure_gives_its_forward_vols():
    flat = slices.SliceSurface(
        np.array([0.25, 1.0]),
        (
            svi.SVI(0.04 * 0.25, 0.0, 0.0, 0.0, 0.1),
            svi.SVI(0.04 * 0.25 + 0.0625 * 0.75, 0, 0, 0, 0.1),
        ),
    )
    k = np.linspace(-1.0, 1.0, 5)
    np.testing.assert_allclose(flat.local_variance(k, 0.1), 0.04, rtol=1e-12)
    np.testing.assert_allclose(flat.local_variance(k, 1.5), 0.056875, rtol=1e-12)


@pytest.mark.parametrize("T", [0.3, 0.75, 1.0])
@pytest.mark.parametrize("strike", [80.0, 100.0, 120.0])
def test_local_vol_pde_reprices_the_interpolated_surface(T, strike):
    S, r, q = 100.0, 0.03, 0.01
    v = db.pde(S, strike, 5.0, 2000.0, T, r, SS.spot_vol(S, r, q), q, "put", nx=2000, nt=400)
    k = np.log(strike / S) - (r - q) * T
    iv = np.sqrt(SS.w(k, T) / T)
    assert v.price == pytest.approx(float(bs.price(S, strike, T, r, iv, q, "put")), rel=1e-3)


def test_fit_orders_the_slices():
    short = svi.SVI(0.002, 0.04, -0.7, 0.02, 0.08)
    long = svi.SVI(0.02, 0.035, -0.6, 0.0, 0.1)
    grid = np.linspace(-3.0, 3.0, 601)
    smiles = [
        synthetic.quoted(short, 0.05, np.linspace(-0.1, 0.1, 15)),
        synthetic.quoted(long, 0.15, np.linspace(-0.6, 0.3, 40)),
    ]
    free = [svi.fit_smile(s, no_butterfly=True) for s in smiles]
    fit = slices.fit(smiles)
    assert slices.calendar_gap(free, grid) < 0
    assert slices.calendar_gap(list(fit.slices), grid) > -1e-7
    np.testing.assert_allclose(fit.T, [0.05, 0.15])


def test_local_variance_is_finite_where_the_density_underflows():
    T = np.array([7.0, 11.0]) / 365
    steep = slices.SliceSurface(
        T,
        (
            svi.SVI(1e-12, 0.0168, -1.0, -0.04, 0.059),
            svi.SVI(1e-12, 0.0167, -1.0, -0.023, 0.061),
        ),
    )
    k = np.linspace(0.2, 0.6, 41)
    lv = steep.local_variance(k, 9.0 / 365)
    assert np.isfinite(lv).all() and (lv >= 0.0).all()
