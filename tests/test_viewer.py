import numpy as np
import synthetic

from vollab import essvi, slices, ssvi, viewer

SURF = ssvi.SSVI(
    np.array([0.1, 0.25, 0.5, 1.0]), np.array([0.004, 0.009, 0.017, 0.033]), -0.6, 1.2, 0.4
)
SS = slices.SliceSurface(SURF.T, tuple(SURF.slice(t) for t in SURF.T))
EXT = essvi.from_ssvi(SURF)
SMILES = synthetic.smiles(lambda k, t: SURF.w(k, t), SURF.T)
K = np.linspace(-0.3, 0.15, 10)
T = np.linspace(0.1, 1.0, 7)


def test_grid_is_the_slice_surface():
    g = viewer.grid(SS, K, T)
    iv = np.array(g["iv"])
    assert iv.shape == (len(T), len(K))
    np.testing.assert_allclose(iv[2], np.sqrt(SS.w(K, T[2]) / T[2]), atol=1e-5)
    np.testing.assert_allclose(np.array(g["lv"])[-1], np.sqrt(SS.local_variance(K, 1.0)), atol=1e-5)


def test_grid_is_masked_outside_the_quotes():
    g = viewer.grid(SS, K, T, SMILES)
    iv = np.array(g["iv"], dtype=float)
    lo, hi = viewer.quoted_range(SMILES, T)
    inside = (K >= lo[:, None]) & (K <= hi[:, None])
    assert np.isnan(iv[~inside]).all() and np.isfinite(iv[inside]).all()
    assert 0 < (~inside).sum() < inside.sum()


def test_quotes_carry_the_fit_inside_the_spread():
    q = viewer.quotes(SMILES, SS)
    assert [x["T"] for x in q] == list(SURF.T)
    for x in q:
        mid, fit = np.array(x["mid"]), np.array(x["fit"])
        assert len(mid) == len(fit) > 5
        np.testing.assert_allclose(fit, mid, atol=1e-5)
        assert np.all(np.array(x["bid"]) < mid)


def test_non_finite_values_become_null():
    assert viewer._clean([0.123456789, np.nan, np.inf]) == [0.12346, None, None]


def test_essvi_layer_matches_its_surface():
    g = viewer.grid(SS, K, T, SMILES, EXT)
    iv, ev = np.array(g["iv"], dtype=float), np.array(g["essvi"], dtype=float)
    np.testing.assert_array_equal(np.isnan(iv), np.isnan(ev))
    ok = np.isfinite(ev[1])
    assert ok.sum() > 5
    want = np.sqrt(SURF.w(K, T[1]) / T[1])
    np.testing.assert_allclose(ev[1][ok], want[ok], atol=1e-5)
    assert "essvi" not in viewer.grid(SS, K, T)
    for x in viewer.quotes(SMILES, SS, EXT):
        np.testing.assert_allclose(x["essvi"], x["mid"], atol=1e-5)


def test_page_round_trips_its_snapshots():
    snaps = [
        viewer.snapshot("2026-11-16", "first", SS, K, T, SMILES),
        viewer.snapshot("2026-11-17", "second", SS, K, T, SMILES, EXT),
    ]
    snaps[0]["grid"]["iv"][0][0] = None
    html = viewer.page("SPY surface", "test", snaps)
    assert html.startswith("<!doctype html>")
    assert viewer.PLOTLY in html and "<title>SPY surface</title>" in html
    back = viewer.read_data(html)
    assert back == {"snapshots": snaps}
    assert back["snapshots"][0]["grid"]["iv"][0][0] is None
    assert [x["label"] for x in back["snapshots"]] == ["2026-11-16", "2026-11-17"]
