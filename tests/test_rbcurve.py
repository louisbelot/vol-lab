import numpy as np
import pytest
from backends import needs_core

from vollab import rbcurve as rc
from vollab import rbergomi as rb
from vollab import surface
from vollab import vixmodel as vm

SHARED = np.array([0.1, 1.5, -0.7])
CURVES = [
    (np.array([0.05, 0.15, 0.4]), np.array([0.03, 0.045, 0.05])),
    (np.array([0.04, 0.12, 0.3]), np.array([0.05, 0.04, 0.042])),
]


def smiles_for(T, x, n_paths=20_000, n_steps=32, backend="cpp", seed=0, knots=None):
    data = [(np.exp(np.linspace(-2.0, 1.5, 9) * 0.2 * np.sqrt(t)), t) for t in T]
    zero = [(K, t, np.zeros(9), np.ones(9)) for K, t in data]
    knots = T if knots is None else knots
    iv, _ = rb.curve_residuals(zero, knots, x, n_steps, n_paths, seed=seed, backend=backend)
    return [
        surface.Smile(
            np.datetime64("2027-01-01"), t, 100.0, 1.0, 100 * K, v, v - 0.005, v + 0.005, K, K
        )
        for (K, t), v in zip(data, iv.reshape(len(T), 9), strict=True)
    ]


def futures_for(knots, xi, T):
    m = rb.RoughBergomi(rb.stepped(knots, xi), eta=SHARED[1], H=SHARED[0], rho=SHARED[2])
    return tuple((t, vm.rough_future(m, t, seed=i).price) for i, t in enumerate(T))


def test_smoothness_rows_and_jacobian():
    xi = np.array([0.04, 0.09, 0.0625])
    r, J = rc.smoothness(xi, 2.0)
    np.testing.assert_allclose(r, [0.2, -0.1])
    h = 1e-7
    fd = np.column_stack(
        [
            (rc.smoothness(xi + e, 2.0)[0] - rc.smoothness(xi - e, 2.0)[0]) / (2 * h)
            for e in h * np.eye(3)
        ]
    )
    np.testing.assert_allclose(J, fd, rtol=1e-6)


def test_custom_knots_start_from_the_atm_bootstrap():
    flat = [
        surface.Smile(np.datetime64("2027-01-01"), T, 1.0, 1.0, K, iv, iv - 0.01, iv + 0.01, K, K)
        for T, v in ((0.1, 0.2), (0.3, 0.3))
        for K, iv in [(np.array([0.9, 1.0, 1.1]), np.full(3, v))]
    ]
    p = rc.problem(rc.Session(flat, knots=[0.05, 0.1, 0.2, 0.3, 0.5]))
    np.testing.assert_allclose(p.xi0, [0.04, 0.04, 0.115, 0.115, 0.115])


@needs_core
def test_one_session_without_extras_is_the_curve_fit():
    T, xi = CURVES[0]
    smiles = smiles_for(T, np.r_[SHARED, xi])
    ref = rb.calibrate_curve(smiles, n_steps=32, n_paths=20_000)
    fit = rc.calibrate([rc.Session(smiles)], n_steps=32, n_paths=20_000)
    assert (fit.H, fit.eta, fit.rho) == pytest.approx(
        (ref.model.H, ref.model.eta, ref.model.rho), abs=1e-12
    )
    np.testing.assert_allclose(fit.curves[0].xi, ref.model.xi.xi, rtol=1e-10)
    np.testing.assert_allclose(fit.rmse[0], ref.rmse, rtol=1e-8)


@needs_core
def test_joint_jacobian_matches_common_random_number_differences():
    problems = []
    for i, (T, xi) in enumerate(CURVES):
        s = rc.Session(
            smiles_for(T, np.r_[SHARED, xi], seed=7 * i), futures_for(T, xi + 0.002, [0.02, 0.1])
        )
        problems.append(rc.problem(s))
    x = np.r_[SHARED, CURVES[0][1], CURVES[1][1]]
    kw = dict(n_steps=32, n_paths=20_000, smooth=0.5, weight=2.0)
    r, J = rc.residuals(problems, x, jacobian=True, **kw)
    rows = [sum(len(d[0]) for d in p.data) + 2 + 2 for p in problems]
    assert J.shape == (sum(rows), 9) and len(r) == sum(rows)
    h = 1e-6
    for i, e in enumerate(h * np.eye(len(x))):
        fd = (rc.residuals(problems, x + e, **kw)[0] - rc.residuals(problems, x - e, **kw)[0]) / (
            2 * h
        )
        np.testing.assert_allclose(J[:, i], fd, atol=1e-5 * np.abs(fd).max())
    assert not J[: rows[0], 6:].any() and not J[rows[0] :, 3:6].any()


@needs_core
def test_shared_parameters_and_both_curves_are_recovered():
    sessions = [
        rc.Session(
            smiles_for(T, np.r_[SHARED, xi], seed=1000 * i), futures_for(T, xi, [0.03, 0.12])
        )
        for i, (T, xi) in enumerate(CURVES)
    ]
    fit = rc.calibrate(sessions, n_steps=32, n_paths=20_000)
    assert (fit.H, fit.eta, fit.rho) == pytest.approx(SHARED, abs=1e-4)
    for c, (_, xi) in zip(fit.curves, CURVES, strict=True):
        np.testing.assert_allclose(c.xi, xi, rtol=1e-4)
    assert max(e.max() for e in fit.rmse) < 1e-3
    assert max(np.abs(e).max() for e in fit.futures_err) < 1e-3


def test_futures_identify_a_knot_the_smiles_never_see():
    knots, xi = np.array([0.05, 0.15, 0.3]), np.array([0.03, 0.045, 0.07])
    smiles = smiles_for(
        knots[:2], np.r_[SHARED, xi], n_paths=4_000, n_steps=16, backend="numpy", knots=knots
    )
    futures = futures_for(knots, xi, [0.12, 0.16, 0.2])
    kw = dict(n_steps=16, n_paths=4_000, jac="fd", backend="numpy")
    blind = rc.calibrate([rc.Session(smiles, knots=knots)], **kw)
    seen = rc.calibrate([rc.Session(smiles, futures, knots)], **kw)
    assert blind.curves[0].xi[2] == pytest.approx(
        rc.problem(rc.Session(smiles, knots=knots)).xi0[2]
    )
    assert seen.curves[0].xi[2] == pytest.approx(0.07, rel=2e-3)
    assert np.abs(seen.futures_err[0]).max() < 0.02


def test_smoothness_flattens_the_curve():
    T, xi = CURVES[1]
    smiles = smiles_for(T, np.r_[SHARED, xi], n_paths=4_000, n_steps=16, backend="numpy")
    kw = dict(n_steps=16, n_paths=4_000, jac="fd", backend="numpy")
    loose = rc.calibrate([rc.Session(smiles)], **kw)
    stiff = rc.calibrate([rc.Session(smiles)], smooth=100.0, **kw)
    assert np.ptp(np.sqrt(stiff.curves[0].xi)) < 0.1 * np.ptp(np.sqrt(loose.curves[0].xi))
    assert stiff.rmse[0].mean() > loose.rmse[0].mean()


def test_calibrate_rejects_bad_options():
    with pytest.raises(ValueError, match="jac"):
        rc.calibrate([], jac="bfgs")
    with pytest.raises(ValueError, match="core"):
        rc.calibrate([], backend="numpy")
    with pytest.raises(ValueError, match="weight"):
        rc.calibrate([], weight=0.0)
