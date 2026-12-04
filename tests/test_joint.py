from dataclasses import replace

import numpy as np
import pytest

from vollab import bergomi2f as bf
from vollab import joint, surface, varswap, vixopt
from vollab import nfactor as nf
from vollab import quintic as qn
from vollab import rbergomi2 as r2
from vollab import vixmodel as vm

CURVE = varswap.ForwardVariance(np.array([0.05, 0.12, 0.3]), np.array([0.003, 0.0072, 0.0162]))
TRUE = qn.Quintic(CURVE, -0.75, 0.08, (0.8, 1.0, 0.1, 0.3))
MC = dict(n_paths=4_000, steps_per_year=500.0, seed=7)
TRUE2 = r2.RoughTwoFactor(CURVE, nu=3.0, eta=1.0, rho=0.2, chi=0.4, H=0.12, rho1=-0.75, rho2=-0.3)
MC2 = dict(n_steps=32, n_paths=4_000, seed=7)


def market(m, T_spx=(0.08,), T_vix=(0.05,)):
    x = np.linspace(0.9, 1.06, 9)
    n, steps, seed = MC.values()
    day = np.datetime64("2027-01-01")
    spx = [
        surface.Smile(day, T, 100.0, 1.0, 100 * x, r.iv, r.iv - 0.005, r.iv + 0.005, x, x)
        for T, r in zip(T_spx, qn.smiles(m, [x] * len(T_spx), T_spx, n, steps, seed), strict=True)
    ]
    vix = []
    for T in T_vix:
        law = vm.quintic(m, T)
        F = 100 * law.future
        K = F * np.linspace(0.85, 2.0, 12)
        iv = law.smile(K / 100, T)
        vix.append(vixopt.Smile(None, T, 0.04, F, K, K < F, iv - 0.05, iv, iv + 0.05))
    return spx, vix


def test_joint_fit_recovers_a_model_on_common_random_numbers():
    spx, vix = market(TRUE)
    start = replace(TRUE, rho=-0.6, H=0.0, alpha=(0.6, 1.0, 0.2, 0.2))
    fit = joint.fit_quintic(spx, vix, CURVE, start, free_curve=False, band=(0.0, 3.0), **MC)
    m = fit.model
    assert fit.cost < 1e-10
    assert m.rho == pytest.approx(TRUE.rho, abs=1e-3)
    assert m.H == pytest.approx(TRUE.H, abs=1e-3)
    assert m.alpha == pytest.approx(TRUE.alpha, abs=2e-3)
    assert fit.factors.size == 0


def test_free_curve_moves_only_the_knots_in_play():
    assert joint.free_knots(CURVE, 0.04) == 1
    assert joint.free_knots(CURVE, 0.05 + 1e-9) == 2
    assert joint.free_knots(CURVE, 5.0) == 3


def test_vix_fit_reports_points():
    _, (vix,) = market(TRUE)
    f = joint.vix_fit(TRUE, vix)
    assert f.future == pytest.approx(vix.F, rel=1e-12)
    assert f.iv == pytest.approx(vix.mid, rel=1e-10)
    assert joint.rmse(f.iv, vix.mid) < 1e-8


def test_joint_fit_recovers_the_curve():
    true = replace(TRUE, xi=CURVE.scaled([1.15, 0.9]))
    spx, vix = market(true, (0.04, 0.1), (0.02, 0.06))
    fit = joint.fit_quintic(spx, vix, CURVE, TRUE, band=(0.0, 3.0), **MC)
    assert fit.cost < 1e-10
    assert fit.factors[:2] == pytest.approx([1.15, 0.9], rel=1e-3)
    assert fit.model.H == pytest.approx(true.H, abs=1e-3)


def test_eps_only_matters_through_the_decay():
    a = TRUE
    eps = 1 / 30
    b = replace(a, eps=eps, H=0.5 - a.decay * eps)
    s = eps ** (b.H - 0.5) / a.eps ** (a.H - 0.5)
    a0, a1, a3, a5 = a.alpha
    b = replace(b, alpha=(a0, a1 / s, a3 / s**3, a5 / s**5))
    assert vm.quintic(b, 0.05).vix == pytest.approx(vm.quintic(a, 0.05).vix, rel=1e-12)
    (pa,), (pb,) = (qn.terminals(m, [0.08], 2_000, seed=3) for m in (a, b))
    assert pb.qv == pytest.approx(pa.qv, rel=1e-10)


def market2(m, T_spx=(0.04, 0.1), T_vix=(0.03,)):
    x = np.linspace(0.9, 1.06, 9)
    day = np.datetime64("2027-01-01")
    spx = []
    for i, T in enumerate(T_spx):
        iv = r2.smooth_iv(m, x, T, MC2["n_steps"], MC2["n_paths"], seed=MC2["seed"] + i)
        spx.append(surface.Smile(day, T, 100.0, 1.0, 100 * x, iv, iv - 0.005, iv + 0.005, x, x))
    vix = []
    for T in T_vix:
        law = vm.rough_two_factor(m, T, seed=MC2["seed"])
        F = 100 * law.future
        K = F * np.linspace(0.85, 2.0, 12)
        iv = law.smile(K / 100, T)
        vix.append(vixopt.Smile(None, T, 0.04, F, K, K < F, iv - 0.05, iv, iv + 0.05))
    return spx, vix


def test_rough2_fit_recovers_the_vix_side_on_common_random_numbers():
    spx, vix = market2(TRUE2)
    p = joint.rough2_params(TRUE2) | dict(nu=2.0, eta=1.6, chi=0.6, rho1=-0.5)
    start = joint.rough2_model(p, CURVE)
    fixed = ("H", "rho", "b")
    fit = joint.fit_rough2(spx, vix, CURVE, start, fixed, False, band=(0.0, 3.0), **MC2)
    m = fit.model
    assert fit.cost < 1e-10
    for name in ("nu", "eta", "chi", "rho1"):
        assert getattr(m, name) == pytest.approx(getattr(TRUE2, name), abs=2e-3)
    assert joint.rough2_params(m)["b"] == pytest.approx(p["b"], rel=1e-12)


def test_rough2_nests_rough_bergomi():
    one = replace(TRUE2, eta=TRUE2.nu, rho=1.0, chi=1.0, rho2=0.0)
    spx, vix = market2(one)
    start = replace(one, nu=2.0, H=0.2, rho1=-0.5)
    fixed = ("eta", "rho", "chi", "b")
    fit = joint.fit_rough2(spx, vix, CURVE, start, fixed, False, band=(0.0, 3.0), **MC2)
    assert fit.cost < 1e-10
    assert (fit.model.nu, fit.model.H, fit.model.rho1) == pytest.approx(
        (one.nu, one.H, one.rho1), abs=2e-3
    )
    assert (fit.model.chi, fit.model.rho2) == (1.0, 0.0)


def test_rough2_params_round_trip():
    p = joint.rough2_params(TRUE2)
    assert joint.rough2_model(p, CURVE) == TRUE2


def test_rough2_rejects_unknown_names():
    spx, vix = market2(TRUE2)
    with pytest.raises(ValueError, match="unknown"):
        joint.fit_rough2(spx, vix, CURVE, TRUE2, fixed=("kappa",))


def test_rough2_pathwise_fit_recovers_everything_with_a_split_h():
    true = replace(TRUE2, H2=0.3)
    spx, vix = market2(true)
    p = joint.rough2_params(true) | dict(
        H=0.2, H2=0.2, nu=2.0, eta=1.6, rho=0.0, chi=0.6, rho1=-0.5, b=-0.1
    )
    start = joint.rough2_model(p, CURVE)
    fit = joint.fit_rough2(spx, vix, CURVE, start, (), True, band=(0.0, 3.0), **MC2)
    assert fit.cost < 1e-16
    for name in ("H", "H2", "nu", "eta", "rho", "chi", "rho1", "rho2"):
        assert getattr(fit.model, name) == pytest.approx(getattr(true, name), abs=1e-6)
    assert fit.factors == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("tied", [True, False])
def test_rough2_chain_matches_differences(tied):
    m = TRUE2 if tied else replace(TRUE2, H2=0.3)
    p = joint.rough2_params(m, rho3_min=0.2)
    free = [n for n in joint.ROUGH2 if not (tied and n == "H2")]
    C = joint.rough2_chain(p, free, 0.2)

    def raw(q):
        mm = joint.rough2_model(q, CURVE, 0.2)
        return np.array([getattr(mm, n) if n != "H2" else mm.h2 for n in r2.PARAMS])

    h = 1e-7
    for j, n in enumerate(free):
        fd = (raw(p | {n: p[n] + h}) - raw(p | {n: p[n] - h})) / (2 * h)
        assert C[:, j] == pytest.approx(fd, abs=1e-7)


def test_rough2_fit_keeps_the_spot_floor():
    m = replace(TRUE2, rho1=-0.9, rho2=-0.43)
    spx, vix = market2(m)
    fit = joint.fit_rough2(
        spx,
        vix,
        CURVE,
        m,
        ("H", "nu", "eta", "rho", "chi"),
        False,
        band=(0.0, 3.0),
        rho3_min=0.5,
        **MC2,
    )
    assert fit.model.spot_corr <= np.sqrt(0.75) + 1e-12
    assert fit.model.spot_corr == pytest.approx(np.sqrt(0.75), abs=1e-3)


def test_rough2_params_round_trip_under_a_floor():
    m = replace(TRUE2, H2=0.3)
    back = joint.rough2_model(joint.rough2_params(m, 0.3), CURVE, 0.3)
    names = ("H", "H2", "nu", "eta", "rho", "chi", "rho1", "rho2")
    assert [getattr(back, n) for n in names] == pytest.approx([getattr(m, n) for n in names])


def test_rough2_rejects_unknown_jacobians():
    spx, vix = market2(TRUE2)
    with pytest.raises(ValueError, match="jac"):
        joint.fit_rough2(spx, vix, CURVE, TRUE2, jac="adjoint")


MARKOV = bf.TwoFactorBergomi(
    CURVE, omega=3.0, theta=0.3, k1=8.0, k2=0.5, rho12=0.2, rho1=-0.8, rho2=-0.4
)


def markov_market(m):
    mod = nf if isinstance(m, nf.Model) else bf
    x = np.linspace(0.9, 1.06, 9)
    day = np.datetime64("2027-01-01")
    spx = []
    for i, T in enumerate((0.04, 0.08)):
        iv = mod.smooth_iv(m, x, T, MC2["n_steps"], MC2["n_paths"], seed=MC2["seed"] + i)
        spx.append(surface.Smile(day, T, 100.0, 1.0, 100 * x, iv, iv - 0.005, iv + 0.005, x, x))
    vix = []
    for T in (0.05, 0.1):
        law = mod.vix_law(m, T)
        F = 100 * law.future
        K = F * np.linspace(0.85, 2.0, 12)
        iv = law.smile(K / 100, T)
        vix.append(vixopt.Smile(None, T, 0.04, F, K, K < F, iv - 0.05, iv, iv + 0.05))
    return spx, vix


def test_markov_params_round_trip():
    for floor in (0.0, 0.1):
        m = joint.markov_model(joint.markov_params(MARKOV, floor), CURVE, floor)
        assert m.rho2 == pytest.approx(MARKOV.rho2, abs=1e-14)
        assert m.k1 == MARKOV.k1


def test_markov_fit_recovers_a_model_on_common_random_numbers():
    spx, vix = markov_market(MARKOV)
    start = replace(MARKOV, omega=2.0, theta=0.5, rho12=0.0, rho1=-0.6, rho2=-0.6)
    fit = joint.fit_markov(
        spx, vix, CURVE, start, ("k1", "k2"), free_curve=False, band=(0.0, 3.0), **MC2
    )
    m = fit.model
    assert fit.cost < 1e-10
    assert m.omega == pytest.approx(MARKOV.omega, abs=1e-3)
    assert m.theta == pytest.approx(MARKOV.theta, abs=1e-3)
    assert m.rho12 == pytest.approx(MARKOV.rho12, abs=5e-3)
    assert m.rho1 == pytest.approx(MARKOV.rho1, abs=1e-3)
    assert m.rho2 == pytest.approx(MARKOV.rho2, abs=5e-3)


def test_markov_fit_rejects_unknown_names():
    with pytest.raises(ValueError, match="unknown"):
        joint.fit_markov([], [], CURVE, MARKOV, ("H",))


def test_markov_pathwise_and_difference_fits_agree():
    spx, vix = markov_market(MARKOV)
    start = replace(MARKOV, omega=2.5, k1=6.0, rho1=-0.7)
    kw = dict(fixed=("theta", "k2", "rho12"), free_curve=False, band=(0.0, 3.0), **MC2)
    a = joint.fit_markov(spx, vix, CURVE, start, **kw).model
    b = joint.fit_markov(spx, vix, CURVE, start, jac="fd", **kw).model
    for n in ("omega", "k1", "rho1", "rho2"):
        assert getattr(a, n) == pytest.approx(getattr(b, n), rel=1e-4)
        assert getattr(a, n) == pytest.approx(getattr(MARKOV, n), rel=1e-3)


MIXED = bf.MixedBergomi(
    CURVE,
    omega=5.0,
    omega2=1.2,
    gamma=0.6,
    theta=0.3,
    k1=8.0,
    k2=0.5,
    rho12=0.2,
    rho1=-0.8,
    rho2=-0.4,
)


def test_mixed_params_round_trip():
    m = joint.markov_model(joint.markov_params(MIXED, 0.1), CURVE, 0.1)
    assert isinstance(m, bf.MixedBergomi)
    assert (m.omega2, m.gamma) == (MIXED.omega2, MIXED.gamma)
    assert m.rho2 == pytest.approx(MIXED.rho2, abs=1e-14)


def test_mixed_fit_recovers_the_mixture():
    spx, vix = markov_market(MIXED)
    start = replace(MIXED, omega=3.0, omega2=2.0, gamma=0.4, rho1=-0.7)
    kw = dict(fixed=("theta", "k1", "k2", "rho12"), free_curve=False, band=(0.0, 3.0), **MC2)
    fit = joint.fit_markov(spx, vix, CURVE, start, **kw)
    assert fit.cost < 1e-10
    for n in ("omega", "omega2", "gamma", "rho1", "rho2"):
        assert getattr(fit.model, n) == pytest.approx(getattr(MIXED, n), abs=1e-3)


OU = bf.OUMixture(CURVE, nu=4.0, eta=1.5, rho=0.3, chi=0.5, k1=8.0, k2=0.5, rho1=-0.8, rho2=0.2)


def test_ou_params_round_trip():
    m = joint.markov_model(joint.markov_params(OU, 0.1), CURVE, 0.1)
    assert isinstance(m, bf.OUMixture)
    assert m.rho2 == pytest.approx(OU.rho2, abs=1e-14)
    assert (m.nu, m.eta, m.rho, m.chi) == (OU.nu, OU.eta, OU.rho, OU.chi)


def test_ou_fit_recovers_the_mixture():
    spx, vix = markov_market(OU)
    start = replace(OU, nu=3.5, eta=1.8, rho=0.2, chi=0.45, rho1=-0.75, rho2=0.1)
    kw = dict(fixed=("k1", "k2"), free_curve=False, band=(0.0, 3.0), **MC2)
    fit = joint.fit_markov(spx, vix, CURVE, start, **kw)
    assert fit.cost < 1e-10
    for n in ("nu", "eta", "rho", "chi", "rho1", "rho2"):
        assert getattr(fit.model, n) == pytest.approx(getattr(OU, n), abs=1e-3)


FAST = nf.FastMixture(
    CURVE, nu=4.0, eta=1.5, rho=0.3, chi=0.5, nu0=5.0, k0=40.0, k1=8.0, k2=0.5,
    rho0=-0.6, rho1=-0.5, rho2=0.2,
)  # fmt: skip


def test_fast_params_round_trip():
    for floor in (0.0, 0.1):
        m = joint.fast_model(joint.fast_params(FAST, floor), CURVE, (40.0, 8.0, 0.5), floor)
        assert (m.rho0, m.rho1, m.rho2) == pytest.approx((FAST.rho0, FAST.rho1, FAST.rho2))


def test_fast_spot_chain_matches_differences():
    x, h = np.array([-0.6, 0.4, -0.3]), 1e-7
    J = joint._spot(*x, 0.1)[2]
    for j in range(3):
        e = h * np.eye(3)[j]
        up, dn = joint._spot(*(x + e), 0.1), joint._spot(*(x - e), 0.1)
        diff = (np.r_[x[0] + h * (j == 0), up[:2]] - np.r_[x[0] - h * (j == 0), dn[:2]]) / (2 * h)
        assert J[:, j] == pytest.approx(diff, abs=1e-8)


def test_fast_fit_rejects_unknown_names():
    spx, vix = markov_market(FAST)
    with pytest.raises(ValueError, match="unknown"):
        joint.fit_fast(spx, vix, CURVE, FAST, ("k0",))


def test_fast_fit_recovers_the_model():
    spx, vix = markov_market(FAST)
    start = replace(FAST, nu=3.5, eta=1.8, nu0=4.0, rho0=-0.5, rho1=-0.4, rho2=0.1)
    kw = dict(fixed=("rho", "chi"), free_curve=False, band=(0.0, 3.0), **MC2)
    fit = joint.fit_fast(spx, vix, CURVE, start, **kw)
    assert fit.cost < 1e-10
    for n in ("nu", "eta", "nu0", "rho0", "rho1", "rho2"):
        assert getattr(fit.model, n) == pytest.approx(getattr(FAST, n), abs=1e-3)


def test_fast_fit_moves_the_curve():
    spx, vix = markov_market(FAST)
    bent = CURVE.scaled([1.1, 0.95])
    fixed = ("nu", "eta", "rho", "chi", "nu0", "rho0", "c1", "c2")
    fit = joint.fit_fast(spx, vix, bent, FAST, fixed, band=(0.0, 3.0), **MC2)
    assert fit.cost < 1e-10
    assert fit.model.xi(np.array([0.02, 0.1])) == pytest.approx(CURVE(np.array([0.02, 0.1])))
