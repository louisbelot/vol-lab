from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.optimize import least_squares

from vollab import bergomi2f as bf
from vollab import nfactor as nf
from vollab import quintic as qn
from vollab import rbergomi2 as r2
from vollab import vixmodel as vm
from vollab.core import Backend
from vollab.rbergomi import Jacobian, quotes
from vollab.surface import Smile
from vollab.varswap import ForwardVariance
from vollab.vixopt import Smile as VixSmile

LO = [-0.999, -1.5, 1e-3, 0.0, 0.0]
HI = [0.0, 0.45, 5.0, 5.0, 5.0]
CURVE = 1.0
ROUGH2 = ("H", "H2", "nu", "eta", "rho", "chi", "rho1", "b")
LO2 = dict(H=0.01, H2=0.01, nu=0.05, eta=0.05, rho=-0.999, chi=0.0, rho1=-0.999, b=-0.999)
HI2 = dict(H=0.49, H2=0.49, nu=10.0, eta=10.0, rho=0.999, chi=1.0, rho1=0.999, b=0.999)
MARKOV = ("omega", "theta", "k1", "k2", "rho12", "rho1", "b")
MIXED = (*MARKOV, "omega2", "gamma")
OU = ("nu", "eta", "rho", "chi", "k1", "k2", "rho1", "b")
LO_M = dict(omega=0.05, theta=0.0, k1=1.0, k2=0.01, rho12=-0.999, rho1=-0.999, b=-1.0)
HI_M = dict(omega=10.0, theta=1.0, k1=100.0, k2=0.99, rho12=0.999, rho1=0.999, b=1.0)
LO_M |= dict(omega2=0.0, gamma=0.0, nu=0.05, eta=0.05, rho=-0.999, chi=0.0)
HI_M |= dict(omega2=10.0, gamma=1.0, nu=10.0, eta=10.0, rho=0.999, chi=1.0)
FAST = ("nu", "eta", "rho", "chi", "nu0", "rho0", "c1", "c2")
LO_F = dict(nu=0.05, eta=0.05, rho=-0.999, chi=0.0, nu0=0.0, rho0=-0.999, c1=-0.999, c2=-1.0)
HI_F = dict(nu=10.0, eta=10.0, rho=0.999, chi=1.0, nu0=20.0, rho0=0.999, c1=0.999, c2=1.0)


class Rough2Fit(NamedTuple):
    model: r2.RoughTwoFactor
    factors: np.ndarray
    cost: float
    evals: int


class MarkovFit(NamedTuple):
    model: bf.Model
    factors: np.ndarray
    cost: float
    evals: int


class VixFit(NamedTuple):
    T: float
    future: float
    K: np.ndarray
    iv: np.ndarray


class JointFit(NamedTuple):
    model: qn.Quintic
    factors: np.ndarray
    cost: float
    evals: int


def vix_band(s: VixSmile, band: tuple[float, float]) -> np.ndarray:
    x = s.K / s.F
    return (x >= band[0]) & (x <= band[1])


def vix_fit(m, s: VixSmile, band: tuple[float, float] = (0.0, np.inf), **kw) -> VixFit:
    ok = vix_band(s, band)
    if isinstance(m, nf.Model):
        law = nf.vix_law(m, s.T, **kw)
    else:
        law = bf.vix_law(m, s.T, **kw) if isinstance(m, bf.Model) else vm.law(m, s.T, **kw)
    K = s.K[ok]
    return VixFit(s.T, 100.0 * law.future, K, law.smile(K / 100.0, s.T))


def rmse(model: np.ndarray, mid: np.ndarray) -> float:
    return float(100.0 * np.sqrt(np.nanmean((model - mid) ** 2)))


def free_knots(xi: ForwardVariance, horizon: float) -> int:
    return min(int(np.searchsorted(xi.T, horizon)) + 1, len(xi.T))


def vix_quotes(
    vix: list[VixSmile], band: tuple[float, float]
) -> list[tuple[VixSmile, np.ndarray, np.ndarray]]:
    out = []
    for s in vix:
        ok = vix_band(s, band)
        wt = 1.0 / (s.ask[ok] - s.bid[ok])
        out.append((s, ok, np.sqrt(wt / wt.sum())))
    return out


def vix_residuals(
    law: vm.Law, q: tuple[VixSmile, np.ndarray, np.ndarray], future_weight: float
) -> np.ndarray:
    s, ok, sc = q
    iv = np.nan_to_num(law.smile(s.K[ok] / 100.0, s.T))
    return np.r_[sc * (iv - s.mid[ok]), future_weight * (100.0 * law.future / s.F - 1.0)]


def fit_quintic(
    spx: list[Smile],
    vix: list[VixSmile],
    xi: ForwardVariance,
    start: qn.Quintic,
    free_curve: bool = True,
    delta: tuple[float, float] = (0.05, 0.95),
    band: tuple[float, float] = (0.8, 2.5),
    future_weight: float = 1.0,
    n_paths: int = 20_000,
    steps_per_year: float = 1500.0,
    seed: int = 0,
    backend: Backend = "numpy",
) -> JointFit:
    data = sorted(quotes(spx, delta), key=lambda d: d[1])
    T = [d[1] for d in data]
    picked = vix_quotes(vix, band)
    n_free = free_knots(xi, max(s.T for s in vix) + vm.WINDOW) if free_curve else 0

    def model(x):
        rho, H, a0, a3, a5 = (float(v) for v in x[:5])
        return qn.Quintic(xi.scaled(np.exp(x[5:])), rho, H, (a0, 1.0, a3, a5), start.eps)

    def residuals(x):
        m = model(x)
        K = [d[0] for d in data]
        sim = qn.smiles(m, K, T, n_paths, steps_per_year, seed, backend=backend)
        out = [sc * (np.nan_to_num(r.iv) - iv) for r, (_, _, iv, sc) in zip(sim, data, strict=True)]
        out += [vix_residuals(vm.quintic(m, q[0].T), q, future_weight) for q in picked]
        return np.concatenate(out)

    a0, a1, a3, a5 = start.alpha
    lo, hi = np.r_[LO, [-CURVE] * n_free], np.r_[HI, [CURVE] * n_free]
    x0 = np.clip(np.r_[start.rho, start.H, a0 / a1, a3 / a1, a5 / a1, np.zeros(n_free)], lo, hi)
    res = least_squares(residuals, x0, bounds=(lo, hi), x_scale="jac", diff_step=1e-4)
    return JointFit(model(res.x), np.exp(res.x[5:]), float(res.cost), int(res.nfev))


def rough2_params(m: r2.RoughTwoFactor, rho3_min: float = 0.0) -> dict[str, float | None]:
    room = np.sqrt(max(1.0 - rho3_min**2 - m.rho1**2, 0.0))
    b = float(np.clip(m.rho2 / room, -1.0, 1.0)) if room > 0.0 else 0.0
    return dict(H=m.H, H2=m.H2, nu=m.nu, eta=m.eta, rho=m.rho, chi=m.chi, rho1=m.rho1, b=b)


def rough2_model(
    p: dict[str, float | None], xi: ForwardVariance, rho3_min: float = 0.0
) -> r2.RoughTwoFactor:
    rho2 = p["b"] * np.sqrt(max(1.0 - rho3_min**2 - p["rho1"] ** 2, 0.0))
    names = ("nu", "eta", "rho", "chi", "H", "rho1")
    return r2.RoughTwoFactor(
        xi, **{n: float(p[n]) for n in names}, rho2=float(rho2), H2=p.get("H2")
    )


def rough2_chain(p: dict[str, float | None], free: list[str], rho3_min: float) -> np.ndarray:
    room = np.sqrt(max(1.0 - rho3_min**2 - p["rho1"] ** 2, 0.0))
    col = {n: i for i, n in enumerate(r2.PARAMS)}
    C = np.zeros((len(r2.PARAMS), len(free)))
    for j, n in enumerate(free):
        if n == "rho1":
            C[col["rho1"], j] = 1.0
            C[col["rho2"], j] = -p["b"] * p["rho1"] / room if room > 0.0 else 0.0
        elif n == "b":
            C[col["rho2"], j] = room
        else:
            C[col[n], j] = 1.0
            if n == "H" and p["H2"] is None:
                C[col["H2"], j] = 1.0
    return C


def fit_rough2(
    spx: list[Smile],
    vix: list[VixSmile],
    xi: ForwardVariance,
    start: r2.RoughTwoFactor,
    fixed: tuple[str, ...] = (),
    free_curve: bool = True,
    delta: tuple[float, float] = (0.05, 0.95),
    band: tuple[float, float] = (0.8, 2.5),
    future_weight: float = 1.0,
    n_steps: int = 64,
    n_paths: int = 20_000,
    n_qmc: int = 2**13,
    seed: int = 0,
    rho3_min: float = 0.0,
    jac: Jacobian = "pathwise",
) -> Rough2Fit:
    unknown = set(fixed) - set(ROUGH2)
    if unknown:
        raise ValueError(f"unknown parameters {sorted(unknown)}, expected some of {ROUGH2}")
    if jac not in ("pathwise", "fd"):
        raise ValueError(f"jac must be 'pathwise' or 'fd', got {jac!r}")
    p0 = rough2_params(start, rho3_min)
    free = [n for n in ROUGH2 if n not in fixed and not (n == "H2" and p0["H2"] is None)]
    data = sorted(quotes(spx, delta), key=lambda d: d[1])
    picked = vix_quotes(vix, band)
    n_free = free_knots(xi, max(s.T for s in vix) + vm.WINDOW) if free_curve else 0
    nf = len(free)

    def params(x):
        return p0 | {n: float(v) for n, v in zip(free, x[:nf], strict=True)}

    def model(x):
        return rough2_model(params(x), xi.scaled(np.exp(x[nf:])), rho3_min)

    def residuals(x):
        m = model(x)
        out = []
        for i, (K, T, iv, sc) in enumerate(data):
            model_iv = r2.smooth_iv(m, K, T, n_steps, n_paths, seed=seed + i)
            out.append(sc * (np.nan_to_num(model_iv) - iv))
        for q in picked:
            law = vm.rough_two_factor(m, q[0].T, n_qmc=n_qmc, seed=seed)
            out.append(vix_residuals(law, q, future_weight))
        return np.concatenate(out)

    def with_jacobian(x):
        m = model(x)
        C = rough2_chain(params(x), free, rho3_min)
        knots = m.xi.T
        out, rows = [], []
        for i, (K, T, iv, sc) in enumerate(data):
            g = r2.smooth_grad(m, K, T, n_steps, n_paths, seed=seed + i)
            ok = np.isfinite(g.iv)
            t = np.arange(n_steps) * (T / n_steps)
            piece = np.minimum(np.searchsorted(knots, t, side="right"), len(knots) - 1)
            dk = g.dlogxi @ (piece[:, None] == np.arange(n_free))
            J = np.column_stack([g.dparams @ C, dk])
            out.append(sc * (np.where(ok, g.iv, 0.0) - iv))
            rows.append(np.where(ok[:, None], sc[:, None] * J, 0.0))
        for s, ok, sc in picked:
            g = vm.two_factor_smile(m, s.T, s.K[ok] / 100.0, n_qmc=n_qmc, seed=seed)
            fine = np.isfinite(g.iv)
            P = len(r2.PARAMS)
            J = np.column_stack([g.jac[:, :P] @ C, g.jac[:, P : P + n_free]])
            dF = np.r_[g.dF[:P] @ C, g.dF[P : P + n_free]]
            out.append(
                np.r_[
                    sc * (np.where(fine, g.iv, 0.0) - s.mid[ok]),
                    future_weight * (100.0 * g.F / s.F - 1.0),
                ]
            )
            J = np.where(fine[:, None], sc[:, None] * J, 0.0)
            rows.append(np.vstack([J, future_weight * 100.0 * dF / s.F]))
        return np.concatenate(out), np.vstack(rows)

    edge = min(HI2["rho1"], np.sqrt(1.0 - rho3_min**2))
    lo = np.r_[[max(LO2[n], -edge) if n == "rho1" else LO2[n] for n in free], [-CURVE] * n_free]
    hi = np.r_[[min(HI2[n], edge) if n == "rho1" else HI2[n] for n in free], [CURVE] * n_free]
    x0 = np.clip(np.r_[[p0[n] for n in free], np.zeros(n_free)], lo, hi)
    if jac == "pathwise":
        memo = {}

        def evaluate(x):
            key = x.tobytes()
            if key not in memo:
                memo.clear()
                memo[key] = with_jacobian(x)
            return memo[key]

        res = least_squares(
            lambda x: evaluate(x)[0],
            x0,
            jac=lambda x: evaluate(x)[1],
            bounds=(lo, hi),
            x_scale="jac",
        )
    else:
        res = least_squares(residuals, x0, bounds=(lo, hi), x_scale="jac", diff_step=1e-4)
    return Rough2Fit(model(res.x), np.exp(res.x[nf:]), float(res.cost), int(res.nfev))


def _room(rho1: float, rho3_min: float) -> float:
    return float(np.sqrt(max(1.0 - rho3_min**2 - rho1**2, 0.0)))


def markov_params(m: bf.Model, rho3_min: float = 0.0) -> dict[str, float]:
    room = _room(m.rho1, rho3_min)
    b = float(np.clip(m.side / room, -1.0, 1.0)) if room > 0.0 else 0.0
    if isinstance(m, bf.OUMixture):
        return dict(nu=m.nu, eta=m.eta, rho=m.rho, chi=m.chi, k1=m.k1, k2=m.k2, rho1=m.rho1, b=b)
    p = dict(omega=m.omega, theta=m.theta, k1=m.k1, k2=m.k2, rho12=m.rho12, rho1=m.rho1, b=b)
    if isinstance(m, bf.MixedBergomi):
        p |= dict(omega2=m.omega2, gamma=m.gamma)
    return p


def markov_model(p: dict[str, float], xi: ForwardVariance, rho3_min: float = 0.0) -> bf.Model:
    side = p["b"] * _room(p["rho1"], rho3_min)
    if "chi" in p:
        names = ("nu", "eta", "rho", "chi", "k1", "k2", "rho1")
        return bf.OUMixture(xi, **{n: float(p[n]) for n in names}, rho2=float(side))
    rho2 = p["rho12"] * p["rho1"] + np.sqrt(1.0 - p["rho12"] ** 2) * side
    names = ("omega", "theta", "k1", "k2", "rho12", "rho1")
    kw = {n: float(p[n]) for n in names} | dict(rho2=float(rho2))
    if "gamma" in p:
        return bf.MixedBergomi(xi, omega2=float(p["omega2"]), gamma=float(p["gamma"]), **kw)
    return bf.TwoFactorBergomi(xi, **kw)


def fit_markov(
    spx: list[Smile],
    vix: list[VixSmile],
    xi: ForwardVariance,
    start: bf.Model,
    fixed: tuple[str, ...] = (),
    free_curve: bool = True,
    delta: tuple[float, float] = (0.05, 0.95),
    band: tuple[float, float] = (0.8, 2.5),
    future_weight: float = 1.0,
    n_steps: int = 64,
    n_paths: int = 20_000,
    seed: int = 0,
    rho3_min: float = 0.0,
    jac: Jacobian = "pathwise",
    h: float = 1e-6,
) -> MarkovFit:
    names = {bf.MixedBergomi: MIXED, bf.OUMixture: OU}.get(type(start), MARKOV)
    unknown = set(fixed) - set(names)
    if unknown:
        raise ValueError(f"unknown parameters {sorted(unknown)}, expected some of {names}")
    if jac not in ("pathwise", "fd"):
        raise ValueError(f"jac must be 'pathwise' or 'fd', got {jac!r}")
    p0 = markov_params(start, rho3_min)
    free = [n for n in names if n not in fixed]
    data = sorted(quotes(spx, delta), key=lambda d: d[1])
    picked = vix_quotes(vix, band)
    n_free = free_knots(xi, max(s.T for s in vix) + vm.WINDOW) if free_curve else 0
    nf = len(free)

    edge = min(HI_M["rho1"], np.sqrt(1.0 - rho3_min**2))
    lo = np.r_[[max(LO_M[n], -edge) if n == "rho1" else LO_M[n] for n in free], [-CURVE] * n_free]
    hi = np.r_[[min(HI_M[n], edge) if n == "rho1" else HI_M[n] for n in free], [CURVE] * n_free]

    def params(x):
        return p0 | {n: float(v) for n, v in zip(free, x[:nf], strict=True)}

    def model(x):
        return markov_model(params(x), xi.scaled(np.exp(x[nf:])), rho3_min)

    def chain(p):
        room = _room(p["rho1"], rho3_min)
        col = {n: i for i, n in enumerate(start.params)}
        C = np.zeros((len(start.params), nf))
        for j, n in enumerate(free):
            if n == "b":
                C[col["side"], j] = room
            elif n in col:
                C[col[n], j] = 1.0
                if n == "rho1":
                    C[col["side"], j] = -p["b"] * p["rho1"] / room if room > 0.0 else 0.0
        return C

    def spx_iv(m, i, K, T):
        return bf.smooth_iv(m, K, T, n_steps, n_paths, seed=seed + i)

    def with_jacobian(x):
        m = model(x)
        C = chain(params(x))
        knots = m.xi.T
        step = np.where(x + h > hi, -h, h)
        bumped = [model(x + step[j] * np.eye(len(x))[j]) for j in range(len(x))]
        rates = [j for j, n in enumerate(free) if n in ("k1", "k2")]
        out, rows = [], []
        for i, (K, T, iv, sc) in enumerate(data):
            g = bf.smooth_grad(m, K, T, n_steps, n_paths, seed=seed + i)
            ok = np.isfinite(g.iv)
            t = np.arange(n_steps) * (T / n_steps)
            piece = np.minimum(np.searchsorted(knots, t, side="right"), len(knots) - 1)
            J = np.column_stack([g.dparams @ C, g.dlogxi @ (piece[:, None] == np.arange(n_free))])
            for j in rates:
                J[:, j] = (spx_iv(bumped[j], i, K, T) - g.iv) / step[j]
            out.append(sc * (np.where(ok, g.iv, 0.0) - iv))
            rows.append(np.where(ok[:, None], sc[:, None] * J, 0.0))
        for q in picked:
            r = vix_residuals(bf.vix_law(m, q[0].T), q, future_weight)
            bumps = [vix_residuals(bf.vix_law(b, q[0].T), q, future_weight) for b in bumped]
            out.append(r)
            rows.append(np.column_stack([(rb - r) / d for rb, d in zip(bumps, step, strict=True)]))
        return np.concatenate(out), np.vstack(rows)

    def residuals(x):
        m = model(x)
        out = []
        for i, (K, T, iv, sc) in enumerate(data):
            out.append(sc * (np.nan_to_num(spx_iv(m, i, K, T)) - iv))
        out += [vix_residuals(bf.vix_law(m, q[0].T), q, future_weight) for q in picked]
        return np.concatenate(out)

    x0 = np.clip(np.r_[[p0[n] for n in free], np.zeros(n_free)], lo, hi)
    if jac == "pathwise":
        memo = {}

        def evaluate(x):
            key = x.tobytes()
            if key not in memo:
                memo.clear()
                memo[key] = with_jacobian(x)
            return memo[key]

        res = least_squares(
            lambda x: evaluate(x)[0],
            x0,
            jac=lambda x: evaluate(x)[1],
            bounds=(lo, hi),
            x_scale="jac",
        )
    else:
        res = least_squares(residuals, x0, bounds=(lo, hi), x_scale="jac", diff_step=1e-4)
    return MarkovFit(model(res.x), np.exp(res.x[nf:]), float(res.cost), int(res.nfev))


class FastFit(NamedTuple):
    model: nf.FastMixture
    factors: np.ndarray
    cost: float
    evals: int


def _spot(rho0: float, c1: float, c2: float, rho3_min: float):
    r1 = np.sqrt(max(1.0 - rho3_min**2 - rho0**2, 0.0))
    s1 = np.sqrt(1.0 - c1 * c1)
    rho1, rho2 = c1 * r1, c2 * r1 * s1
    dr1 = -rho0 / r1 if r1 > 0.0 else 0.0
    J = np.array(
        [
            [1.0, 0.0, 0.0],
            [c1 * dr1, r1, 0.0],
            [c2 * s1 * dr1, -c2 * r1 * c1 / s1, r1 * s1],
        ]
    )
    return rho1, rho2, J


def fast_params(m: nf.FastMixture, rho3_min: float = 0.0) -> dict[str, float]:
    r1 = np.sqrt(max(1.0 - rho3_min**2 - m.rho0**2, 0.0))
    c1 = float(np.clip(m.rho1 / r1, -0.999, 0.999)) if r1 > 0.0 else 0.0
    r2 = r1 * np.sqrt(1.0 - c1 * c1)
    c2 = float(np.clip(m.rho2 / r2, -1.0, 1.0)) if r2 > 0.0 else 0.0
    return dict(nu=m.nu, eta=m.eta, rho=m.rho, chi=m.chi, nu0=m.nu0, rho0=m.rho0, c1=c1, c2=c2)


def fast_model(
    p: dict[str, float], xi: ForwardVariance, rates: tuple[float, float, float], rho3_min: float
) -> nf.FastMixture:
    rho1, rho2, _ = _spot(p["rho0"], p["c1"], p["c2"], rho3_min)
    loads = {n: float(p[n]) for n in nf.FAST_PARAMS}
    k0, k1, k2 = rates
    return nf.FastMixture(
        xi, **loads, k0=k0, k1=k1, k2=k2, rho0=float(p["rho0"]), rho1=rho1, rho2=rho2
    )


def fit_fast(
    spx: list[Smile],
    vix: list[VixSmile],
    xi: ForwardVariance,
    start: nf.FastMixture,
    fixed: tuple[str, ...] = (),
    free_curve: bool = True,
    delta: tuple[float, float] = (0.05, 0.95),
    band: tuple[float, float] = (0.8, 2.5),
    future_weight: float = 1.0,
    n_steps: int = 64,
    n_paths: int = 20_000,
    seed: int = 0,
    rho3_min: float = 0.0,
) -> FastFit:
    unknown = set(fixed) - set(FAST)
    if unknown:
        raise ValueError(f"unknown parameters {sorted(unknown)}, expected some of {FAST}")
    rates = (start.k0, start.k1, start.k2)
    p0 = fast_params(start, rho3_min)
    free = [n for n in FAST if n not in fixed]
    data = sorted(quotes(spx, delta), key=lambda d: d[1])
    picked = vix_quotes(vix, band)
    n_free = free_knots(xi, max(s.T for s in vix) + vm.WINDOW) if free_curve else 0
    n_par = len(free)
    edge = 0.999 * np.sqrt(1.0 - rho3_min**2)
    lo = np.r_[[max(LO_F[n], -edge) if n == "rho0" else LO_F[n] for n in free], [-CURVE] * n_free]
    hi = np.r_[[min(HI_F[n], edge) if n == "rho0" else HI_F[n] for n in free], [CURVE] * n_free]

    def params(x):
        return p0 | {n: float(v) for n, v in zip(free, x[:n_par], strict=True)}

    def model(x):
        return fast_model(params(x), xi.scaled(np.exp(x[n_par:])), rates, rho3_min)

    def chain(p):
        _, _, J = _spot(p["rho0"], p["c1"], p["c2"], rho3_min)
        C = np.zeros((len(nf.FastMixture.params), n_par))
        for j, n in enumerate(free):
            if n in nf.FAST_PARAMS:
                C[nf.FAST_PARAMS.index(n), j] = 1.0
            else:
                C[len(nf.FAST_PARAMS) :, j] = J[:, ("rho0", "c1", "c2").index(n)]
        return C

    def evaluate(x):
        m = model(x)
        C = chain(params(x))
        knots = m.xi.T
        out, rows = [], []
        for i, (K, T, iv, sc) in enumerate(data):
            g = nf.smooth_grad(m, K, T, n_steps, n_paths, seed=seed + i)
            ok = np.isfinite(g.iv)
            t = np.arange(n_steps) * (T / n_steps)
            piece = np.minimum(np.searchsorted(knots, t, side="right"), len(knots) - 1)
            J = np.column_stack([g.dparams @ C, g.dlogxi @ (piece[:, None] == np.arange(n_free))])
            out.append(sc * (np.where(ok, g.iv, 0.0) - iv))
            rows.append(np.where(ok[:, None], sc[:, None] * J, 0.0))
        full = np.zeros((len(C) + n_free, len(x)))
        full[: len(C), :n_par] = C
        full[len(C) :, n_par:] = np.eye(n_free)
        for s, ok, sc in picked:
            g = nf.vix_grad(m, s.T, s.K[ok] / 100.0, n_free)
            live = np.isfinite(g.iv)
            out.append(
                np.r_[
                    sc * (np.where(live, g.iv, 0.0) - s.mid[ok]),
                    future_weight * (100.0 * g.future / s.F - 1.0),
                ]
            )
            J = np.where(live[:, None], sc[:, None] * g.div, 0.0)
            rows.append(np.vstack([J, future_weight * 100.0 / s.F * g.dfuture]) @ full)
        return np.concatenate(out), np.vstack(rows)

    memo = {}

    def cached(x):
        key = x.tobytes()
        if key not in memo:
            memo.clear()
            memo[key] = evaluate(x)
        return memo[key]

    x0 = np.clip(np.r_[[p0[n] for n in free], np.zeros(n_free)], lo, hi)
    res = least_squares(
        lambda x: cached(x)[0],
        x0,
        jac=lambda x: cached(x)[1],
        bounds=(lo, hi),
        x_scale="jac",
    )
    return FastFit(model(res.x), np.exp(res.x[n_par:]), float(res.cost), int(res.nfev))
