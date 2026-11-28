from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.optimize import least_squares

from vollab import quintic as qn
from vollab import rbergomi2 as r2
from vollab import vixmodel as vm
from vollab.core import Backend
from vollab.rbergomi import quotes
from vollab.surface import Smile
from vollab.varswap import ForwardVariance
from vollab.vixopt import Smile as VixSmile

LO = [-0.999, -1.5, 1e-3, 0.0, 0.0]
HI = [0.0, 0.45, 5.0, 5.0, 5.0]
CURVE = 1.0
ROUGH2 = ("H", "nu", "eta", "rho", "chi", "rho1", "b")
LO2 = dict(H=0.01, nu=0.05, eta=0.05, rho=-1.0, chi=0.0, rho1=-0.999, b=-0.999)
HI2 = dict(H=0.49, nu=6.0, eta=6.0, rho=1.0, chi=1.0, rho1=0.999, b=0.999)


class Rough2Fit(NamedTuple):
    model: r2.RoughTwoFactor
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
    law = vm.law(m, s.T, **kw)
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


def rough2_params(m: r2.RoughTwoFactor) -> dict[str, float]:
    b = m.rho2 / np.sqrt(1.0 - m.rho1**2)
    return dict(H=m.H, nu=m.nu, eta=m.eta, rho=m.rho, chi=m.chi, rho1=m.rho1, b=b)


def rough2_model(p: dict[str, float], xi: ForwardVariance) -> r2.RoughTwoFactor:
    rho2 = p["b"] * np.sqrt(1.0 - p["rho1"] ** 2)
    names = ("nu", "eta", "rho", "chi", "H", "rho1")
    return r2.RoughTwoFactor(xi, **{n: float(p[n]) for n in names}, rho2=float(rho2))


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
) -> Rough2Fit:
    unknown = set(fixed) - set(ROUGH2)
    if unknown:
        raise ValueError(f"unknown parameters {sorted(unknown)}, expected some of {ROUGH2}")
    free = [n for n in ROUGH2 if n not in fixed]
    data = sorted(quotes(spx, delta), key=lambda d: d[1])
    picked = vix_quotes(vix, band)
    n_free = free_knots(xi, max(s.T for s in vix) + vm.WINDOW) if free_curve else 0
    p0 = rough2_params(start)

    def model(x):
        p = p0 | {n: float(v) for n, v in zip(free, x[: len(free)], strict=True)}
        return rough2_model(p, xi.scaled(np.exp(x[len(free) :])))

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

    lo = np.r_[[LO2[n] for n in free], [-CURVE] * n_free]
    hi = np.r_[[HI2[n] for n in free], [CURVE] * n_free]
    x0 = np.clip(np.r_[[p0[n] for n in free], np.zeros(n_free)], lo, hi)
    res = least_squares(residuals, x0, bounds=(lo, hi), x_scale="jac", diff_step=1e-4)
    return Rough2Fit(model(res.x), np.exp(res.x[len(free) :]), float(res.cost), int(res.nfev))
