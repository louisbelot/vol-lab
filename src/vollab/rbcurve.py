from __future__ import annotations

from functools import partial
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import least_squares

from vollab import joint
from vollab import rbergomi as rb
from vollab.core import Backend, use_cpp
from vollab.surface import Smile
from vollab.varswap import ForwardVariance
from vollab.vixmodel import WINDOW, rough_future, rough_smile
from vollab.vixopt import Smile as VixSmile


class Session(NamedTuple):
    smiles: list[Smile]
    futures: tuple[tuple[float, float], ...] = ()
    knots: ArrayLike | None = None
    vix: tuple[VixSmile, ...] = ()


class Problem(NamedTuple):
    data: list[tuple[np.ndarray, float, np.ndarray, np.ndarray]]
    knots: np.ndarray
    futures: np.ndarray
    xi0: np.ndarray
    vix: list[tuple[VixSmile, np.ndarray, np.ndarray]]


class SessionsFit(NamedTuple):
    H: float
    eta: float
    rho: float
    curves: list[ForwardVariance]
    rmse: list[np.ndarray]
    futures_err: list[np.ndarray]
    vix_err: list[np.ndarray]
    nfev: int
    njev: int

    def model(self, i: int) -> rb.RoughBergomi:
        return rb.RoughBergomi(self.curves[i], eta=self.eta, H=self.H, rho=self.rho)


def smoothness(xi: np.ndarray, lam: float) -> tuple[np.ndarray, np.ndarray]:
    s = np.sqrt(xi)
    D = np.eye(len(xi))[1:] - np.eye(len(xi))[:-1]
    return lam * (D @ s), lam * D * (0.5 / s)


def problem(
    s: Session, delta: tuple[float, float] = (0.05, 0.95), band: tuple[float, float] = (0.8, 2.5)
) -> Problem:
    smiles = sorted(s.smiles, key=lambda q: q.T)
    T = np.array([q.T for q in smiles])
    knots = T if s.knots is None else np.asarray(s.knots, dtype=float)
    mid = 0.5 * (knots + np.r_[0.0, knots[:-1]])
    xi0 = rb.stepped(T, rb.atm_forward_variance(smiles))(mid)
    futures = np.array(s.futures, dtype=float).reshape(-1, 2)
    return Problem(rb.quotes(smiles, delta), knots, futures, xi0, joint.vix_quotes(s.vix, band))


def offsets(problems: list[Problem]) -> np.ndarray:
    return 3 + np.cumsum([0] + [len(p.knots) for p in problems])


def residuals(
    problems: list[Problem],
    x: ArrayLike,
    n_steps: int,
    n_paths: int,
    smooth: float = 0.0,
    weight: float = 1.0,
    vix_weight: float = 1.0,
    seed: int = 0,
    jacobian: bool = False,
    backend: Backend = "cpp",
    threads: int = 0,
    window: float = WINDOW,
) -> tuple[np.ndarray, np.ndarray | None]:
    x = np.asarray(x, dtype=float)
    H, eta, rho = x[:3]
    off = offsets(problems)
    res, blocks = [], []
    for i, p in enumerate(problems):
        cols = np.r_[0:3, off[i] : off[i + 1]]
        xi = x[off[i] : off[i + 1]]
        r, J = rb.curve_residuals(
            p.data,
            p.knots,
            x[cols],
            n_steps,
            n_paths,
            seed=seed + 1000 * i,
            jacobian=jacobian,
            backend=backend,
            threads=threads,
        )
        m = rb.RoughBergomi(rb.stepped(p.knots, xi), eta=eta, H=H, rho=rho)
        fr, fJ = [], []
        for T, F in p.futures:
            g = rough_future(m, T, window, seed=i)
            fr.append(weight * (g.price - F))
            fJ.append(weight * np.r_[g.dH, g.deta, 0.0, g.dxi])
        vr, vJ = [], []
        for q, ok, sc in p.vix:
            g = rough_smile(m, q.T, q.K[ok] / 100.0, window=window, seed=i)
            fine = np.isfinite(g.iv)
            vr.append(vix_weight * sc * np.where(fine, g.iv - q.mid[ok], 0.0))
            jac = np.where(fine[:, None], g.jac, 0.0)
            vJ.append(vix_weight * sc[:, None] * np.insert(jac, 2, 0.0, axis=1))
        vr = np.concatenate(vr) if vr else np.empty(0)
        sr, sJ = smoothness(xi, smooth) if smooth > 0.0 else (np.empty(0), None)
        res += [r, np.array(fr), vr, sr]
        if jacobian:
            Ji = np.zeros((len(r) + len(fr) + len(vr) + len(sr), len(x)))
            Ji[: len(r), cols] = J
            at = len(r)
            if fr:
                Ji[at : at + len(fr), cols] = np.array(fJ)
            at += len(fr)
            if vJ:
                Ji[at : at + len(vr), cols] = np.vstack(vJ)
            at += len(vr)
            if sJ is not None:
                Ji[at:, cols[3:]] = sJ
            blocks.append(Ji)
    return np.concatenate(res), np.vstack(blocks) if jacobian else None


def calibrate(
    sessions: list[Session],
    start: tuple[float, float, float] = (0.1, 1.5, -0.7),
    smooth: float = 0.0,
    weight: float = 1.0,
    vix_weight: float = 1.0,
    delta: tuple[float, float] = (0.05, 0.95),
    band: tuple[float, float] = (0.8, 2.5),
    n_steps: int = 64,
    n_paths: int = 20_000,
    seed: int = 0,
    jac: rb.Jacobian = "pathwise",
    backend: Backend = "cpp",
    threads: int = 0,
) -> SessionsFit:
    if jac not in ("pathwise", "fd"):
        raise ValueError(f"jac must be 'pathwise' or 'fd', got {jac!r}")
    if jac == "pathwise" and not use_cpp(backend):
        raise ValueError("the pathwise Jacobian needs the C++ core")
    if weight <= 0.0 or vix_weight <= 0.0:
        raise ValueError(f"weights must be positive, got {weight} and {vix_weight}")
    problems = [problem(s, delta, band) for s in sessions]
    n_xi = sum(len(p.knots) for p in problems)
    lo = [*rb.BOUNDS[0], *np.full(n_xi, rb.XI_BOUNDS[0])]
    hi = [*rb.BOUNDS[1], *np.full(n_xi, rb.XI_BOUNDS[1])]
    x0 = np.clip([*start, *np.concatenate([p.xi0 for p in problems])], lo, hi)
    run = partial(
        residuals,
        problems,
        n_steps=n_steps,
        n_paths=n_paths,
        smooth=smooth,
        weight=weight,
        vix_weight=vix_weight,
        seed=seed,
        backend=backend,
        threads=threads,
    )
    if jac == "pathwise":
        kw = dict(jac=lambda x: run(x, jacobian=True)[1])
    else:
        kw = dict(diff_step=1e-4)
    out = least_squares(lambda x: run(x)[0], x0, bounds=(lo, hi), x_scale="jac", **kw)
    off = offsets(problems)
    curves, rmse, ferr, verr = [], [], [], []
    at = 0
    for i, p in enumerate(problems):
        curves.append(rb.stepped(p.knots, out.x[off[i] : off[i + 1]]))
        sizes = [len(d[0]) for d in p.data]
        smile = out.fun[at : at + sum(sizes)]
        rmse.append(
            np.array([100.0 * np.sqrt(r @ r) for r in np.split(smile, np.cumsum(sizes)[:-1])])
        )
        at += sum(sizes)
        ferr.append(100.0 * out.fun[at : at + len(p.futures)] / weight)
        at += len(p.futures)
        v = []
        for _, ok, _ in p.vix:
            r = out.fun[at : at + ok.sum()]
            v.append(100.0 * np.sqrt(r @ r) / vix_weight)
            at += ok.sum()
        verr.append(np.array(v))
        at += len(p.knots) - 1 if smooth > 0.0 else 0
    H, eta, rho = (float(v) for v in out.x[:3])
    return SessionsFit(H, eta, rho, curves, rmse, ferr, verr, out.nfev, out.njev)
