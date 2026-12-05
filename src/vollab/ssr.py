from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple, Protocol

import numpy as np
from numpy.typing import ArrayLike
from scipy.integrate import quad
from scipy.special import ndtri

from vollab.history import Series, align
from vollab.surface import Smile, delta_band


def first_order(kernel: Callable[[float], float], T: ArrayLike) -> np.ndarray:
    def one(T):
        level = quad(kernel, 0.0, T, epsrel=1e-12, limit=200)[0]
        ramp = quad(lambda u: (T - u) * kernel(u), 0.0, T, epsrel=1e-12, limit=200)[0]
        return T * level / ramp

    return np.vectorize(one, otypes=[float])(np.asarray(T, dtype=float))


class Affine(Protocol):
    rho: float

    def exponents(self, u: ArrayLike, T: float) -> tuple[np.ndarray, np.ndarray]: ...


class Exact(NamedTuple):
    ratio: np.ndarray
    beta: np.ndarray
    skew: np.ndarray
    atm: np.ndarray


def _phi(m: Affine, a: np.ndarray, T: float) -> tuple[np.ndarray, np.ndarray]:
    psi, dpsi = m.exponents(a - 0.5j, T)
    phi = np.exp(psi)
    if not (np.all(np.abs(phi) <= 1.0 + 1e-9) and np.all(np.isfinite(dpsi))):
        raise ValueError(f"|phi(u - i/2)| above 1 or not finite for u up to {a[-1]:g}, add steps")
    return phi, dpsi


def _cutoff(m: Affine, T: float, tol: float) -> float:
    a = 8.0
    while a < 1e7:
        phi, dpsi = _phi(m, np.array([a]), T)
        if abs(phi[0]) * (a + abs(dpsi[0])) < tol * a * a:
            return a
        a *= 2.0
    raise ValueError(f"characteristic function still above {tol} at u = 1e7")


def affine(m: Affine, T: ArrayLike, panels: int = 32, order: int = 16, tol: float = 1e-13) -> Exact:
    x, w = np.polynomial.legendre.leggauss(order)
    rows = []
    for t in np.atleast_1d(np.asarray(T, dtype=float)):
        edges = np.r_[0.0, np.geomspace(0.25, _cutoff(m, t, tol), panels)]
        half = 0.5 * np.diff(edges)[:, None]
        a = (edges[:-1, None] + half * (x + 1.0)).ravel()
        wt = (half * w).ravel() / (a * a + 0.25)
        phi, dpsi = _phi(m, a, t)
        call = 1.0 - wt @ phi.real / np.pi
        total = (2.0 * ndtri(0.5 * (1.0 + call))) ** 2
        scale = np.sqrt(2.0 / (np.pi * t)) * np.exp(total / 8.0)
        skew = -scale * (wt @ (a * phi.imag))
        beta = -m.rho * scale * (wt @ (dpsi * phi).real)
        rows.append((beta / skew, beta, skew, np.sqrt(total / t)))
    return Exact(*map(np.array, zip(*rows, strict=True)))


class Beta(NamedTuple):
    beta: float
    se: float
    n: int


def beta(vol: Series, spot: Series, start: np.datetime64, end: np.datetime64) -> Beta:
    d, v, s = align(vol, spot)
    keep = (d >= start) & (d <= end)
    dv, dx = np.diff(v[keep]), np.diff(np.log(s[keep]))
    n = len(dx)
    if n < 3:
        raise ValueError(f"need at least 3 daily changes between {start} and {end}, got {n}")
    xc = dx - dx.mean()
    b = (xc @ (dv - dv.mean())) / (xc @ xc)
    resid = dv - dv.mean() - b * xc
    return Beta(float(b), float(np.sqrt(resid @ resid / (n - 2) / (xc @ xc))), n)


def smile_skew(s: Smile, iv: np.ndarray | None = None, band=(0.25, 0.75)) -> float:
    ok = delta_band(s, band)
    return float(np.polyfit(s.k[ok], (s.iv if iv is None else iv)[ok], 2)[1])


def skew_at(smiles: list[Smile], T: ArrayLike) -> np.ndarray:
    ts = np.array([s.T for s in smiles])
    order = np.argsort(ts)
    sk = np.array([smile_skew(smiles[i]) for i in order])
    if np.any(sk >= 0.0):
        raise ValueError("skew interpolation in log-log needs every smile skew negative")
    lt = np.log(np.asarray(T, dtype=float))
    return -np.exp(np.interp(lt, np.log(ts[order]), np.log(-sk)))
