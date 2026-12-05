from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy.integrate import quad

from vollab.history import Series, align
from vollab.surface import Smile, delta_band


def first_order(kernel: Callable[[float], float], T: ArrayLike) -> np.ndarray:
    def one(T):
        level = quad(kernel, 0.0, T, epsrel=1e-12, limit=200)[0]
        ramp = quad(lambda u: (T - u) * kernel(u), 0.0, T, epsrel=1e-12, limit=200)[0]
        return T * level / ramp

    return np.vectorize(one, otypes=[float])(np.asarray(T, dtype=float))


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
