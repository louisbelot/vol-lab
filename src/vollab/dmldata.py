from __future__ import annotations

from typing import Literal, NamedTuple

import numpy as np
from scipy.special import ndtr

from vollab import bs
from vollab.bs import norm_pdf
from vollab.mc import Seed

Labels = Literal["pathwise", "lr", "mixed"]


class Samples(NamedTuple):
    x: np.ndarray
    y: np.ndarray
    dydx: np.ndarray


class Basket(NamedTuple):
    w: np.ndarray
    vols: np.ndarray
    corr: np.ndarray

    @property
    def cov(self) -> np.ndarray:
        return self.vols[:, None] * self.corr * self.vols[None, :]

    @property
    def sigma(self) -> float:
        return float(np.sqrt(self.w @ self.cov @ self.w))


def _spots(m: int, spot: float, vol: float, T: float, rng: np.random.Generator) -> np.ndarray:
    return spot * np.exp(-0.5 * vol**2 * T + vol * np.sqrt(T) * rng.standard_normal(m))


def call(
    m: int,
    K: float = 1.1,
    sigma: float = 0.2,
    T: float = 1.0,
    spot: float = 1.0,
    T0: float = 1.0,
    vol_mult: float = 1.5,
    seed: Seed = None,
) -> Samples:
    rng = np.random.default_rng(seed)
    S = _spots(m, spot, vol_mult * sigma, T0, rng)
    ST = S * np.exp(-0.5 * sigma**2 * T + sigma * np.sqrt(T) * rng.standard_normal(m))
    itm = ST > K
    return Samples(S[:, None], np.maximum(ST - K, 0.0), (itm * ST / S)[:, None])


def call_surface(
    m: int,
    K: float = 1.0,
    sigma: tuple[float, float] = (0.1, 0.4),
    T: tuple[float, float] = (0.1, 2.0),
    spot: float = 1.0,
    spread: float = 0.3,
    seed: Seed = None,
) -> Samples:
    rng = np.random.default_rng(seed)
    S = _spots(m, spot, spread, 1.0, rng)
    vol = rng.uniform(*sigma, m)
    tau = rng.uniform(*T, m)
    z = rng.standard_normal(m)
    ST = S * np.exp(-0.5 * vol**2 * tau + vol * np.sqrt(tau) * z)
    itm = ST > K
    dS = ST / S
    dvol = ST * (np.sqrt(tau) * z - vol * tau)
    dtau = ST * (0.5 * vol * z / np.sqrt(tau) - 0.5 * vol**2)
    d = itm[:, None] * np.column_stack([dS, dvol, dtau])
    return Samples(np.column_stack([S, vol, tau]), np.maximum(ST - K, 0.0), d)


def digital(
    m: int,
    K: float = 1.1,
    sigma: float = 0.2,
    T: float = 1.0,
    spot: float = 1.0,
    T0: float = 1.0,
    vol_mult: float = 1.5,
    labels: Labels = "lr",
    seed: Seed = None,
) -> Samples:
    rng = np.random.default_rng(seed)
    S = _spots(m, spot, vol_mult * sigma, T0, rng)
    z = rng.standard_normal(m)
    pay = (S * np.exp(-0.5 * sigma**2 * T + sigma * np.sqrt(T) * z) > K).astype(float)
    d = np.zeros(m) if labels == "pathwise" else pay * z / (S * sigma * np.sqrt(T))
    return Samples(S[:, None], pay, d[:, None])


def digital_price(S, K: float, sigma: float, T: float) -> tuple[np.ndarray, np.ndarray]:
    _, d2 = bs.d1_d2(S, K, T, 0.0, sigma)
    return ndtr(d2), norm_pdf(d2) / (np.asarray(S) * sigma * np.sqrt(T))


def down_out(
    m: int,
    K: float = 1.0,
    B: float = 0.85,
    sigma: float = 0.2,
    T: float = 1.0,
    t_b: float = 0.5,
    spot: float = 1.0,
    T0: float = 1.0,
    vol_mult: float = 1.5,
    labels: Labels = "mixed",
    seed: Seed = None,
) -> Samples:
    rng = np.random.default_rng(seed)
    S = _spots(m, spot, vol_mult * sigma, T0, rng)
    z1, z2 = rng.standard_normal((2, m))
    Sb = S * np.exp(-0.5 * sigma**2 * t_b + sigma * np.sqrt(t_b) * z1)
    ST = Sb * np.exp(-0.5 * sigma**2 * (T - t_b) + sigma * np.sqrt(T - t_b) * z2)
    alive = Sb > B
    vanilla = np.maximum(ST - K, 0.0)
    pay = alive * vanilla
    w = z1 / (S * sigma * np.sqrt(t_b))
    if labels == "lr":
        d = pay * w
    elif labels == "mixed":
        d = (ST > K) * ST / S - (~alive) * vanilla * w
    else:
        d = alive * (ST > K) * ST / S
    return Samples(S[:, None], pay, d[:, None])


def down_out_price(
    S,
    K: float = 1.0,
    B: float = 0.85,
    sigma: float = 0.2,
    T: float = 1.0,
    t_b: float = 0.5,
    n: int = 200,
) -> tuple[np.ndarray, np.ndarray]:
    S = np.atleast_1d(np.asarray(S, dtype=float))
    u, wq = np.polynomial.legendre.leggauss(n)
    vol_b = sigma * np.sqrt(t_b)
    zb = (np.log(B / S) + 0.5 * vol_b**2) / vol_b
    hi = 9.0
    lo = np.clip(zb, -hi, hi)
    z = 0.5 * (hi - lo)[:, None] * (u + 1.0) + lo[:, None]
    jac = 0.5 * (hi - lo)[:, None] * wq
    growth = np.exp(-0.5 * vol_b**2 + vol_b * z)
    Sb = S[:, None] * growth
    g = bs.greeks(Sb, K, T - t_b, 0.0, sigma)
    price = (bs.price(Sb, K, T - t_b, 0.0, sigma) * norm_pdf(z) * jac).sum(axis=1)
    edge = bs.price(B, K, T - t_b, 0.0, sigma) * norm_pdf(zb) / (S * vol_b)
    delta = (g.delta * growth * norm_pdf(z) * jac).sum(axis=1) + np.where(zb < hi, edge, 0.0)
    return price, delta


def basket(n: int, seed: Seed = None, vol_range: tuple[float, float] = (0.1, 0.3)) -> Basket:
    rng = np.random.default_rng(seed)
    w = rng.uniform(0.5, 1.5, n)
    A = rng.standard_normal((n, n + 2))
    C = A @ A.T
    sd = np.sqrt(np.diag(C))
    return Basket(w / w.sum(), rng.uniform(*vol_range, n), C / np.outer(sd, sd))


def basket_call(
    m: int,
    market: Basket,
    K: float = 1.1,
    T: float = 1.0,
    spot: float = 1.0,
    T0: float = 1.0,
    vol_mult: float = 1.5,
    seed: Seed = None,
) -> Samples:
    rng = np.random.default_rng(seed)
    n = len(market.w)
    L = np.linalg.cholesky(market.cov)
    S = spot + vol_mult * np.sqrt(T0) * rng.standard_normal((m, n)) @ L.T
    ST = S + np.sqrt(T) * rng.standard_normal((m, n)) @ L.T
    b = ST @ market.w
    itm = b > K
    return Samples(S, np.maximum(b - K, 0.0), itm[:, None] * market.w[None, :])


def bachelier(S, market: Basket, K: float = 1.1, T: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    b = np.asarray(S, dtype=float) @ market.w
    v = market.sigma * np.sqrt(T)
    d = (b - K) / v
    return (b - K) * ndtr(d) + v * norm_pdf(d), ndtr(d)[:, None] * market.w[None, :]
