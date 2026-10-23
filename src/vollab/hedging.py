from __future__ import annotations

from typing import NamedTuple

import numpy as np

from vollab import bs
from vollab.bs import Kind, payoff_sign
from vollab.mc import Seed


class Hedge(NamedTuple):
    pnl: np.ndarray
    gamma_pnl: np.ndarray
    cost: np.ndarray


def gbm(
    S0: float, mu: float, sigma: float, T: float, n_steps: int, n_paths: int, seed: Seed = None
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    dx = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * rng.standard_normal((n_steps, n_paths))
    x = np.vstack([np.zeros(n_paths), np.cumsum(dx, axis=0)])
    return S0 * np.exp(x)


def leland_vol(sigma: float, cost: float, dt: float, side: float = -1.0) -> float:
    return sigma * np.sqrt(1.0 - side * 2.0 * cost * np.sqrt(2.0 / np.pi) / (sigma * np.sqrt(dt)))


def hedge(
    S: np.ndarray,
    K: float,
    T: float,
    r: float,
    sigma_price: float,
    sigma_hedge: float | None = None,
    kind: Kind = "call",
    side: float = 1.0,
    cost: float = 0.0,
) -> Hedge:
    sigma_hedge = sigma_price if sigma_hedge is None else sigma_hedge
    n = len(S) - 1
    dt = T / n
    t = dt * np.arange(n + 1)[:, None]
    g = bs.greeks(S[:-1], K, T - t[:-1], r, sigma_hedge, kind=kind)

    shares = -side * g.delta
    trades = np.diff(shares, axis=0, prepend=0.0)
    cost_paid = (np.exp(-r * t[:-1]) * cost * np.abs(trades) * S[:-1]).sum(axis=0)

    Sd = S * np.exp(-r * t)
    payoff = np.maximum(payoff_sign(kind) * (S[-1] - K), 0.0)
    premium = bs.price(S[0, 0], K, T, r, sigma_price, kind=kind)
    pnl = side * (np.exp(-r * T) * payoff - premium)
    pnl = pnl + (shares * np.diff(Sd, axis=0)).sum(axis=0) - cost_paid

    R = Sd[1:] / Sd[:-1] - 1.0
    dollar_gamma = np.exp(-r * t[:-1]) * 0.5 * side * g.gamma * S[:-1] ** 2
    gamma_pnl = (dollar_gamma * (R * R - sigma_hedge**2 * dt)).sum(axis=0)
    return Hedge(pnl, gamma_pnl, cost_paid)
