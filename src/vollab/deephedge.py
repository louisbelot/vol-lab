from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, NamedTuple

import numpy as np
from scipy.special import logsumexp, ndtr

from vollab import bs, hedging, nn
from vollab.mc import Seed
from vollab.nn import Params
from vollab.scalp import ww_band

Policy = Literal["band", "delta"]


class Market(NamedTuple):
    S0: float = 100.0
    K: float = 100.0
    T: float = 0.25
    sigma: float = 0.2
    n_steps: int = 63
    cost: float = 0.002


class Hedger(NamedTuple):
    params: Params
    policy: Policy
    history: np.ndarray


class Stats(NamedTuple):
    price: float
    mean: float
    sd: float
    cvar: float
    cost: float
    turnover: float


def paths(mkt: Market, n_paths: int, seed: Seed = None) -> np.ndarray:
    return hedging.gbm(mkt.S0, 0.0, mkt.sigma, mkt.T, mkt.n_steps, n_paths, seed)


def taus(mkt: Market) -> np.ndarray:
    return mkt.T - mkt.T / mkt.n_steps * np.arange(mkt.n_steps)[:, None]


def _features(S, tau, mkt: Market) -> np.ndarray:
    m = np.log(S / mkt.K) / (mkt.sigma * np.sqrt(mkt.T))
    return np.stack(np.broadcast_arrays(m, tau / mkt.T), axis=-1)


def features(S: np.ndarray, mkt: Market) -> np.ndarray:
    return _features(S[:-1], taus(mkt), mkt)


def clamp_path(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    delta = np.empty_like(lo)
    prev = np.zeros(lo.shape[1])
    for k in range(len(lo)):
        prev = np.minimum(np.maximum(prev, lo[k]), hi[k])
        delta[k] = prev
    return delta


def pnl(S: np.ndarray, delta: np.ndarray, mkt: Market) -> tuple[np.ndarray, np.ndarray]:
    trades = np.diff(delta, axis=0, prepend=0.0)
    cost = mkt.cost * (np.abs(trades) * S[:-1]).sum(axis=0)
    gains = (delta * np.diff(S, axis=0)).sum(axis=0)
    return gains - cost - np.maximum(S[-1] - mkt.K, 0.0), cost


def entropic(X: np.ndarray, lam: float) -> float:
    return float((logsumexp(-lam * X) - np.log(len(X))) / lam)


def bs_delta(S: np.ndarray, mkt: Market, sigma: float | None = None) -> np.ndarray:
    d1, _ = bs.d1_d2(S[:-1], mkt.K, taus(mkt), 0.0, mkt.sigma if sigma is None else sigma)
    return ndtr(d1)


def leland(S: np.ndarray, mkt: Market) -> np.ndarray:
    return bs_delta(S, mkt, hedging.leland_vol(mkt.sigma, mkt.cost, mkt.T / mkt.n_steps))


def whalley_wilmott(S: np.ndarray, mkt: Market, lam: float) -> np.ndarray:
    g = bs.greeks(S[:-1], mkt.K, taus(mkt), 0.0, mkt.sigma)
    h = ww_band(S[:-1], g.gamma, mkt.cost, lam)
    return clamp_path(g.delta - h, g.delta + h)


def band(hedger: Hedger, S, tau, mkt: Market) -> tuple[np.ndarray, np.ndarray]:
    out, _, _ = nn.forward(hedger.params, _features(S, tau, mkt))
    d1, _ = bs.d1_d2(S, mkt.K, tau, 0.0, mkt.sigma)
    return ndtr(d1) - nn.softplus(out[..., 0]), ndtr(d1) + nn.softplus(out[..., 1])


def positions(hedger: Hedger, S: np.ndarray, mkt: Market, chunk: int = 8192) -> np.ndarray:
    x = features(S, mkt)
    out = np.concatenate(
        [nn.forward(hedger.params, x[:, i : i + chunk])[0] for i in range(0, x.shape[1], chunk)],
        axis=1,
    )
    d = bs_delta(S, mkt)
    if hedger.policy == "delta":
        return d + out[..., 0]
    return clamp_path(d - nn.softplus(out[..., 0]), d + nn.softplus(out[..., 1]))


def loss_grad(
    params: Params, S: np.ndarray, mkt: Market, lam: float, policy: Policy = "band"
) -> tuple[float, Params]:
    x = features(S, mkt)
    n, P = x.shape[:2]
    out, zs, s = nn.forward(params, x.reshape(n * P, -1))
    out = out.reshape(n, P, -1)
    d = bs_delta(S, mkt)
    if policy == "delta":
        delta = d + out[..., 0]
    else:
        lo, hi = d - nn.softplus(out[..., 0]), d + nn.softplus(out[..., 1])
        delta = clamp_path(lo, hi)
    X, _ = pnl(S, delta, mkt)
    loss = entropic(X, lam)

    w = np.exp(-lam * X - logsumexp(-lam * X))
    X_bar = -w
    sgn = np.sign(np.diff(delta, axis=0, prepend=0.0))
    cost_bar = mkt.cost * S[:-1] * sgn * X_bar
    d_bar = np.diff(S, axis=0) * X_bar - cost_bar
    d_bar[:-1] += cost_bar[1:]

    out_bar = np.zeros_like(out)
    if policy == "delta":
        out_bar[..., 0] = d_bar
    else:
        prev = np.vstack([np.zeros((1, P)), delta[:-1]])
        carry = np.zeros(P)
        for k in reversed(range(n)):
            g = d_bar[k] + carry
            at_lo = prev[k] < lo[k]
            at_hi = prev[k] > hi[k]
            out_bar[k, :, 0] = -g * at_lo * nn.sigmoid(out[k, :, 0])
            out_bar[k, :, 1] = g * at_hi * nn.sigmoid(out[k, :, 1])
            carry = g * ~(at_lo | at_hi)
    grads = nn.vjp(params, zs, s, out_bar.reshape(n * P, -1))
    return loss, grads


def init(policy: Policy, hidden: Sequence[int] = (32, 32, 32), seed: Seed = None) -> Params:
    params = nn.init([2, *hidden, 2 if policy == "band" else 1], seed)
    W, b = params[-1]
    params[-1] = (0.1 * W, np.full_like(b, -2.0) if policy == "band" else b)
    return params


def train(
    mkt: Market,
    lam: float,
    policy: Policy = "band",
    hidden: Sequence[int] = (32, 32, 32),
    n_iter: int = 800,
    batch: int = 2048,
    lr: float = 3e-3,
    seed: Seed = None,
) -> Hedger:
    rng = np.random.default_rng(seed)
    params = init(policy, hidden, rng)
    opt = nn.Adam(params)
    history = np.empty(n_iter)
    for i in range(n_iter):
        S = paths(mkt, batch, rng)
        history[i], g = loss_grad(params, S, mkt, lam, policy)
        params = opt.step(params, g, lr * 0.5 * (1.0 + np.cos(np.pi * i / n_iter)))
    return Hedger(params, policy, history)


def stats(S: np.ndarray, delta: np.ndarray, mkt: Market, lam: float) -> Stats:
    X, cost = pnl(S, delta, mkt)
    tail = np.sort(X)[: max(1, len(X) // 20)]
    turnover = np.abs(np.diff(delta, axis=0, prepend=0.0)).sum(axis=0)
    return Stats(
        entropic(X, lam),
        float(X.mean()),
        float(X.std()),
        float(-tail.mean()),
        float(cost.mean()),
        float(turnover.mean()),
    )
