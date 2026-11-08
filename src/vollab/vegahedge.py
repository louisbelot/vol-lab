from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal, NamedTuple

import numpy as np

from vollab import bs
from vollab.bs import Kind, payoff_sign
from vollab.heston import Heston, state_greeks
from vollab.iv import implied_vol
from vollab.sabr import SABR
from vollab.vannavolga import hedge_ratios

Strategy = Literal["bs_delta", "model_delta", "mv_delta", "bs_vega", "model_vega", "vanna_volga"]
N_HEDGES = {
    "bs_delta": 0,
    "model_delta": 0,
    "mv_delta": 0,
    "bs_vega": 1,
    "model_vega": 1,
    "vanna_volga": 3,
}


@dataclass(frozen=True)
class Option:
    K: float
    T: float
    kind: Kind = "call"


class Marks(NamedTuple):
    price: np.ndarray
    delta: np.ndarray
    dv: np.ndarray
    iv: np.ndarray


class Book(NamedTuple):
    S: np.ndarray
    v: np.ndarray
    t: np.ndarray
    options: tuple[Option, ...]
    marks: tuple[Marks, ...]


def mark(
    h: Heston, S: np.ndarray, v: np.ndarray, t: np.ndarray, opt: Option, N: int = 1024
) -> Marks:
    w = payoff_sign(opt.kind)
    out = np.zeros((4,) + S.shape)
    last = np.full(S.shape[1], np.sqrt(h.v0))
    for i, ti in enumerate(t):
        tau = opt.T - ti
        if tau <= 0.0:
            out[0, i] = np.maximum(w * (S[i] - opt.K), 0.0)
            out[1, i] = w * (w * (S[i] - opt.K) > 0)
            out[3, i] = np.nan
            continue
        for part in np.array_split(np.arange(S.shape[1]), max(1, S.shape[1] // 1000)):
            g = state_greeks(h, S[i, part], v[i, part], opt.K, tau, opt.kind, N=N)
            out[:3, i, part] = g
        iv = implied_vol(out[0, i], S[i], opt.K, tau, 0.0, kind=opt.kind)
        out[3, i] = last = np.where(np.isfinite(iv), iv, last)
    return Marks(*out)


def book(
    h: Heston,
    S: np.ndarray,
    v: np.ndarray,
    t: np.ndarray,
    options: Sequence[Option],
    N: int = 1024,
) -> Book:
    return Book(S, v, t, tuple(options), tuple(mark(h, S, v, t, o, N) for o in options))


def sabr_mark(
    p: SABR, F: np.ndarray, alpha: np.ndarray, t: np.ndarray, opt: Option, eps: float = 1e-4
) -> Marks:
    w = payoff_sign(opt.kind)
    tau = np.broadcast_to((opt.T - t)[:, None], F.shape)
    live = tau > 0.0
    Fl, al, tl = F[live], alpha[live], tau[live]

    def value(Fx, ax):
        vol = replace(p, alpha=ax).vol(Fx, opt.K, tl)
        return bs.price(Fx, opt.K, tl, 0.0, vol, kind=opt.kind), vol

    out = np.full((4,) + F.shape, np.nan)
    out[0, live], out[3, live] = value(Fl, al)
    dF, da = eps * Fl, eps * al
    out[1, live] = (value(Fl + dF, al)[0] - value(Fl - dF, al)[0]) / (2.0 * dF)
    out[2, live] = (value(Fl, al + da)[0] - value(Fl, al - da)[0]) / (2.0 * da)
    out[0, ~live] = np.maximum(w * (F[~live] - opt.K), 0.0)
    out[1, ~live] = w * (w * (F[~live] - opt.K) > 0)
    out[2, ~live] = 0.0
    return Marks(*out)


def sabr_book(
    p: SABR, F: np.ndarray, alpha: np.ndarray, t: np.ndarray, options: Sequence[Option]
) -> Book:
    return Book(F, alpha, t, tuple(options), tuple(sabr_mark(p, F, alpha, t, o) for o in options))


def thin(b: Book, every: int) -> Book:
    if (len(b.t) - 1) % every:
        raise ValueError(f"{len(b.t) - 1} steps do not split into blocks of {every}")
    return Book(
        b.S[::every],
        b.v[::every],
        b.t[::every],
        b.options,
        tuple(Marks(*(a[::every] for a in m)) for m in b.marks),
    )


def pnl(
    b: Book,
    strategy: Strategy,
    hedges: Sequence[int] = (),
    side: float = -1.0,
    rho_xi: float = 0.0,
) -> np.ndarray:
    if N_HEDGES[strategy] != len(hedges):
        raise ValueError(f"{strategy} needs {N_HEDGES[strategy]} hedge options, got {len(hedges)}")
    target = b.options[0]
    if any(b.options[j].T < target.T for j in hedges):
        raise ValueError("hedge options must not expire before the target")

    S = b.S[:-1]
    m = [b.marks[0]] + [b.marks[j] for j in hedges]
    opts = [target] + [b.options[j] for j in hedges]

    def black(o, mk):
        tau = (o.T - b.t[:-1])[:, None]
        return bs.greeks(S, o.K, tau, 0.0, mk.iv[:-1], kind=o.kind)

    if strategy in ("bs_delta", "bs_vega", "vanna_volga"):
        g = [black(o, mk) for o, mk in zip(opts, m, strict=True)]
        delta = [gi.delta for gi in g]
    else:
        delta = [mk.delta[:-1] for mk in m]

    x = np.zeros((0,) + S.shape)
    if strategy == "mv_delta":
        delta[0] = delta[0] + rho_xi * m[0].dv[:-1] / S
    elif strategy == "model_vega":
        x = -side * (m[0].dv[:-1] / m[1].dv[:-1])[None]
    elif strategy == "bs_vega":
        x = -side * (g[0].vega / g[1].vega)[None]
    elif strategy == "vanna_volga":
        x = -side * np.moveaxis(hedge_ratios(g[0], g[1:]), -1, 0)

    shares = -(side * delta[0] + sum(xj * dj for xj, dj in zip(x, delta[1:], strict=True)))
    gains = side * np.diff(m[0].price, axis=0) + shares * np.diff(b.S, axis=0)
    for xj, mj in zip(x, m[1:], strict=True):
        gains += xj * np.diff(mj.price, axis=0)
    return gains.sum(axis=0)
