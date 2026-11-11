from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from typing import NamedTuple

import numpy as np

from vollab import bs, dividends, fourier
from vollab.bs import Kind, payoff_sign
from vollab.dividends import Dividends
from vollab.heston import Heston
from vollab.heston_mc import _qe_step
from vollab.mc import MCResult, Seed, estimate


@dataclass(frozen=True)
class GBM:
    r: float
    sigma: float
    q: float = 0.0

    def initial(self, S0: float, n: int) -> np.ndarray:
        return np.full((1, n), np.log(S0))

    def step(self, state: np.ndarray, dt: float, rng: np.random.Generator) -> np.ndarray:
        z = rng.standard_normal(state.shape[1])
        drift = (self.r - self.q - 0.5 * self.sigma**2) * dt
        return state + drift + self.sigma * np.sqrt(dt) * z

    def basis(self, state: np.ndarray, K: float) -> np.ndarray:
        m = np.exp(state[0]) / K
        return np.stack([np.ones_like(m), m, m * m, m**3], axis=1)

    def european(self, state: np.ndarray, K: float, tau: float, kind: Kind) -> np.ndarray:
        S = np.exp(state[0])
        if tau == 0.0:
            return np.maximum(payoff_sign(kind) * (S - K), 0.0)
        return bs.price(S, K, tau, self.r, self.sigma, self.q, kind)


@dataclass(frozen=True)
class HestonQE:
    h: Heston
    r: float
    q: float = 0.0
    psi_c: float = 1.5
    N: int = 128
    chunk: int = 8192
    v_floor: float = 1e-4

    def initial(self, S0: float, n: int) -> np.ndarray:
        return np.vstack([np.full(n, np.log(S0)), np.full(n, self.h.v0)])

    def step(self, state: np.ndarray, dt: float, rng: np.random.Generator) -> np.ndarray:
        n = state.shape[1]
        u, z = rng.random(n), rng.standard_normal(n)
        x, v = _qe_step(self.h, state[0], state[1], dt, u, z, self.psi_c, True)
        return np.vstack([x + (self.r - self.q) * dt, v])

    def basis(self, state: np.ndarray, K: float) -> np.ndarray:
        m, v = np.exp(state[0]) / K, state[1]
        return np.stack([np.ones_like(m), m, m * m, m**3, v, v * v, m * v], axis=1)

    def _interval(self, v: float, tau: float) -> tuple[float, float]:
        h = replace(self.h, v0=v)
        c1, c2 = h.cumulants(tau)
        return fourier.cos_interval(c1, c2, fourier.fourth_cumulant(partial(h.cf, T=tau)))

    def european(self, state: np.ndarray, K: float, tau: float, kind: Kind) -> np.ndarray:
        w = payoff_sign(kind)
        S, v = np.exp(state[0]), state[1]
        if tau == 0.0:
            return np.maximum(w * (S - K), 0.0)
        F, D = S * np.exp((self.r - self.q) * tau), np.exp(-self.r * tau)
        band = np.floor(np.log2(np.maximum(v, self.v_floor) / self.v_floor))
        put = np.empty_like(S)
        for k in np.unique(band):
            idx = np.flatnonzero(band == k)
            for s in range(0, idx.size, self.chunk):
                sl = idx[s : s + self.chunk]
                put[sl] = D * self._put(F[sl], v[sl], K, tau)
        return put if w < 0 else put + D * (F - K)

    def _put(self, F: np.ndarray, v: np.ndarray, K: float, tau: float) -> np.ndarray:
        lo, hi = self._interval(v.min(), tau), self._interval(v.max(), tau)
        a, b = min(lo[0], hi[0]), max(lo[1], hi[1])
        u = np.arange(self.N) * np.pi / (b - a)
        C, Dv = self.h.cd(u, tau)
        terms = np.exp(C - 1j * u * a + np.multiply.outer(v, Dv)).real
        terms[:, 0] *= 0.5
        return np.einsum("ij,ij->i", fourier.put_coefficients(u, a, b, F, K), terms)


_EPS = 1e-9


@dataclass(frozen=True)
class DividendGBM:
    r: float
    sigma: float
    divs: Dividends
    q: float = 0.0
    n_quad: int = 32

    def initial(self, S0: float, n: int) -> np.ndarray:
        return np.vstack([np.full(n, np.log(S0)), np.zeros(n)])

    def _pay(self, x: np.ndarray, due: np.ndarray) -> np.ndarray:
        D = self.divs.D[due].sum()
        if D == 0.0:
            return x
        return np.log(np.maximum(np.exp(x) - D, 1e-300))

    def step(self, state: np.ndarray, dt: float, rng: np.random.Generator) -> np.ndarray:
        t = state[1, 0]
        due = (self.divs.t > t - _EPS) & (self.divs.t < t + dt - _EPS)
        x = self._pay(state[0], due)
        z = rng.standard_normal(state.shape[1])
        x = x + (self.r - self.q - 0.5 * self.sigma**2) * dt + self.sigma * np.sqrt(dt) * z
        return np.vstack([x, state[1] + dt])

    def basis(self, state: np.ndarray, K: float) -> np.ndarray:
        m = np.exp(state[0]) / K
        return np.stack([np.ones_like(m), m, m * m, m**3], axis=1)

    def european(self, state: np.ndarray, K: float, tau: float, kind: Kind) -> np.ndarray:
        t = state[1, 0]
        S = np.exp(self._pay(state[0], np.abs(self.divs.t - t) < _EPS))
        if tau <= _EPS:
            return np.maximum(payoff_sign(kind) * (S - K), 0.0)
        later = self.divs.t > t + _EPS
        rest = Dividends(self.divs.t[later] - t, self.divs.D[later])
        return dividends.european(S, K, tau, self.r, self.sigma, rest, self.q, kind, self.n_quad)


Model = GBM | HestonQE | DividendGBM


@dataclass(frozen=True)
class Policy:
    model: Model
    S0: float
    K: float
    T: float
    kind: Kind
    coef: np.ndarray

    @property
    def n_dates(self) -> int:
        return len(self.coef) - 1

    @property
    def dt(self) -> float:
        return self.T / self.n_dates

    def discount(self, i: int) -> float:
        return np.exp(-self.model.r * i * self.dt)

    def payoff(self, i: int, state: np.ndarray) -> np.ndarray:
        S = np.exp(state[0])
        return self.discount(i) * np.maximum(payoff_sign(self.kind) * (S - self.K), 0.0)

    def stop(self, i: int, state: np.ndarray, h: np.ndarray) -> np.ndarray:
        ex = h > 0.0
        if i == self.n_dates:
            return ex
        itm = np.flatnonzero(ex)
        ex[itm] = h[itm] >= self.model.basis(state[:, itm], self.K) @ self.coef[i]
        return ex

    def european(self, i: int, state: np.ndarray) -> np.ndarray:
        tau = (self.n_dates - i) * self.dt
        return self.discount(i) * self.model.european(state, self.K, tau, self.kind)


class Bounds(NamedTuple):
    lower: MCResult
    gap: MCResult

    @property
    def upper(self) -> float:
        return self.lower.price + self.gap.price

    def interval(self, z: float = 1.96) -> tuple[float, float]:
        se_up = np.hypot(self.lower.stderr, self.gap.stderr)
        return self.lower.price - z * self.lower.stderr, self.upper + z * se_up


def fit(
    model: Model,
    S0: float,
    K: float,
    T: float,
    n_dates: int = 50,
    kind: Kind = "put",
    n_paths: int = 100_000,
    seed: Seed = None,
) -> Policy:
    rng = np.random.default_rng(seed)
    states = [model.initial(S0, n_paths)]
    for _ in range(n_dates):
        states.append(model.step(states[-1], T / n_dates, rng))

    p = model.basis(states[0][:, :1], K).shape[1]
    policy = Policy(model, S0, K, T, kind, np.full((n_dates + 1, p), np.nan))
    cash = policy.payoff(n_dates, states[-1])
    for i in range(n_dates - 1, 0, -1):
        h = policy.payoff(i, states[i])
        itm = np.flatnonzero(h > 0.0)
        if itm.size <= p:
            continue
        X = model.basis(states[i][:, itm], K)
        policy.coef[i] = np.linalg.lstsq(X, cash[itm], rcond=None)[0]
        ex = itm[h[itm] >= X @ policy.coef[i]]
        cash[ex] = h[ex]
    return policy


def follow(
    policy: Policy, state: np.ndarray, i0: int, rng: np.random.Generator, control: bool = False
) -> tuple[np.ndarray, np.ndarray | None]:
    n = state.shape[1]
    y = np.zeros(n)
    x = np.zeros(n) if control else None
    alive = np.arange(n)
    for i in range(i0 + 1, policy.n_dates + 1):
        state = policy.model.step(state, policy.dt, rng)
        h = policy.payoff(i, state)
        ex = policy.stop(i, state, h)
        hit = alive[ex]
        y[hit] = h[ex]
        if control and hit.size:
            x[hit] = policy.european(i, state[:, ex])
        alive, state = alive[~ex], state[:, ~ex]
        if not alive.size:
            break
    return y, x


def lower(
    policy: Policy, n_paths: int = 100_000, seed: Seed = None, control: bool = False
) -> MCResult:
    rng = np.random.default_rng(seed)
    start = policy.model.initial(policy.S0, n_paths)
    y, x = follow(policy, start, 0, rng, control)
    if control:
        return estimate(y, x, float(policy.european(0, start[:, :1])[0]))
    return estimate(y)


def continuation(
    policy: Policy,
    state: np.ndarray,
    i: int,
    n_inner: int,
    rng: np.random.Generator,
    control: bool = False,
) -> np.ndarray:
    k = state.shape[1]
    if not k:
        return np.zeros(0)
    y, x = follow(policy, np.repeat(state, n_inner, axis=1), i, rng, control)
    Q = y.reshape(k, n_inner).mean(axis=1)
    if control:
        Q += policy.european(i, state) - x.reshape(k, n_inner).mean(axis=1)
    return Q


def gap(
    policy: Policy,
    n_outer: int = 1000,
    n_inner: int = 500,
    seed: Seed = None,
    control: bool = False,
) -> MCResult:
    rng = np.random.default_rng(seed)
    state = policy.model.initial(policy.S0, n_outer)
    D = np.zeros(n_outer)
    best = np.zeros(n_outer)
    for i in range(1, policy.n_dates):
        state = policy.model.step(state, policy.dt, rng)
        h = policy.payoff(i, state)
        ex = policy.stop(i, state, h)
        itm = np.flatnonzero(h > 0.0)
        Q = continuation(policy, state[:, itm], i, n_inner, rng, control)
        L = np.where(ex[itm], h[itm], Q)
        best[itm] = np.maximum(best[itm], h[itm] - L + D[itm])
        stopped = itm[ex[itm]]
        D[stopped] += Q[ex[itm]] - h[stopped]
    return estimate(np.maximum(best, D))


def price(
    model: Model,
    S0: float,
    K: float,
    T: float,
    n_dates: int = 50,
    kind: Kind = "put",
    n_fit: int = 100_000,
    n_paths: int = 100_000,
    n_outer: int = 1000,
    n_inner: int = 500,
    control: bool = True,
    seed: Seed = None,
) -> Bounds:
    fit_rng, low_rng, gap_rng = np.random.default_rng(seed).spawn(3)
    policy = fit(model, S0, K, T, n_dates, kind, n_fit, fit_rng)
    return Bounds(
        lower(policy, n_paths, low_rng, control),
        gap(policy, n_outer, n_inner, gap_rng, control),
    )
