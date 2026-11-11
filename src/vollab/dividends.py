from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy.interpolate import CubicSpline

from vollab import bs
from vollab.bs import Kind, payoff_sign


class Dividends(NamedTuple):
    t: np.ndarray
    D: np.ndarray

    @classmethod
    def of(cls, t: ArrayLike = (), D: ArrayLike = ()) -> Dividends:
        t, D = np.atleast_1d(np.asarray(t, dtype=float)), np.atleast_1d(np.asarray(D, dtype=float))
        t, D = np.broadcast_arrays(t, D)
        order = np.argsort(t, kind="stable")
        return cls(t[order], D[order])

    def before(self, T: float) -> Dividends:
        keep = (self.t > 0.0) & (self.t < T)
        return Dividends(self.t[keep], self.D[keep])

    def pv(self, T: float, r: float, q: float = 0.0) -> float:
        d = self.before(T)
        return float(np.sum(d.D * np.exp(-(r - q) * d.t)))


def forward(S: float, T: float, r: float, divs: Dividends, q: float = 0.0) -> float:
    return (S - divs.pv(T, r, q)) * np.exp((r - q) * T)


def escrowed(
    S: float,
    K: ArrayLike,
    T: float,
    r: float,
    sigma: ArrayLike,
    divs: Dividends,
    q: float = 0.0,
    kind: Kind = "call",
) -> np.ndarray:
    return bs.price(S - divs.pv(T, r, q), K, T, r, sigma, q, kind)


def bos_vandermark(
    S: float,
    K: ArrayLike,
    T: float,
    r: float,
    sigma: ArrayLike,
    divs: Dividends,
    q: float = 0.0,
    kind: Kind = "call",
) -> np.ndarray:
    d = divs.before(T)
    pv = d.D * np.exp(-(r - q) * d.t)
    near = np.sum(pv * (T - d.t) / T)
    far = np.sum(pv * d.t / T)
    return bs.price(S - near, K + far * np.exp((r - q) * T), T, r, sigma, q, kind)


def european(
    S: ArrayLike,
    K: ArrayLike,
    T: float,
    r: float,
    sigma: float,
    divs: Dividends,
    q: float = 0.0,
    kind: Kind = "call",
    n: int = 96,
) -> np.ndarray:
    S, K = np.asarray(S, dtype=float), np.asarray(K, dtype=float)
    k_flat = K.reshape(-1)
    d = divs.before(T)
    z, wts = np.polynomial.hermite_e.hermegauss(n)
    wts = wts / wts.sum()
    times = np.r_[0.0, d.t]

    def value(x, k):
        tau = T - times[k]
        if k == len(d.t):
            x = np.maximum(x, 1e-300)
            return bs.price(x[..., None], k_flat, tau, r, sigma, q, kind)
        dt = times[k + 1] - times[k]
        grow = np.exp((r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z)
        after = np.maximum(x[..., None] * grow - d.D[k], 0.0)
        return np.exp(-r * dt) * np.einsum("...ij,i->...j", value(after, k + 1), wts)

    return value(S, 0).reshape(S.shape + K.shape)


def terminal(
    S: float,
    T: float,
    r: float,
    sigma: float,
    divs: Dividends,
    q: float = 0.0,
    n_paths: int = 100_000,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    rng = np.random.default_rng() if rng is None else rng
    d = divs.before(T)
    times = np.r_[0.0, d.t, T]
    x = np.full(n_paths, float(S))
    for k in range(len(times) - 1):
        dt = times[k + 1] - times[k]
        z = rng.standard_normal(n_paths)
        x = x * np.exp((r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z)
        if k < len(d.t):
            x = np.maximum(x - d.D[k], 0.0)
    return x


_PAD = 12


def _grid(T: float, events: np.ndarray, n: int) -> np.ndarray:
    knots = np.unique(np.r_[0.0, events[(events > 0.0) & (events < T)], T])
    counts = np.maximum(np.rint(np.diff(knots) * n / T), 1).astype(int)
    pieces = [
        np.linspace(a, b, m, endpoint=False)
        for a, b, m in zip(knots[:-1], knots[1:], counts, strict=True)
    ]
    return np.concatenate(pieces + [[T]])


def price(
    S: float,
    K: ArrayLike,
    T: float,
    r: float,
    sigma: ArrayLike,
    divs: Dividends,
    q: float = 0.0,
    kind: Kind = "call",
    n: int = 400,
    american: bool = True,
    exercise: ArrayLike | None = None,
) -> np.ndarray:
    w = payoff_sign(kind)
    K, sigma = np.broadcast_arrays(np.asarray(K, dtype=float), np.asarray(sigma, dtype=float))
    shape = K.shape
    K, sigma = K.reshape(-1, 1), sigma.reshape(-1, 1)

    d = divs.before(T)
    bermudan = american and exercise is not None
    ex_times = np.asarray(exercise, dtype=float) if bermudan else np.array([])
    t = _grid(T, np.r_[d.t, ex_times], n)
    N = len(t) - 1
    steps = np.diff(t)
    h = sigma * np.sqrt(3.0 * T / n)

    ex = {}
    for x, D in zip(d.t, d.D, strict=True):
        i = int(np.argmin(np.abs(t - x)))
        ex[i] = ex.get(i, 0.0) + D
    if bermudan:
        can_exercise = np.zeros(N + 1, dtype=bool)
        inside = ex_times[(ex_times > 0.0) & (ex_times <= T)]
        can_exercise[np.abs(t[:, None] - inside).argmin(axis=0)] = True
    else:
        can_exercise = np.full(N + 1, american)

    def probs(dt):
        G = np.exp((r - q) * dt)
        s = (sigma**2 * dt + ((r - q - 0.5 * sigma**2) * dt) ** 2) / h**2
        up = (G - 1.0 + s * (1.0 - np.exp(-h))) / (np.exp(h) - np.exp(-h))
        disc = np.exp(-r * dt)
        return disc * up, disc * (1.0 - s), disc * (s - up)

    def pay(nodes):
        return w * (nodes - K)

    def at_zero(i):
        if kind == "call":
            return np.zeros(len(K))
        start = i + 1 if bermudan else i
        later = np.flatnonzero(can_exercise[start:])
        wait = t[start + later[0]] - t[i] if later.size else T - t[i]
        return K[:, 0] * np.exp(-r * wait)

    z = np.linspace(-8.0, 8.0, 161)
    wz = np.exp(-0.5 * z * z)
    wz /= wz.sum()

    def before_dividend(V, nodes, D, i):
        floor = at_zero(i)
        splines = [
            CubicSpline(np.r_[0.0, x], np.r_[f0, v])
            for x, f0, v in zip(nodes, floor, V, strict=True)
        ]
        dt = steps[i - 1]
        moves = np.exp((r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z)

        def expect(prev):
            out = np.empty_like(prev)
            for row, f in enumerate(splines):
                cum = np.minimum(prev[row][:, None] * moves[row], nodes[row, -1])
                g = f(np.maximum(cum - D, 0.0))
                if can_exercise[i]:
                    g = np.maximum(g, w * (cum - K[row]))
                out[row] = np.exp(-r * dt) * (g @ wz)
            return out

        return expect

    width = N - 1 + _PAD
    nodes = S * np.exp(h * np.arange(-width, width + 1))
    V = bs.price(nodes, K, steps[-1], r, sigma, q, kind)
    pending = None
    for i in range(N - 1, -1, -1):
        if i < N - 1:
            nodes = nodes[:, 1:-1]
            if pending:
                V = pending(nodes)
            else:
                pu, pm, pd = probs(steps[i])
                V = pu * V[:, 2:] + pm * V[:, 1:-1] + pd * V[:, :-2]
            pending = None
        if can_exercise[i] and not (bermudan and i in ex):
            V = np.maximum(V, pay(nodes))
        if i in ex:
            pending = before_dividend(V, nodes, ex[i], i)
    return V[:, _PAD].reshape(shape)
