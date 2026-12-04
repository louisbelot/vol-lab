from __future__ import annotations

from functools import cache
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from vollab import bs, core
from vollab.bs import Kind, payoff_sign
from vollab.core import Backend, use_cpp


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
    backend: Backend = "numpy",
    threads: int = 0,
) -> np.ndarray:
    w = payoff_sign(kind)
    K, sigma = np.broadcast_arrays(np.asarray(K, dtype=float), np.asarray(sigma, dtype=float))
    shape = K.shape
    bermudan = american and exercise is not None
    ex_times = np.atleast_1d(np.asarray(exercise, dtype=float)) if bermudan else np.array([])
    if use_cpp(backend):
        style = 2 if bermudan else int(american)
        out = core.dividend_lattice(
            S, T, r, q, w > 0, divs.t, divs.D, style, ex_times, n, K.ravel(), sigma.ravel(), threads
        )
        return out.reshape(shape)
    K, sigma = K.reshape(-1, 1), sigma.reshape(-1, 1)

    d = divs.before(T)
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


def implied_vol(
    target: ArrayLike,
    S: float,
    K: ArrayLike,
    T: float,
    r: float,
    divs: Dividends,
    q: float = 0.0,
    kind: Kind = "call",
    n: int = 200,
    lo: float = 0.005,
    hi: float = 4.0,
    tol: float = 1e-8,
    max_iter: int = 60,
    guess: ArrayLike | None = None,
    backend: Backend = "numpy",
) -> np.ndarray:
    target, K = np.broadcast_arrays(np.asarray(target, dtype=float), np.asarray(K, dtype=float))
    shape = target.shape
    target, K = target.ravel(), K.ravel()

    def f(sigma, m=slice(None)):
        return price(S, K[m], T, r, sigma, divs, q, kind, n, backend=backend) - target[m]

    if guess is None:
        a, b = np.full(len(K), lo), np.full(len(K), hi)
        fa, fb = f(a), f(b)
    else:
        a, b, fa, fb = _newton_bracket(f, guess, S - divs.pv(T, r, q), K, T, r, q, lo, hi)
    ok = fa * fb <= 0.0
    a, b, fa, fb = a[ok], b[ok], fa[ok], fb[ok]
    target, K = target[ok], K[ok]
    for _ in range(max_iter):
        if not len(b) or np.max(np.abs(fb)) <= tol:
            break
        c = b - fb * (b - a) / (fb - fa)
        fc = f(c)
        flip = fc * fb < 0.0
        a, fa = np.where(flip, b, a), np.where(flip, fb, 0.5 * fa)
        b, fb = c, fc
    out = np.full(len(ok), np.nan)
    out[ok] = b
    return out.reshape(shape)


def _newton_bracket(f, guess, spot, K, T, r, q, lo, hi):
    a = np.clip(np.broadcast_to(np.asarray(guess, dtype=float), K.shape), lo, hi)
    fa = f(a)
    d1, _ = bs.d1_d2(spot, K, T, r, a, q)
    vega = np.maximum(spot * np.exp(-q * T) * bs.norm_pdf(d1) * np.sqrt(T), 1e-12)
    step = np.maximum(1.2 * np.abs(fa) / vega, 1e-6)
    b = np.clip(a + np.where(fa > 0.0, -step, step), lo, hi)
    fb = f(b)
    miss = fa * fb > 0.0
    if miss.any():
        b[miss] = np.where(fa[miss] > 0.0, lo, hi)
        fb[miss] = f(b[miss], miss)
    return a, b, fa, fb


def near_forward(call: np.ndarray, put: np.ndarray, m: int = 6) -> np.ndarray:
    return np.sort(np.argsort(np.abs(np.asarray(call) - np.asarray(put)))[:m])


def _vol_gap(S, K, call, put, T, r, n, weights, backend):
    last = {}

    def gap(divs: Dividends, q: float) -> float:
        vols = []
        for kind, quote in (("call", call), ("put", put)):
            s = implied_vol(
                quote, S, K, T, r, divs, q, kind, n, guess=last.get(kind), backend=backend
            )
            if np.isfinite(s).all():
                last[kind] = s
            vols.append(s)
        diff = vols[0] - vols[1]
        ok = np.isfinite(diff)
        if not ok.any():
            return np.nan
        return float(np.average(diff[ok], weights=weights[ok]))

    return gap


def _root(g, a: float, b: float, step: float, xtol: float) -> float:
    g = cache(g)
    ga, gb = g(a), g(b)
    for _ in range(16):
        if np.isnan(ga) and np.isnan(gb):
            raise ValueError("no strike has both a call and a put implied vol")
        if np.isnan(ga):
            a = 0.5 * (a + b)
            ga = g(a)
            continue
        if np.isnan(gb):
            b = 0.5 * (a + b)
            gb = g(b)
            continue
        if ga <= 0.0 <= gb:
            return brentq(g, a, b, xtol=xtol)
        if ga > 0.0:
            a, ga = a - step, g(a - step)
        else:
            b, gb = b + step, g(b + step)
        step *= 2.0
    raise ValueError("call and put vols do not cross inside the search range")


def _inputs(K, call, put, weights):
    K, call, put = (np.asarray(a, dtype=float) for a in (K, call, put))
    weights = np.ones_like(K) if weights is None else np.asarray(weights, dtype=float)
    return K, call, put, weights


def implied_borrow(
    S: float,
    K: ArrayLike,
    call: ArrayLike,
    put: ArrayLike,
    T: float,
    r: float,
    divs: Dividends,
    n: int = 200,
    weights: ArrayLike | None = None,
    backend: Backend = "numpy",
    q0: float = 0.0,
    width: float = 0.05,
) -> float:
    K, call, put, weights = _inputs(K, call, put, weights)
    gap = _vol_gap(S, K, call, put, T, r, n, weights, backend)
    return _root(lambda q: gap(divs, q), q0 - width, q0 + width, 2.0 * width, 1e-7)


def implied_dividend(
    S: float,
    K: ArrayLike,
    call: ArrayLike,
    put: ArrayLike,
    T: float,
    r: float,
    divs: Dividends,
    q: float = 0.0,
    n: int = 200,
    weights: ArrayLike | None = None,
    backend: Backend = "numpy",
) -> float:
    K, call, put, weights = _inputs(K, call, put, weights)
    d = divs.before(T)
    if not len(d.t):
        raise ValueError("no dividend before expiry to scale")
    gap = _vol_gap(S, K, call, put, T, r, n, weights, backend)
    return _root(lambda scale: gap(Dividends(d.t, scale * d.D), q), 0.5, 1.5, 0.5, 1e-7)


def european_equivalent(
    quote: ArrayLike,
    S: float,
    K: ArrayLike,
    T: float,
    r: float,
    divs: Dividends,
    q: float = 0.0,
    kind: Kind = "call",
    n: int = 200,
    backend: Backend = "numpy",
) -> np.ndarray:
    quote, K = np.broadcast_arrays(np.asarray(quote, dtype=float), np.asarray(K, dtype=float))
    sigma = implied_vol(quote, S, K, T, r, divs, q, kind, n, backend=backend)
    ok = np.isfinite(sigma)
    out = np.full(quote.shape, np.nan)
    if ok.any():
        amer = price(S, K[ok], T, r, sigma[ok], divs, q, kind, n, backend=backend)
        euro = price(S, K[ok], T, r, sigma[ok], divs, q, kind, n, american=False, backend=backend)
        out[ok] = quote[ok] - (amer - euro)
    return out


def implied_carry(F: float, S: float, T: float, r: float, divs: Dividends) -> float:
    return brentq(lambda q: forward(S, T, r, divs, q) - F, -2.0, 2.0, xtol=1e-14)
