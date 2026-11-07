from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.linalg import solve_banded
from scipy.special import ndtr, zeta

from vollab import bs, core
from vollab.bs import Kind, payoff_sign
from vollab.core import Backend
from vollab.mc import MCResult, Seed, estimate
from vollab.pde import PDEResult, cell_average_payoff

Barrier = Literal["down-out", "down-in", "up-out", "up-in"]

BETA = -float(zeta(0.5)) / np.sqrt(2.0 * np.pi)

_TERMS = {
    ("down-in", "call", True): (0, 0, 1, 0),
    ("down-in", "call", False): (1, -1, 0, 1),
    ("down-in", "put", True): (0, 1, -1, 1),
    ("down-in", "put", False): (1, 0, 0, 0),
    ("up-in", "call", True): (1, 0, 0, 0),
    ("up-in", "call", False): (0, 1, -1, 1),
    ("up-in", "put", True): (1, -1, 0, 1),
    ("up-in", "put", False): (0, 0, 1, 0),
    ("down-out", "call", True): (1, 0, -1, 0),
    ("down-out", "call", False): (0, 1, 0, -1),
    ("down-out", "put", True): (1, -1, 1, -1),
    ("down-out", "put", False): (0, 0, 0, 0),
    ("up-out", "call", True): (0, 0, 0, 0),
    ("up-out", "call", False): (1, -1, 1, -1),
    ("up-out", "put", True): (0, 1, 0, -1),
    ("up-out", "put", False): (1, 0, -1, 0),
}


def _parse(barrier: Barrier) -> tuple[bool, bool]:
    if barrier not in ("down-out", "down-in", "up-out", "up-in"):
        raise ValueError(f"unknown barrier {barrier!r}")
    return barrier.startswith("down"), barrier.endswith("out")


def breached(S: float, H: float, barrier: Barrier) -> bool:
    down, _ = _parse(barrier)
    return S <= H if down else S >= H


def price(
    S: float,
    K: float,
    H: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    kind: Kind = "call",
    barrier: Barrier = "down-out",
    rebate: float = 0.0,
) -> float:
    phi = payoff_sign(kind)
    down, out = _parse(barrier)
    if breached(S, H, barrier):
        return rebate if out else float(bs.price(S, K, T, r, sigma, q, kind))
    eta = 1.0 if down else -1.0
    vol = sigma * np.sqrt(T)
    mu = (r - q - 0.5 * sigma**2) / sigma**2
    lam2 = mu * mu + 2.0 * r / sigma**2
    if lam2 < 0.0:
        raise ValueError("closed form needs mu^2 + 2r/sigma^2 >= 0")
    lam = np.sqrt(lam2)
    fs, fk = S * np.exp(-q * T), K * np.exp(-r * T)
    hs = H / S
    pa, pb = hs ** (2.0 * (mu + 1.0)), hs ** (2.0 * mu)

    def leg(x):
        return phi * (fs * ndtr(phi * x) - fk * ndtr(phi * (x - vol)))

    def image(y):
        return phi * (fs * pa * ndtr(eta * y) - fk * pb * ndtr(eta * (y - vol)))

    x1 = np.log(S / K) / vol + (1.0 + mu) * vol
    x2 = np.log(S / H) / vol + (1.0 + mu) * vol
    y1 = np.log(H * H / (S * K)) / vol + (1.0 + mu) * vol
    y2 = np.log(H / S) / vol + (1.0 + mu) * vol
    z = np.log(H / S) / vol + lam * vol

    a, b, c, d = _TERMS[(barrier, kind, K >= H)]
    v = a * leg(x1) + b * leg(x2) + c * image(y1) + d * image(y2)
    if out:
        v += rebate * (
            hs ** (mu + lam) * ndtr(eta * z) + hs ** (mu - lam) * ndtr(eta * (z - 2.0 * lam * vol))
        )
    else:
        v += rebate * np.exp(-r * T) * (ndtr(eta * (x2 - vol)) - pb * ndtr(eta * (y2 - vol)))
    return float(v)


def bgk(H: float, sigma: float, dt: float, barrier: Barrier) -> float:
    down, _ = _parse(barrier)
    return H * np.exp((-BETA if down else BETA) * sigma * np.sqrt(dt))


def discrete(
    S: float,
    K: float,
    H: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    kind: Kind = "call",
    barrier: Barrier = "down-out",
    rebate: float = 0.0,
    n_mon: int = 252,
) -> float:
    Hs = bgk(H, sigma, T / n_mon, barrier)
    return price(S, K, Hs, T, r, sigma, q, kind, barrier, rebate)


def paths(
    S: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    H: float,
    down: bool,
    n_steps: int,
    n_paths: int,
    bridge: bool = False,
    antithetic: bool = False,
    seed: Seed = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = n_paths // 2 if antithetic else n_paths
    dt = T / n_steps
    drift = (r - q - 0.5 * sigma**2) * dt
    vol = sigma * np.sqrt(dt)
    e = 1.0 if down else -1.0
    h = np.log(H)

    signs = (1.0, -1.0) if antithetic else (1.0,)
    sign = np.array(signs)[:, None]
    x = np.full((len(signs), n), np.log(S))
    alive = np.ones_like(x)
    hit = np.zeros_like(x)
    for i in range(1, n_steps + 1):
        xn = x + drift + vol * sign * rng.standard_normal(n)
        d1 = e * (xn - h)
        if bridge:
            d0 = e * (x - h)
            cross = np.exp(-2.0 * np.maximum(d0, 0.0) * np.maximum(d1, 0.0) / vol**2)
            p = np.where((d0 > 0.0) & (d1 > 0.0), cross, 1.0)
        else:
            p = (d1 <= 0.0).astype(float)
        survive = alive * (1.0 - p)
        hit += (alive - survive) * np.exp(-r * i * dt)
        alive, x = survive, xn
    return np.exp(x), alive, hit


def mc(
    S: float,
    K: float,
    H: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    kind: Kind = "call",
    barrier: Barrier = "down-out",
    rebate: float = 0.0,
    n_steps: int = 252,
    n_paths: int = 100_000,
    bridge: bool = False,
    antithetic: bool = False,
    control: bool = False,
    seed: Seed = None,
    backend: Backend = "numpy",
) -> MCResult:
    w = payoff_sign(kind)
    down, out = _parse(barrier)
    if breached(S, H, barrier):
        raise ValueError("spot is already through the barrier")
    sim = core.barrier_paths if core.use_cpp(backend) else paths
    ST, alive, hit = sim(S, T, r, q, sigma, H, down, n_steps, n_paths, bridge, antithetic, seed)
    disc = np.exp(-r * T)
    vanilla = disc * np.maximum(w * (ST - K), 0.0)
    if out:
        y = vanilla * alive + rebate * hit
    else:
        y = vanilla * (1.0 - alive) + rebate * disc * alive
    y = y.mean(axis=0)
    if not control:
        return estimate(y)
    return estimate(y, vanilla.mean(axis=0), float(bs.price(S, K, T, r, sigma, q, kind)))


def pde(
    S: float,
    K: float,
    H: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    kind: Kind = "call",
    barrier: Barrier = "down-out",
    rebate: float = 0.0,
    n_mon: int | None = None,
    nx: int = 400,
    nt: int = 400,
    n_sd: float = 6.0,
    rannacher: int = 4,
) -> PDEResult:
    w = payoff_sign(kind)
    down, out = _parse(barrier)
    if not out:
        raise ValueError("the PDE prices knock-outs, get knock-ins from in-out parity")
    if breached(S, H, barrier):
        raise ValueError("spot is already through the barrier")
    if rannacher % 2:
        raise ValueError("rannacher must be an even number of half steps")
    n_int = 1 if n_mon is None else n_mon
    if nt % n_int or nt // n_int < rannacher // 2:
        raise ValueError("nt must be a multiple of n_mon with room for the Rannacher steps")

    xs, xh = np.log(S), np.log(H)
    gap = abs(xs - xh)
    far = n_sd * sigma * np.sqrt(T) + abs(np.log(K / S))
    beyond = 0.0 if n_mon is None else n_sd * sigma * np.sqrt(T)
    j = max(1, round(nx * gap / (gap + far + beyond)))
    h = gap / j if n_mon is None else gap / (j + 0.5)
    n_far = int(np.ceil(far / h))
    n_near = j if n_mon is None else j + int(np.ceil(beyond / h))
    isp = n_near if down else n_far
    x = xs + h * np.arange(-isp, n_near + n_far - isp + 1)
    S_grid = np.exp(x)
    dead = S_grid <= H if down else S_grid >= H
    if n_mon is None:
        dead[0 if down else -1] = True

    alpha = 0.5 * sigma**2 / h**2
    beta = 0.5 * (r - q - 0.5 * sigma**2) / h
    lo, mid, up = alpha - beta, -2.0 * alpha - r, alpha + beta

    def safe_end(tau):
        if down:
            return S_grid[-1] * np.exp(-q * tau) - K * np.exp(-r * tau) if w > 0 else 0.0
        return 0.0 if w > 0 else K * np.exp(-r * tau) - S_grid[0] * np.exp(-q * tau)

    V = np.where(dead, rebate, cell_average_payoff(x, h, K, kind))
    m = len(x) - 2
    dt = T / nt
    per = nt // n_int
    tau = tau_mon = 0.0
    for interval in range(n_int):
        steps = [(1.0, 0.5 * dt)] * rannacher + [(0.5, dt)] * (per - rannacher // 2)
        for theta, k in steps:
            tau += k
            dead_end = rebate * np.exp(-r * (tau - tau_mon))
            v0, vn = (dead_end, safe_end(tau)) if down else (safe_end(tau), dead_end)
            if n_mon is None:
                v0, vn = (rebate, vn) if down else (v0, rebate)
            expl, impl = (1.0 - theta) * k, theta * k
            rhs = V[1:-1] + expl * (lo * V[:-2] + mid * V[1:-1] + up * V[2:])
            rhs[0] += impl * lo * v0
            rhs[-1] += impl * up * vn
            ab = np.vstack(
                [np.full(m, -impl * up), np.full(m, 1.0 - impl * mid), np.full(m, -impl * lo)]
            )
            ab[0, 0] = ab[2, -1] = 0.0
            V = np.concatenate(([v0], solve_banded((1, 1), ab, rhs), [vn]))
        if interval < n_int - 1:
            tau_mon = tau
            V = np.where(dead, rebate, V)

    Vx = (V[isp + 1] - V[isp - 1]) / (2.0 * h)
    Vxx = (V[isp + 1] - 2.0 * V[isp] + V[isp - 1]) / h**2
    return PDEResult(float(V[isp]), float(Vx / S), float((Vxx - Vx) / S**2))
