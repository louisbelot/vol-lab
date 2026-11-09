from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from vollab.mc import Seed

Params = list[tuple[np.ndarray, np.ndarray]]


def softplus(a: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, a)


def sigmoid(a: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * a))


def init(sizes: Sequence[int], seed: Seed = None) -> Params:
    rng = np.random.default_rng(seed)
    return [
        (rng.standard_normal((n_in, n_out)) / np.sqrt(n_in), np.zeros(n_out))
        for n_in, n_out in zip(sizes[:-1], sizes[1:], strict=True)
    ]


def _activate(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    e = np.exp(-np.abs(a))
    return np.maximum(a, 0.0) + np.log1p(e), np.where(a >= 0.0, 1.0, e) / (1.0 + e)


def forward(params: Params, x: np.ndarray) -> tuple[np.ndarray, list, list]:
    zs, s = [x], []
    for W, b in params[:-1]:
        z, sl = _activate(zs[-1] @ W + b)
        zs.append(z)
        s.append(sl)
    W, b = params[-1]
    return zs[-1] @ W + b, zs, s


def vjp(params: Params, zs: list, s: list, out_bar: np.ndarray) -> Params:
    grads = []
    a_bar = out_bar
    for j in reversed(range(len(params))):
        W = params[j][0]
        grads.append((zs[j].T @ a_bar, a_bar.sum(axis=0)))
        if j:
            a_bar = (a_bar @ W.T) * s[j - 1]
    return grads[::-1]


class Adam:
    def __init__(self, params: Params, b1: float = 0.9, b2: float = 0.999, eps: float = 1e-8):
        self.b1, self.b2, self.eps, self.k = b1, b2, eps, 0
        self.m = [np.zeros_like(p) for pair in params for p in pair]
        self.v = [np.zeros_like(p) for pair in params for p in pair]

    def step(self, params: Params, grads: Params, lr: float) -> Params:
        self.k += 1
        c1, c2 = 1.0 - self.b1**self.k, 1.0 - self.b2**self.k
        flat = [p for pair in params for p in pair]
        out = []
        for i, (p, g) in enumerate(zip(flat, (g for pair in grads for g in pair), strict=True)):
            self.m[i] = self.b1 * self.m[i] + (1.0 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1.0 - self.b2) * g * g
            out.append(p - lr * (self.m[i] / c1) / (np.sqrt(self.v[i] / c2) + self.eps))
        return list(zip(out[::2], out[1::2], strict=True))
