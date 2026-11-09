from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

from vollab import nn
from vollab.mc import Seed
from vollab.nn import Params

ONE_CYCLE = ((0.0, 1e-8), (0.2, 0.1), (0.6, 0.01), (0.9, 1e-6), (1.0, 1e-8))


class Model(NamedTuple):
    params: Params
    x_mean: np.ndarray
    x_std: np.ndarray
    y_mean: float
    y_std: float


def _forward(params: Params, x: np.ndarray):
    out, zs, s = nn.forward(params, x)
    return zs, s, out[:, 0]


def _backward(params: Params, s: list[np.ndarray]) -> list[np.ndarray]:
    zbar = np.broadcast_to(params[-1][0][:, 0], s[-1].shape)
    zbars = [zbar]
    for (W, _), sl in zip(reversed(params[:-1]), reversed(s), strict=True):
        zbar = (zbar * sl) @ W.T
        zbars.append(zbar)
    return zbars[::-1]


def twin(params: Params, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    _, s, y = _forward(params, x)
    return y, _backward(params, s)[0]


def loss_grad(
    params: Params,
    x: np.ndarray,
    y: np.ndarray,
    dydx: np.ndarray | None = None,
    alpha: float = 1.0,
    lam: np.ndarray | float = 1.0,
) -> tuple[float, Params]:
    m, n = x.shape
    L = len(params) - 1
    zs, s, yhat = _forward(params, x)
    ey = yhat - y
    loss = alpha * np.mean(ey**2)
    gW = [np.zeros_like(W) for W, _ in params]
    gb = [np.zeros_like(b) for _, b in params]
    a_hat = [np.zeros_like(sl) for sl in s]

    if dydx is not None and alpha < 1.0:
        beta = 1.0 - alpha
        zbars = _backward(params, s)
        lam2 = np.asarray(lam, dtype=float) ** 2
        ed = zbars[0] - dydx
        loss += beta * np.mean(lam2 * ed**2)
        zbar_hat = 2.0 * beta / (m * n) * lam2 * ed
        for j in range(L):
            W = params[j][0]
            abar = zbars[j + 1] * s[j]
            gW[j] += zbar_hat.T @ abar
            abar_hat = zbar_hat @ W
            a_hat[j] = abar_hat * zbars[j + 1] * s[j] * (1.0 - s[j])
            zbar_hat = abar_hat * s[j]
        gW[L][:, 0] += zbar_hat.sum(axis=0)

    y_hat = 2.0 * alpha / m * ey
    WL = params[L][0]
    gW[L] += zs[L].T @ y_hat[:, None]
    gb[L] += y_hat.sum()
    z_hat = y_hat[:, None] * WL[:, 0]
    for j in reversed(range(L)):
        a = z_hat * s[j] + a_hat[j]
        gW[j] += zs[j].T @ a
        gb[j] += a.sum(axis=0)
        if j:
            z_hat = a @ params[j][0].T
    return float(loss), list(zip(gW, gb, strict=True))


def schedule(frac: float, points=ONE_CYCLE) -> float:
    t, lr = zip(*points, strict=True)
    return float(np.interp(frac, t, lr))


def fit(
    x: np.ndarray,
    y: np.ndarray,
    dydx: np.ndarray | None = None,
    hidden: Sequence[int] = (20, 20, 20, 20),
    lam: float = 1.0,
    epochs: int = 100,
    batches: int = 16,
    min_batch: int = 256,
    seed: Seed = None,
) -> Model:
    x = np.asarray(x, dtype=float).reshape(len(y), -1)
    y = np.asarray(y, dtype=float)
    m, n = x.shape
    x_mean, x_std = x.mean(axis=0), x.std(axis=0) + 1e-8
    y_mean, y_std = float(y.mean()), float(y.std()) + 1e-8
    xs = (x - x_mean) / x_std
    ys = (y - y_mean) / y_std

    alpha, lam_j, ds = 1.0, 1.0, None
    if dydx is not None:
        ds = np.asarray(dydx, dtype=float).reshape(m, n) * x_std / y_std
        rms = np.sqrt(np.mean(ds**2, axis=0))
        lam_j = np.where(rms > 0, 1.0 / np.where(rms > 0, rms, 1.0), 1.0)
        alpha = 1.0 / (1.0 + lam * n)

    rng = np.random.default_rng(seed)
    params = nn.init([n, *hidden, 1], rng)
    opt = nn.Adam(params)
    size = min(m, max(min_batch, m // batches))
    steps = epochs * max(1, m // size)
    for k in range(steps):
        idx = rng.choice(m, size, replace=False) if size < m else slice(None)
        _, g = loss_grad(params, xs[idx], ys[idx], None if ds is None else ds[idx], alpha, lam_j)
        params = opt.step(params, g, schedule(k / steps))
    return Model(params, x_mean, x_std, y_mean, y_std)


def predict(model: Model, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=float).reshape(-1, len(model.x_mean))
    y, d = twin(model.params, (x - model.x_mean) / model.x_std)
    return model.y_mean + model.y_std * y, d * model.y_std / model.x_std
