from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from vollab.bs import Kind, d1_d2, payoff_sign
from vollab.iv import implied_vol
from vollab.trees import peizer_pratt


def lr_pair(
    S: ArrayLike,
    K: ArrayLike,
    T: ArrayLike,
    r: ArrayLike,
    sigma: ArrayLike,
    q: ArrayLike = 0.0,
    kind: Kind = "call",
    n: int = 201,
) -> tuple[np.ndarray, np.ndarray]:
    w = payoff_sign(kind)
    n += 1 - n % 2
    S, K, T, r, sigma, q = np.broadcast_arrays(
        *(np.asarray(a, dtype=float) for a in (S, K, T, r, sigma, q))
    )
    shape = S.shape
    S, K, T, r, sigma, q = (a.ravel()[:, None] for a in (S, K, T, r, sigma, q))

    dt = T / n
    growth = np.exp((r - q) * dt)
    d1, d2 = d1_d2(S, K, T, r, sigma, q)
    p = peizer_pratt(d2, n)
    u = growth * peizer_pratt(d1, n) / p
    d = (growth - p * u) / (1.0 - p)
    disc = np.exp(-r * dt)
    pu, pd = disc * p, disc * (1.0 - p)

    j = np.arange(n + 1)
    nodes = S * np.exp(j * np.log(u) + (n - j) * np.log(d))
    euro = np.maximum(w * (nodes - K), 0.0)
    amer = euro.copy()
    for _ in range(n):
        nodes = nodes[:, :-1] / d
        euro = pu * euro[:, 1:] + pd * euro[:, :-1]
        amer = np.maximum(pu * amer[:, 1:] + pd * amer[:, :-1], w * (nodes - K))
    return amer.reshape(shape), euro.reshape(shape)


def european_equivalent(
    price: ArrayLike,
    S: ArrayLike,
    K: ArrayLike,
    T: ArrayLike,
    r: ArrayLike,
    q: ArrayLike = 0.0,
    kind: Kind = "call",
    n: int = 201,
    tol: float = 1e-10,
    max_iter: int = 20,
) -> tuple[np.ndarray, int]:
    price, S, K, T, r, q = np.broadcast_arrays(
        *(np.asarray(a, dtype=float) for a in (price, S, K, T, r, q))
    )
    E = price.copy()
    for i in range(1, max_iter + 1):
        sigma = implied_vol(E, S, K, T, r, q, kind)
        amer, euro = lr_pair(S, K, T, r, sigma, q, kind, n)
        new = price - (amer - euro)
        step = np.nanmax(np.abs(new - E), initial=0.0)
        E = new
        if step <= tol:
            return E, i
    return E, max_iter
