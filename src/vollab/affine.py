from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

Coefs = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def sym(M: np.ndarray, i: int, j: int, val: ArrayLike) -> None:
    M[..., i, j] = val
    M[..., j, i] = val


@dataclass(frozen=True)
class Affine:
    coefs: Callable[[np.ndarray], Coefs]
    r1: np.ndarray
    x0: np.ndarray

    @property
    def n(self) -> int:
        return len(self.x0)

    def _rhs(self, c, j, B):
        K0, K1, H0, H1 = (x[j] for x in c)
        n = self.n
        BH = (B @ H1.transpose(1, 0, 2).reshape(n, n * n)).reshape(B.shape + (n,))
        dA = B @ K0 + 0.5 * np.sum((B @ H0) * B, axis=-1)
        dB = B @ K1 + 0.5 * (BH @ B[..., None])[..., 0] - self.r1
        return dA, dB

    def riccati(self, B0: ArrayLike, T: float, n_steps: int = 400) -> tuple[np.ndarray, np.ndarray]:
        B = np.array(B0, dtype=complex)
        A = np.zeros(B.shape[:-1], dtype=complex)
        h = T / n_steps
        c = self.coefs(T - 0.5 * h * np.arange(2 * n_steps + 1))
        for j in range(n_steps):
            a1, b1 = self._rhs(c, 2 * j, B)
            a2, b2 = self._rhs(c, 2 * j + 1, B + 0.5 * h * b1)
            a3, b3 = self._rhs(c, 2 * j + 1, B + 0.5 * h * b2)
            a4, b4 = self._rhs(c, 2 * j + 2, B + h * b3)
            A = A + h / 6.0 * (a1 + 2.0 * a2 + 2.0 * a3 + a4)
            B = B + h / 6.0 * (b1 + 2.0 * b2 + 2.0 * b3 + b4)
        return A, B

    def transform(self, B0: ArrayLike, T: float, n_steps: int = 400) -> np.ndarray:
        A, B = self.riccati(B0, T, n_steps)
        return np.exp(A + B @ self.x0)

    def cf(self, u: ArrayLike, T: float, i: int = 0, n_steps: int = 400) -> np.ndarray:
        u = np.asarray(u, dtype=complex)
        B0 = np.zeros(u.shape + (self.n,), dtype=complex)
        B0[..., i] = 1j * u
        return self.transform(B0, T, n_steps)
