import numpy as np
import pytest

from vollab.affine import Affine
from vollab.heston import Heston

H = Heston(v0=0.05, kappa=1.2, theta=0.06, xi=0.5, rho=-0.6)


def const(*coefs):
    return lambda t: tuple(np.broadcast_to(c, t.shape + c.shape) for c in coefs)


def heston_affine(h):
    K0 = np.array([0.0, h.kappa * h.theta])
    K1 = np.array([[0.0, -0.5], [0.0, -h.kappa]])
    H1 = np.zeros((2, 2, 2))
    H1[1] = [[1.0, h.rho * h.xi], [h.rho * h.xi, h.xi**2]]
    return Affine(const(K0, K1, np.zeros((2, 2)), H1), np.zeros(2), np.array([0.0, h.v0]))


def cir_affine(r0, lam, theta, eta):
    K0, K1 = np.array([lam * theta]), np.array([[-lam]])
    return Affine(
        const(K0, K1, np.zeros((1, 1)), np.full((1, 1, 1), eta**2)), np.ones(1), np.array([r0])
    )


def cir_bond(r0, lam, theta, eta, T):
    g = np.sqrt(lam**2 + 2 * eta**2)
    e = np.expm1(g * T)
    den = (g + lam) * e + 2 * g
    A = (2 * g * np.exp(0.5 * (lam + g) * T) / den) ** (2 * lam * theta / eta**2)
    return A * np.exp(-2 * e / den * r0)


def test_heston_cf_matches_closed_form():
    u = np.linspace(-20.0, 60.0, 41)
    assert heston_affine(H).cf(u, 10.0) == pytest.approx(H.cf(u, 10.0), abs=1e-9)


def test_martingale_at_minus_i():
    assert heston_affine(H).cf(np.array([-1j]), 5.0)[0] == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("T", [0.5, 10.0, 30.0])
def test_cir_bond_matches_closed_form(T):
    m = cir_affine(0.03, 0.4, 0.05, 0.12)
    P = m.transform(np.zeros((1, 1)), T)[0].real
    assert P == pytest.approx(cir_bond(0.03, 0.4, 0.05, 0.12, T), rel=1e-9)


def test_rk4_error_is_fourth_order():
    u = np.array([2.0])
    m = heston_affine(H)
    ref = H.cf(u, 10.0)
    e1 = abs(m.cf(u, 10.0, n_steps=40) - ref)[0]
    e2 = abs(m.cf(u, 10.0, n_steps=80) - ref)[0]
    assert 13.0 < e1 / e2 < 20.0
