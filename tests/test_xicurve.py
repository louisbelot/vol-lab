import pytest
from scipy.integrate import quad

from vollab.xicurve import Exponential, Hump


@pytest.mark.parametrize(
    "curve, T",
    [
        (Exponential(0.03, 0.05, 2.0), [0.0, 0.3, 4.0]),
        (Hump(0.04, -0.015, 0.02, 0.8, 0.1), [0.0, 0.05, 1.7]),
    ],
)
def test_curve_integrates_to_its_total_variance(curve, T):
    for b in T:
        assert curve.W(b) == pytest.approx(quad(curve, 0.0, b)[0], abs=1e-14)


def test_curve_limits():
    xi = Exponential(0.02, 0.04, 3.0)
    assert xi(0.0) == pytest.approx(0.02)
    assert xi(50.0) == pytest.approx(0.04)
    hump = Hump(0.04, -0.015, 0.02, 0.8, 0.1)
    assert hump(0.0) == pytest.approx(0.025)
    assert hump(80.0) == pytest.approx(0.04)
