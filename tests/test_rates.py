from datetime import date
from pathlib import Path

import numpy as np
import pytest

from vollab import rates

SAMPLE = Path(__file__).parent / "data" / "bills_sample.csv"


def test_parse_coupon_equivalent_to_continuous():
    curves = rates.parse_bill_rates(SAMPLE.read_text())
    c = curves[date(2026, 10, 19)]
    np.testing.assert_allclose(c.T, np.array([4, 6, 8, 13, 17, 26, 52]) * 7 / 365)
    t = 13 * 7 / 365
    assert c.r[3] == pytest.approx(np.log(1 + 0.0420 * t) / t, rel=1e-14)
    assert np.all(c.r < np.array([4.01, 4.02, 4.09, 4.20, 4.27, 4.38, 4.47]) / 100)


def test_missing_tenor_is_skipped():
    # The 15 October row in the fixture has its 6-week column blanked.
    c = rates.parse_bill_rates(SAMPLE.read_text())[date(2026, 10, 15)]
    assert len(c.T) == 6
    assert 6 * 7 / 365 not in c.T


def test_curve_interpolates_and_extends_flat():
    c = rates.parse_bill_rates(SAMPLE.read_text())[date(2026, 10, 19)]
    mid = 0.5 * (c.T[3] + c.T[4])
    assert c(mid) == pytest.approx(0.5 * (c.r[3] + c.r[4]))
    assert c(0.001) == c.r[0]
    assert c(3.0) == c.r[-1]
    assert c.discount(0.5) == pytest.approx(np.exp(-0.5 * c(0.5)))


def test_bill_curve_uses_last_business_day(tmp_path):
    calls = []

    def fake_get(url):
        calls.append(url)
        return SAMPLE.read_bytes()

    sunday = date(2026, 10, 18)
    c = rates.bill_curve(sunday, cache_dir=tmp_path, get=fake_get)
    assert c.day == date(2026, 10, 16)
    assert "2026" in calls[0]
    rates.bill_curve(date(2026, 10, 19), cache_dir=tmp_path, get=fake_get)
    assert len(calls) == 1  # second call served from the cached CSV
    with pytest.raises(LookupError):
        rates.bill_curve(date(2026, 10, 1), cache_dir=tmp_path, get=fake_get)
