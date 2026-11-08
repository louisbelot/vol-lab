from datetime import date
from pathlib import Path

import pytest

from vollab import vixopt

DATA = Path(__file__).parent / "data"


def test_parse_settlements_keeps_monthly_vx():
    vx = vixopt.parse_settlements((DATA / "vx_settle_20261106.csv").read_text())
    assert vx[date(2026, 11, 18)] == 23.6945
    assert vx[date(2026, 12, 16)] == 22.1837
    assert date(2026, 11, 11) not in vx
    assert len(vx) == 9


def test_settlements_cache(tmp_path):
    raw = (DATA / "vx_settle_20261106.csv").read_bytes()
    calls = []

    def get(url):
        calls.append(url)
        return raw

    first = vixopt.settlements(date(2026, 11, 6), tmp_path, get)
    again = vixopt.settlements(date(2026, 11, 6), tmp_path, get)
    assert first == again and len(calls) == 1
    assert "dt=2026-11-06" in calls[0]


def test_empty_settlements_are_not_cached(tmp_path):
    with pytest.raises(LookupError):
        vixopt.settlements(
            date(2026, 11, 8), tmp_path, lambda url: b"Product,Symbol,Expiration Date,Price\n"
        )
    assert not list(tmp_path.iterdir())
