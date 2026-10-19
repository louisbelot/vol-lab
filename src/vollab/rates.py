"""Risk-free rates from the US Treasury's daily bill rates (4 to 52 weeks, free CSV).

The coupon-equivalent column is a simple annual yield on a 365-day basis, so a bill
with t years left returns 1 + y t, and the continuously compounded rate is
ln(1 + y t) / t. (For the 52-week bill the Treasury's formula is slightly
different; the gap is under a basis point at current rates.)
"""

from __future__ import annotations

import csv
import io
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import numpy as np

from vollab.chains import http_get

TREASURY_URL = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
    "daily-treasury-rates.csv/{year}/all?type=daily_treasury_bill_rates"
    "&field_tdr_date_value={year}&page&_format=csv"
)


@dataclass(frozen=True, eq=False)
class BillCurve:
    day: date
    T: np.ndarray  # tenor in years
    r: np.ndarray  # continuously compounded zero rate

    def __call__(self, T):
        """Rate for maturity T: linear in T between bills, flat beyond the ends."""
        return np.interp(T, self.T, self.r)

    def discount(self, T):
        return np.exp(-self(T) * np.asarray(T))


def parse_bill_rates(text: str) -> dict[date, BillCurve]:
    rows = list(csv.reader(io.StringIO(text)))
    header, body = rows[0], rows[1:]
    tenors = []
    for j, name in enumerate(header):
        m = re.fullmatch(r"(\d+) WEEKS COUPON EQUIVALENT", name.strip())
        if m:
            tenors.append((j, int(m.group(1)) * 7 / 365))

    curves = {}
    for row in body:
        if not row:
            continue
        day = datetime.strptime(row[0], "%m/%d/%Y").date()
        pts = [(t, float(row[j]) / 100) for j, t in tenors if j < len(row) and row[j]]
        T = np.array([p[0] for p in pts])
        y = np.array([p[1] for p in pts])
        curves[day] = BillCurve(day, T, np.log1p(y * T) / T)
    return curves


def bill_curve(
    day: date,
    cache_dir: str | Path = "data/treasury",
    max_age: float = 12 * 3600,
    get: Callable[[str], bytes] = http_get,
) -> BillCurve:
    """Curve for the last business day on or before ``day``, from a per-year cached CSV."""
    path = Path(cache_dir) / f"bills_{day.year}.csv"
    if not path.exists() or time.time() - path.stat().st_mtime > max_age:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(get(TREASURY_URL.format(year=day.year)))
    curves = parse_bill_rates(path.read_text())
    past = [d for d in curves if d <= day]
    if not past:
        raise LookupError(f"no Treasury bill rates on or before {day}")
    return curves[max(past)]
