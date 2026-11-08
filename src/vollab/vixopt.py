from __future__ import annotations

import csv
import io
from collections.abc import Callable
from datetime import date
from pathlib import Path

from vollab.chains import http_get

SETTLEMENT_URL = "https://www.cboe.com/us/futures/market_statistics/settlement/csv?dt={day}"


def parse_settlements(text: str) -> dict[date, float]:
    out = {}
    for row in csv.DictReader(io.StringIO(text)):
        if row["Product"] == "VX" and row["Symbol"].startswith("VX/"):
            out[date.fromisoformat(row["Expiration Date"])] = float(row["Price"])
    return out


def settlements(
    day: date,
    cache_dir: str | Path = "data/cboe",
    get: Callable[[str], bytes] = http_get,
) -> dict[date, float]:
    path = Path(cache_dir) / f"VX_settle_{day.isoformat()}.csv"
    if path.exists():
        return parse_settlements(path.read_text())
    raw = get(SETTLEMENT_URL.format(day=day.isoformat()))
    out = parse_settlements(raw.decode())
    if not out:
        raise LookupError(f"no VX settlements published for {day}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return out
