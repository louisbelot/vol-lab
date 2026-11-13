from __future__ import annotations

from datetime import date, datetime, timedelta
from functools import cache

import numpy as np

from vollab.chains import NEW_YORK

OPEN_MINUTES = 9 * 60 + 30
CLOSE_MINUTES = 16 * 60
SESSION_MINUTES = CLOSE_MINUTES - OPEN_MINUTES


def easter(year: int) -> date:
    a, b, c = year % 19, year // 100, year % 100
    d, e = divmod(b, 4)
    g = (b - (b + 8) // 25 + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    w = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * w) // 451
    month, day = divmod(h + w - 7 * m + 114, 31)
    return date(year, month, day + 1)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    end = date(year + month // 12, month % 12 + 1, 1) - timedelta(days=1)
    return end - timedelta(days=(end.weekday() - weekday) % 7)


def _observed(d: date) -> date:
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


@cache
def holidays(year: int) -> tuple[date, ...]:
    out = [
        _nth_weekday(year, 1, 0, 3),
        _nth_weekday(year, 2, 0, 3),
        easter(year) - timedelta(days=2),
        _last_weekday(year, 5, 0),
        _observed(date(year, 7, 4)),
        _nth_weekday(year, 9, 0, 1),
        _nth_weekday(year, 11, 3, 4),
        _observed(date(year, 12, 25)),
    ]
    if date(year, 1, 1).weekday() != 5:
        out.append(_observed(date(year, 1, 1)))
    if year >= 2022:
        out.append(_observed(date(year, 6, 19)))
    return tuple(sorted(out))


def _calendar(start: date, end: date) -> np.ndarray:
    days = [d for y in range(start.year - 1, end.year + 2) for d in holidays(y)]
    return np.array(days, dtype="datetime64[D]")


def is_session(d: date) -> bool:
    return bool(np.is_busday(np.datetime64(d), holidays=_calendar(d, d)))


def sessions_between(start: date, end: date) -> int:
    if end <= start:
        return 0
    one = timedelta(days=1)
    return int(np.busday_count(start + one, end + one, holidays=_calendar(start, end)))


def next_session(d: date) -> date:
    d += timedelta(days=1)
    while not is_session(d):
        d += timedelta(days=1)
    return d


def sessions_to(now: datetime, day: date) -> float:
    local = now.astimezone(NEW_YORK)
    today = local.date()
    left = 0.0
    if is_session(today):
        minutes = local.hour * 60 + local.minute + local.second / 60.0
        left = min(max((CLOSE_MINUTES - minutes) / SESSION_MINUTES, 0.0), 1.0)
    return left + sessions_between(today, day)
