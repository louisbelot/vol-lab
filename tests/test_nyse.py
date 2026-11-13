from datetime import date, datetime

import pytest

from vollab import nyse
from vollab.chains import NEW_YORK


@pytest.mark.parametrize(
    "year, day",
    [
        (1818, date(1818, 3, 22)),
        (2019, date(2019, 4, 21)),
        (2024, date(2024, 3, 31)),
        (2026, date(2026, 4, 5)),
        (2038, date(2038, 4, 25)),
        (2285, date(2285, 3, 22)),
    ],
)
def test_easter(year, day):
    assert nyse.easter(year) == day


def test_holidays_2026():
    assert nyse.holidays(2026) == (
        date(2026, 1, 1),
        date(2026, 1, 19),
        date(2026, 2, 16),
        date(2026, 4, 3),
        date(2026, 5, 25),
        date(2026, 6, 19),
        date(2026, 7, 3),
        date(2026, 9, 7),
        date(2026, 11, 26),
        date(2026, 12, 25),
    )


def test_holidays_2027_observed_on_fridays():
    h = nyse.holidays(2027)
    assert date(2027, 6, 18) in h
    assert date(2027, 12, 24) in h
    assert date(2027, 7, 5) in h


def test_saturday_new_year_is_not_moved():
    h = nyse.holidays(2022)
    assert date(2021, 12, 31) not in nyse.holidays(2021)
    assert not any(d.month == 1 and d.day < 3 for d in h)
    assert date(2022, 6, 20) in h


def test_sessions_between_skips_thanksgiving():
    assert nyse.sessions_between(date(2026, 11, 20), date(2026, 11, 27)) == 4
    assert nyse.sessions_between(date(2026, 11, 13), date(2026, 12, 31)) == 32
    assert nyse.sessions_between(date(2026, 11, 13), date(2026, 11, 13)) == 0


def test_next_session():
    assert nyse.next_session(date(2026, 11, 25)) == date(2026, 11, 27)
    assert nyse.next_session(date(2026, 11, 13)) == date(2026, 11, 16)


@pytest.mark.parametrize(
    "hour, minute, left",
    [(8, 0, 1.0), (9, 30, 1.0), (12, 45, 0.5), (16, 0, 0.0), (18, 0, 0.0)],
)
def test_sessions_to_counts_the_rest_of_today(hour, minute, left):
    now = datetime(2026, 11, 13, hour, minute, tzinfo=NEW_YORK)
    assert nyse.sessions_to(now, date(2026, 11, 20)) == pytest.approx(left + 5)


def test_sessions_to_from_a_weekend():
    now = datetime(2026, 11, 14, 12, 0, tzinfo=NEW_YORK)
    assert nyse.sessions_to(now, date(2026, 11, 16)) == 1.0
