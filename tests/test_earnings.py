import json
from datetime import date, datetime, timezone

import numpy as np
import pytest

from vollab import bs, earnings
from vollab.iv import implied_vol

UTC = timezone.utc
TAU = np.array([3.0, 8.0, 13.0, 18.0, 23.0, 43.0]) / 252.0


def atm_iv(tau, sigma, jump, after):
    F = 100.0
    total = sigma * sigma * tau + np.where(after, jump * jump, 0.0)
    c = bs.price(F, F, 1.0, 0.0, np.sqrt(total))
    return implied_vol(c, F, F, tau, 0.0)


def binary_iv(tau, sigma, m, after):
    F = 100.0
    if not after:
        return float(implied_vol(bs.price(F, F, tau, 0.0, sigma), F, F, tau, 0.0))
    c = np.log(np.cosh(m))
    up = bs.price(F * np.exp(m - c), F, tau, 0.0, sigma)
    down = bs.price(F * np.exp(-m - c), F, tau, 0.0, sigma)
    return float(implied_vol(0.5 * (up + down), F, F, tau, 0.0))


def test_two_expiry_recovers_normal_jump():
    after = np.ones(2, dtype=bool)
    tau = TAU[1:3]
    iv = atm_iv(tau, 0.3, 0.06, after)
    s2, J2 = earnings.two_expiry(tau[0], iv[0] ** 2 * tau[0], tau[1], iv[1] ** 2 * tau[1])
    assert s2 == pytest.approx(0.09, rel=1e-8)
    assert J2 == pytest.approx(0.0036, rel=1e-8)


def test_jump_fit_matches_two_expiry():
    tau = TAU[1:3]
    v = atm_iv(tau, 0.3, 0.06, np.ones(2, dtype=bool)) ** 2
    f = earnings.jump_fit(tau, v, 0)
    s2, J2 = earnings.two_expiry(tau[0], v[0] * tau[0], tau[1], v[1] * tau[1])
    assert f.sigma2 == pytest.approx(s2, rel=1e-8)
    assert f.J2 == pytest.approx(J2, rel=1e-8)


@pytest.mark.parametrize("split", [0, 2, 4])
def test_locate_finds_the_event(split):
    after = np.arange(len(TAU)) >= split
    v = atm_iv(TAU, 0.25, 0.05, after) ** 2
    f = earnings.locate(TAU, v)
    assert f.split == split
    assert f.sigma == pytest.approx(0.25, rel=1e-6)
    assert f.J2 == pytest.approx(0.0025, rel=1e-6)
    assert f.sse < 1e-12 * f.sse0


def test_no_jump_gives_zero_jump_variance():
    v = np.full(len(TAU), 0.04)
    f = earnings.jump_fit(TAU, v, 2)
    assert f.J2 == pytest.approx(0.0, abs=1e-15)
    assert f.sigma2 == pytest.approx(0.04)


@pytest.mark.parametrize("sigma, m", [(0.1, 0.1), (0.25, 0.05), (0.5, 0.02)])
def test_binary_jump_lies_between_move_and_sd(sigma, m):
    v = np.array([binary_iv(t, sigma, m, k >= 1) for k, t in enumerate(TAU)]) ** 2
    f = earnings.locate(TAU, v)
    assert f.split == 1
    assert f.move < m < np.sqrt(f.J2)


def test_binary_jump_limits():
    def fit(sigma, m):
        v = np.array([binary_iv(t, sigma, m, k >= 1) for k, t in enumerate(TAU)]) ** 2
        return earnings.locate(TAU, v)

    assert fit(0.1, 0.1).move == pytest.approx(0.1, rel=0.015)
    assert np.sqrt(fit(0.5, 0.02).J2) == pytest.approx(0.02, rel=0.01)


def test_jump_fit_rejects_bad_split():
    with pytest.raises(ValueError):
        earnings.jump_fit(TAU, np.full(len(TAU), 0.04), len(TAU))


@pytest.mark.parametrize(
    "stamp, session",
    [
        (datetime(2026, 11, 19, 11, 0, tzinfo=UTC), date(2026, 11, 19)),
        (datetime(2026, 11, 19, 21, 30, tzinfo=UTC), date(2026, 11, 20)),
        (datetime(2026, 11, 13, 21, 5, tzinfo=UTC), date(2026, 11, 16)),
        (datetime(2026, 11, 25, 21, 10, tzinfo=UTC), date(2026, 11, 27)),
        (datetime(2026, 3, 5, 20, 55, tzinfo=UTC), date(2026, 3, 5)),
        (datetime(2026, 7, 30, 20, 55, tzinfo=UTC), date(2026, 7, 31)),
        (datetime(2026, 11, 14, 15, 0, tzinfo=UTC), date(2026, 11, 16)),
    ],
)
def test_reaction_session(stamp, session):
    assert earnings.reaction_session(stamp) == session


def test_reaction_moves():
    dates = np.array(["2026-11-18", "2026-11-19", "2026-11-20", "2026-11-23"], "datetime64[D]")
    close = np.array([100.0, 101.0, 95.0, 96.0])
    stamps = [datetime(2026, 11, 19, 21, 30, tzinfo=UTC), datetime(2026, 12, 1, 12, tzinfo=UTC)]
    m = earnings.reaction_moves(stamps, dates, close)
    assert list(m.session) == [np.datetime64("2026-11-20")]
    assert m.ret[0] == pytest.approx(np.log(95.0 / 101.0))


def filings():
    rows = [
        ("8-K", "2.02,9.01", "2025-11-19T21:21:10.000Z"),
        ("8-K", "2.02,9.01", "2025-11-20T12:00:00.000Z"),
        ("8-K/A", "2.02", "2025-12-01T12:00:00.000Z"),
        ("8-K", "5.02", "2026-01-10T12:00:00.000Z"),
        ("8-K", "2.02,9.01", "2026-02-25T21:20:00.000Z"),
        ("10-Q", "", "2026-02-26T21:20:00.000Z"),
    ]
    form, items, stamp = zip(*rows, strict=True)
    return {"filings": {"recent": {"form": form, "items": items, "acceptanceDateTime": stamp}}}


def test_parse_filings_keeps_first_earnings_8k_per_quarter():
    assert earnings.parse_filings(filings()) == [
        datetime(2025, 11, 19, 21, 21, 10, tzinfo=UTC),
        datetime(2026, 2, 25, 21, 20, tzinfo=UTC),
    ]


def test_project_adds_52_weeks():
    stamps = earnings.parse_filings(filings())
    assert earnings.project(stamps, date(2026, 11, 13)) == date(2026, 11, 19)
    assert earnings.project(stamps, date(2026, 11, 19)) == date(2027, 2, 25)
    assert earnings.project(stamps, date(2027, 2, 25)) is None


def test_announcements_uses_cache(tmp_path):
    calls = []

    def get(url):
        calls.append(url)
        if url == earnings.TICKERS_URL:
            return json.dumps({"0": {"cik_str": 1045810, "ticker": "NVDA"}}).encode()
        assert url.endswith("CIK0001045810.json")
        return json.dumps(filings()).encode()

    first = earnings.announcements("nvda", tmp_path, get=get)
    again = earnings.announcements("NVDA", tmp_path, get=get)
    assert first == again
    assert len(first) == 2
    assert len(calls) == 2


def test_sec_get_needs_a_contact(monkeypatch):
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    with pytest.raises(RuntimeError, match="SEC_USER_AGENT"):
        earnings.sec_get(earnings.TICKERS_URL)


def test_locate_keeps_two_expiries_after_the_event():
    after = np.arange(len(TAU)) >= len(TAU) - 1
    v = atm_iv(TAU, 0.25, 0.05, after) ** 2
    assert earnings.locate(TAU, v).split <= len(TAU) - 2
