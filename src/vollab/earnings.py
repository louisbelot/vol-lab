from __future__ import annotations

import json
import os
import time
import urllib.request
from collections.abc import Callable
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.optimize import nnls

from vollab import nyse
from vollab.chains import NEW_YORK

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
TRADING_YEAR = 252.0


def sec_get(url: str) -> bytes:
    agent = os.environ.get("SEC_USER_AGENT")
    if not agent:
        raise RuntimeError("SEC asks for a contact in the User-Agent: set SEC_USER_AGENT")
    req = urllib.request.Request(url, headers={"User-Agent": agent})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read()


def _cached(path: Path, url: str, max_age: float, get: Callable[[str], bytes]) -> dict:
    if not path.exists() or time.time() - path.stat().st_mtime > max_age:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(get(url))
    return json.loads(path.read_text())


def parse_ciks(payload: dict) -> dict[str, int]:
    return {row["ticker"]: int(row["cik_str"]) for row in payload.values()}


def parse_filings(payload: dict, gap_days: int = 20) -> list[datetime]:
    r = payload["filings"]["recent"]
    stamps = sorted(
        datetime.fromisoformat(r["acceptanceDateTime"][i].replace("Z", "+00:00"))
        for i in range(len(r["form"]))
        if r["form"][i] == "8-K" and "2.02" in r["items"][i].split(",")
    )
    out: list[datetime] = []
    for t in stamps:
        if not out or t - out[-1] > timedelta(days=gap_days):
            out.append(t)
    return out


def announcements(
    symbol: str,
    cache_dir: str | Path = "data/sec",
    max_age: float = 7 * 86400.0,
    get: Callable[[str], bytes] = sec_get,
) -> list[datetime]:
    cache = Path(cache_dir)
    ciks = parse_ciks(_cached(cache / "company_tickers.json", TICKERS_URL, 30 * 86400.0, get))
    cik = ciks[symbol.upper().replace(".", "-")]
    url = SUBMISSIONS_URL.format(cik=cik)
    return parse_filings(_cached(cache / f"CIK{cik:010d}.json", url, max_age, get))


def reaction_session(stamp: datetime) -> date:
    local = stamp.astimezone(NEW_YORK)
    day = local.date()
    if not nyse.is_session(day) or local.hour * 60 + local.minute >= nyse.CLOSE_MINUTES:
        return nyse.next_session(day)
    return day


class Moves(NamedTuple):
    session: np.ndarray
    ret: np.ndarray


def reaction_moves(stamps: list[datetime], dates: np.ndarray, close: np.ndarray) -> Moves:
    sessions, rets = [], []
    for t in stamps:
        d = np.datetime64(reaction_session(t))
        i = int(np.searchsorted(dates, d))
        if 0 < i < len(dates) and dates[i] == d:
            sessions.append(d)
            rets.append(np.log(close[i] / close[i - 1]))
    return Moves(np.array(sessions, dtype="datetime64[D]"), np.array(rets))


def project(stamps: list[datetime], after: date) -> date | None:
    for t in stamps:
        d = reaction_session(t + timedelta(weeks=52))
        if d > after:
            return d
    return None


class JumpFit(NamedTuple):
    sigma2: float
    J2: float
    split: int
    sse: float
    sse0: float

    @property
    def sigma(self) -> float:
        return float(np.sqrt(self.sigma2))

    @property
    def move(self) -> float:
        return expected_move(self.J2)


def two_expiry(tau1: float, w1: float, tau2: float, w2: float) -> tuple[float, float]:
    return (w2 - w1) / (tau2 - tau1), (w1 * tau2 - w2 * tau1) / (tau2 - tau1)


def jump_fit(tau: np.ndarray, v: np.ndarray, split: int) -> JumpFit:
    tau, v = np.asarray(tau, dtype=float), np.asarray(v, dtype=float)
    if not 0 <= split < len(tau) or len(tau) < 2:
        raise ValueError("need two expiries with at least one after the event")
    X = np.column_stack([np.ones_like(tau), (np.arange(len(tau)) >= split) / tau])
    (s2, J2), rnorm = nnls(X, v)
    return JumpFit(float(s2), float(J2), split, rnorm * rnorm, float(np.sum((v - v.mean()) ** 2)))


def locate(tau: np.ndarray, v: np.ndarray) -> JumpFit:
    tau, v = np.asarray(tau, dtype=float), np.asarray(v, dtype=float)
    if len(tau) < 3:
        raise ValueError("need three expiries to locate an event")
    return min((jump_fit(tau, v, k) for k in range(len(tau) - 1)), key=lambda f: f.sse)


def expected_move(J2: float) -> float:
    return float(np.sqrt(2.0 * J2 / np.pi))


def trading_tau(now: datetime, expiries: list[date]) -> np.ndarray:
    return np.array([nyse.sessions_to(now, d) for d in expiries]) / TRADING_YEAR
