from __future__ import annotations

import io
import time
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple
from xml.etree import ElementTree

import numpy as np
from numpy.typing import ArrayLike

from vollab.chains import http_get

SPY_URL = (
    "https://www.ssga.com/us/en/intermediary/library-content/products/fund-data/etfs/us/"
    "holdings-daily-us-en-spy.xlsx"
)
_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


class Holdings(NamedTuple):
    ticker: list[str]
    weight: np.ndarray

    def top(self, n: int) -> Holdings:
        order = np.argsort(-self.weight)[:n]
        w = self.weight[order]
        return Holdings([self.ticker[i] for i in order], w / w.sum())


def _sheet_rows(raw: bytes) -> list[list[str | None]]:
    z = zipfile.ZipFile(io.BytesIO(raw))
    shared = [
        "".join(t.text or "" for t in si.iter(_NS + "t"))
        for si in ElementTree.fromstring(z.read("xl/sharedStrings.xml")).iter(_NS + "si")
    ]
    sheet = ElementTree.fromstring(z.read("xl/worksheets/sheet1.xml"))
    rows = []
    for row in sheet.iter(_NS + "row"):
        cells = []
        for c in row.iter(_NS + "c"):
            v = c.find(_NS + "v")
            x = None if v is None else v.text
            if x is not None and c.get("t") == "s":
                x = shared[int(x)]
            cells.append(x)
        rows.append(cells)
    return rows


def parse_holdings(raw: bytes) -> Holdings:
    rows = _sheet_rows(raw)
    head = next(i for i, r in enumerate(rows) if r[:2] == ["Name", "Ticker"])
    col = rows[head].index("Weight")
    tickers, weights = [], []
    for r in rows[head + 1 :]:
        if len(r) <= col or not r[1] or r[col] is None:
            break
        if r[1] in ("-", "CASH_USD"):
            continue
        tickers.append(r[1])
        weights.append(float(r[col]))
    w = np.array(weights)
    return Holdings(tickers, w / w.sum())


def fetch_holdings(
    cache_dir: str | Path = "data/ssga",
    max_age: float = 86400.0,
    get: Callable[[str], bytes] = http_get,
) -> Holdings:
    path = Path(cache_dir) / "spy_holdings.xlsx"
    if not path.exists() or time.time() - path.stat().st_mtime > max_age:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(get(SPY_URL))
    return parse_holdings(path.read_bytes())


def implied(
    index_var: ArrayLike, w: ArrayLike, var: ArrayLike, jump: ArrayLike = 0.0
) -> np.ndarray:
    w = np.asarray(w, dtype=float)
    var = np.asarray(var, dtype=float)
    ex = var - np.asarray(jump, dtype=float)
    own = np.sum(w * w * var, axis=-1)
    cross = np.sum(w * np.sqrt(ex), axis=-1) ** 2 - np.sum(w * w * ex, axis=-1)
    return (np.asarray(index_var, dtype=float) - own) / cross


def pairwise(R: np.ndarray, w: ArrayLike) -> float:
    w = np.asarray(w, dtype=float)
    C = np.corrcoef(R, rowvar=False)
    W = np.outer(w, w)
    np.fill_diagonal(W, 0.0)
    return float(np.sum(W * C) / W.sum())


def equicorrelation(R: np.ndarray, r_index: np.ndarray, w: ArrayLike) -> float:
    R = R - R.mean(axis=0)
    r_index = r_index - r_index.mean()
    return float(implied(np.mean(r_index**2), w, np.mean(R * R, axis=0)))


class Realized(NamedTuple):
    end: np.ndarray
    equi: np.ndarray
    pair: np.ndarray


def rolling(
    R: np.ndarray, r_index: np.ndarray, w: ArrayLike, n: int, min_names: int = 2
) -> Realized:
    w = np.asarray(w, dtype=float)
    ends = np.arange(n, len(r_index) + 1)
    equi = np.full(len(ends), np.nan)
    pair = np.full(len(ends), np.nan)
    for j, e in enumerate(ends):
        block = R[e - n : e]
        live = np.isfinite(block).all(axis=0)
        if live.sum() < min_names or not np.isfinite(r_index[e - n : e]).all():
            continue
        wl = w[live] / w[live].sum()
        equi[j] = equicorrelation(block[:, live], r_index[e - n : e], wl)
        pair[j] = pairwise(block[:, live], wl)
    return Realized(ends, equi, pair)


def constant_maturity(tau: ArrayLike, w: ArrayLike, target: float) -> float:
    tau, w = np.asarray(tau, dtype=float), np.asarray(w, dtype=float)
    if not tau[0] <= target <= tau[-1]:
        raise ValueError("target maturity outside the quoted expiries")
    return float(np.interp(target, tau, w) / target)
