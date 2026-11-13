import io
import zipfile

import numpy as np
import pytest

from vollab import correlation

W = np.array([0.4, 0.3, 0.2, 0.1])
SIGMA = np.array([0.2, 0.35, 0.5, 0.25])


def equicov(rho, sigma=SIGMA):
    C = np.full((len(sigma), len(sigma)), rho)
    np.fill_diagonal(C, 1.0)
    return C * np.outer(sigma, sigma)


@pytest.mark.parametrize("rho", [-0.2, 0.0, 0.35, 0.9])
def test_implied_inverts_an_equicorrelated_index(rho):
    index_var = W @ equicov(rho) @ W
    assert correlation.implied(index_var, W, SIGMA**2) == pytest.approx(rho, abs=1e-12)


def test_implied_broadcasts_over_dates():
    var = np.vstack([SIGMA**2, (1.5 * SIGMA) ** 2])
    index_var = np.array([W @ equicov(0.3) @ W, W @ equicov(0.6, 1.5 * SIGMA) @ W])
    np.testing.assert_allclose(correlation.implied(index_var, W, var), [0.3, 0.6])


def test_idiosyncratic_jumps_cancel_in_the_numerator():
    rho, T = 0.4, 0.25
    J2 = np.array([0.0036, 0.0, 0.01, 0.0])
    index_var = W @ equicov(rho) @ W + np.sum(W * W * J2) / T
    var = SIGMA**2 + J2 / T
    assert correlation.implied(index_var, W, var, J2 / T) == pytest.approx(rho, abs=1e-12)
    assert correlation.implied(index_var, W, var) < rho


def simulate(rho, n, seed=7):
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(equicov(rho) / 252.0)
    return rng.standard_normal((n, len(W))) @ L.T


def test_pairwise_on_simulated_returns():
    R = simulate(0.5, 40_000)
    assert correlation.pairwise(R, W) == pytest.approx(0.5, abs=0.01)


def test_equicorrelation_of_the_basket_is_a_vol_weighted_average():
    R = simulate(0.3, 500)
    C = np.cov(R, rowvar=False, bias=True)
    s = np.sqrt(np.diag(C))
    rho = C / np.outer(s, s)
    M = np.outer(W * s, W * s)
    np.fill_diagonal(M, 0.0)
    expected = np.sum(M * rho) / M.sum()
    assert correlation.equicorrelation(R, R @ W, W) == pytest.approx(expected, rel=1e-10)


def test_rolling_drops_names_without_history():
    R = simulate(0.3, 300)
    index = R @ W
    R[:150, 3] = np.nan
    out = correlation.rolling(R, index, W, 63)
    sub = W[:3] / W[:3].sum()
    first = R[:63, :3]
    assert out.end[0] == 63
    assert out.pair[0] == pytest.approx(correlation.pairwise(first, sub))
    assert out.equi[0] == pytest.approx(correlation.equicorrelation(first, index[:63], sub))
    last = R[-63:]
    assert out.pair[-1] == pytest.approx(correlation.pairwise(last, W))


def test_rolling_skips_windows_with_too_few_names():
    R = simulate(0.3, 100)
    R[:80, 1:] = np.nan
    out = correlation.rolling(R, R[:, 0], W, 20)
    assert np.isnan(out.pair[:-1]).all()
    assert np.isfinite(out.pair[-1])


def test_constant_maturity_is_linear_in_total_variance():
    tau = np.array([0.1, 0.3])
    w = np.array([0.1 * 0.04, 0.3 * 0.09])
    assert correlation.constant_maturity(tau, w, 0.2) == pytest.approx(0.5 * (0.004 + 0.027) / 0.2)
    with pytest.raises(ValueError):
        correlation.constant_maturity(tau, w, 0.5)


def xlsx(rows):
    strings = sorted({c for r in rows for c in r if isinstance(c, str)})
    idx = {s: i for i, s in enumerate(strings)}
    ns = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    sst = f"<sst {ns}>" + "".join(f"<si><t>{s}</t></si>" for s in strings) + "</sst>"
    body = []
    for r in rows:
        cells = []
        for c in r:
            if c is None:
                cells.append("<c/>")
            elif isinstance(c, str):
                cells.append(f'<c t="s"><v>{idx[c]}</v></c>')
            else:
                cells.append(f"<c><v>{c}</v></c>")
        body.append("<row>" + "".join(cells) + "</row>")
    sheet = f"<worksheet {ns}><sheetData>" + "".join(body) + "</sheetData></worksheet>"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("xl/sharedStrings.xml", sst)
        z.writestr("xl/worksheets/sheet1.xml", sheet)
    return buf.getvalue()


def test_parse_holdings():
    raw = xlsx(
        [
            ["Fund Name:", "SPY"],
            [],
            ["Name", "Ticker", "Identifier", "Weight"],
            ["APPLE INC", "AAPL", "037833100", 7.5],
            ["NVIDIA CORP", "NVDA", "67066G104", 6.0],
            ["US DOLLAR", "CASH_USD", "-", 0.2],
            ["BERKSHIRE", "BRK.B", "084670702", 1.5],
            [None, None, None, None],
            ["Holdings are subject to change.", None, None, None],
        ]
    )
    h = correlation.parse_holdings(raw)
    assert h.ticker == ["AAPL", "NVDA", "BRK.B"]
    np.testing.assert_allclose(h.weight, [0.5, 0.4, 0.1])
    top = h.top(2)
    assert top.ticker == ["AAPL", "NVDA"]
    np.testing.assert_allclose(top.weight, [5 / 9, 4 / 9])
