# vol-lab

Options pricing and volatility research in Python: Black-Scholes and Greeks, an
implied-vol solver, binomial and trinomial trees, a Crank-Nicolson PDE solver,
Monte Carlo with variance reduction, and implied-vol smiles built from live SPY
quotes. Stochastic volatility (Heston, SABR), surface fitting and hedging
simulators come next.

![SPY smiles](docs/spy_smile.png)

Smiles above come from CBOE's free delayed quotes for SPY on 2026-10-19, with
forwards from put-call parity and discount factors from that day's Treasury bill
curve. The short-dated put skew is steep (77% vol at 28% below the forward on the
8-day expiry) and flattens with maturity. The small kink at k = 0 on the longest
expiry is where the smile switches from puts to calls; SPY options are American,
and the vols here treat them as European.

## Install

```
python -m venv .venv
.venv/Scripts/pip install -e ".[dev]"     # .venv/bin/pip on Linux and macOS
.venv/Scripts/python -m pytest
```

Requires Python 3.10+, numpy and scipy. matplotlib is only needed for the examples,
mpmath only for the tests.

## Usage

```python
from vollab import bs, iv, mc, pde, trees

bs.price(100, 105, 0.5, 0.04, 0.25, q=0.01, kind="call")  # 5.548166344536867
iv.implied_vol(5.0, 100, 105, 0.5, 0.04, q=0.01, kind="call")  # 0.23034248048266112

# Hull's American put: S = K = 50, r = 10%, sigma = 40%, five months
trees.binomial(50, 50, 5 / 12, 0.1, 0.4, kind="put", n=1001, american=True, method="lr")
# 4.284171585833409
pde.price(50, 50, 5 / 12, 0.1, 0.4, kind="put", american=True, nx=800, nt=800)
# PDEResult(price=4.284110934882667, delta=-0.4139710802644474, gamma=0.03336178465419837)

mc.arithmetic_asian(100, 100, 1.0, 0.05, 0.2, n_fix=252, n_paths=100_000, seed=1)
# MCResult(price=5.811588487215335, stderr=0.02540952754020339, n=100000)
mc.arithmetic_asian(100, 100, 1.0, 0.05, 0.2, n_fix=252, n_paths=100_000, seed=1, control=True)
# MCResult(price=5.78207751795478, stderr=0.0006990876387212246, n=100000)
```

Real chains:

```python
from vollab import chains, rates, surface

chain = chains.fetch_cboe("SPY")  # cached under data/cboe/, refreshed after 15 min
curve = rates.bill_curve(chain.time.date())  # Treasury bill curve, cached under data/treasury/
smiles = surface.surface(chain, rate=curve)  # one Smile per expiry at least 7 days out
```

`python examples/spy_smile.py` and `python examples/convergence.py` redraw the two charts.

## Notes

**Implied vol.** The solver works in Jaeckel's normalized coordinates: with
x = ln(F/K) and total vol s = sigma*sqrt(T), the undiscounted call over sqrt(FK) is
b(x, s) = e^{x/2} N(x/s + s/2) - e^{-x/2} N(x/s - s/2). Puts and in-the-money calls
map to an out-of-the-money call by parity, so there is one equation to solve. b is
convex in s below s_c = sqrt(-2x) and concave above it. Above s_c, Newton from s_c
climbs to the root without overshooting. Below it, the solver runs Newton on ln b,
written with `erfcx` so it never underflows, which inverts prices as small as 1e-246.
Over a 60 x 60 grid of moneyness and vol it needs 11 iterations at most (median 5) and
takes about 0.4 microseconds per option, vectorized. The tests check it against
50-digit mpmath prices.

**Trees.** CRR's error oscillates as the strike moves between terminal nodes.
Leisen-Reimer picks the up-probability by Peizer-Pratt inversion so the tree
reproduces N(d1) and N(d2), and converges at O(1/n^2) for European options:

![convergence](docs/convergence.png)

The CRR tree for an American call with rates (r, q) maps node by node onto the tree
for the put with (q, r), so McDonald-Schroder put-call symmetry holds there to 1e-12.

**Crank-Nicolson.** The grid is uniform in ln S, so one tridiagonal matrix serves
every step. Starting values are cell averages of the payoff, and the first two
Crank-Nicolson steps are replaced by four implicit Euler half steps (Rannacher).
Without those half steps, with 25 time steps on a 1000-node grid, gamma at the money
comes out 3.0 off when the true value is 0.039. With them it is within 1.3e-5.
American exercise uses Brennan-Schwartz. For a put, elimination runs from the top of
the grid down and back-substitution runs back up, applying the exercise floor as it
goes. The American put above matches the 1001-step Leisen-Reimer tree to 6e-5.

**Monte Carlo.** Antithetic pairs are averaged before computing the standard error.
Treating 2n correlated draws as independent would misstate it, and a test checks the
reported error against the spread of 400 independent runs. The arithmetic Asian uses
the geometric Asian as a control (Kemna and Vorst), since it has a closed form. On
the example above the control cuts the standard error by 36x.

**Forwards and rates.** For European options, a straight-line fit of C - P = D(F - K)
gives both F and D. On SPY the same fit returned D > 1, a negative rate. In-the-money
American puts carry early-exercise value, which tilts the C - P line. So
`surface` takes the rate from the Treasury bill curve and the forward from the
strikes where |C - P| is smallest, as in the VIX methodology. Near the money, the
vols then agree with CBOE's own to about 0.2 vol points.

**Arbitrage checks.** `butterfly_violations` and `call_spread_violations` take bid
and ask (as undiscounted call prices) and flag only what could actually be traded:
a butterfly bought at the asks for a credit, or a call spread outside [0, width]. On
the SPY snapshot, the mid curve breaks convexity at 552 of 5004 strikes, nearly all
in the far put wing where quotes sit at the one-cent tick. At executable prices
there are none.

## Data

Market data goes into `data/` (gitignored). `chains.fetch_cboe` downloads from
`cdn-api.cboe.com` (no key; quotes are delayed about 15 minutes) and keeps every
snapshot under its quote time. `rates.bill_curve` downloads the Treasury's daily
bill-rate CSV for the year. Tests use small trimmed copies in `tests/data/` and
never touch the network.

## License

MIT
