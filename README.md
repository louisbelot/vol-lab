# vol-lab

Options pricing and volatility research in Python: Black-Scholes and Greeks, an
implied-vol solver, binomial and trinomial trees, a Crank-Nicolson PDE solver,
Monte Carlo with variance reduction, and implied-vol surfaces built from live SPY
quotes: de-Americanized with a tree, fitted with arbitrage-free SVI per expiry and
an SSVI surface, and turned into Dupire local vol. Stochastic volatility (Heston,
SABR) and hedging simulators come next.

![SPY smiles](docs/spy_smile.png)

Smiles above come from CBOE's free delayed quotes for SPY on 2026-10-19, with
forwards from put-call parity and discount factors from that day's Treasury bill
curve. The short-dated put skew is steep (77% vol at 28% below the forward on the
8-day expiry) and flattens with maturity. The small kink at k = 0 on the longest
expiry is where the smile switches from puts to calls. SPY options are American
and this chart treats them as European; the de-Americanized version is below.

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

De-Americanized smiles and fitted surfaces:

```python
from vollab import localvol, ssvi, svi

smiles = surface.surface(chain, rate=curve, american=True)  # tree-implied European quotes
fits = [svi.fit_smile(s, no_butterfly=True) for s in smiles]  # raw SVI, g(k) >= 0 on [-8, 8]
surf = ssvi.fit(smiles, fits)  # one (rho, eta, gamma) for the whole surface
surf.w(k=-0.1, T=0.5)  # total implied variance
localvol.local_variance(surf.w, k=-0.1, T=0.5)  # Dupire, through Gatheral's formula
```

`python examples/spy_smile.py`, `python examples/convergence.py` and
`python examples/spy_svi.py` redraw the charts. The last one takes about 80 seconds,
most of it de-Americanizing 5,000 strikes three times (bid, mid, ask).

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

**De-Americanization.** An American quote is turned into the European price with
the same volatility. For a quote A, the fixed point E = A - (tree_amer(s) -
tree_euro(s)), with s the Black-Scholes implied vol of E, gives an s at which
A = tree_amer(s) + (BS(s) - tree_euro(s)). That is Hull's control-variate tree:
the American and European prices come from the same Leisen-Reimer tree, so most of
the discretization error cancels. The tree is vectorized across strikes and runs
the American and European rollbacks side by side. On American prices from the
Crank-Nicolson solver it recovers the true vol to 1e-4 (5e-5 against a 2001-step
tree). Skipping it overstates a two-year put's vol by more than a vol point. The
forward needs the same treatment: the VIX-style forward from American mids is
biased low, because ITM puts carry early-exercise value. `american_forward`
iterates de-Americanize, re-estimate F, until F stops moving, and on a synthetic
American chain it lands within 0.01 of the true forward where plain parity is off
by 1.2.

The check on real data is whether calls and puts at the same strike agree on the
vol, which they must for European options. On SPY they disagree by 0.7 to 5.7 vol
points when the quotes are treated as European, growing with maturity. After
de-Americanizing, the gap is 0.07 to 2.0:

![call/put gap](docs/deamerican.png)

What's left grows with maturity too, which points at the inputs rather than the
tree. The rate comes from Treasury bills, the financing rate implied by the options
is probably higher, and SPY's dividends are discrete while the tree uses a
continuous yield. The forwards come out with an implied dividend yield near zero
on the long expiries. Estimating the rate jointly from de-Americanized parity was
unstable on SPY (it ran off to 20%), so the bill rate stays.

**SVI.** Raw SVI is w(k) = a + b(rho(k - m) + sqrt((k - m)^2 + sigma^2)) in total
variance. For fixed (m, sigma) it is linear in the other three parameters
(Zeliade's quasi-explicit method). Rotating them to u = b sigma (1 + rho) and
v = b sigma (1 - rho) turns the constraints b >= 0, |rho| <= 1 and Roger Lee's
wing bound b(1 + |rho|) <= 2 into the box 0 <= u, v <= 2 sigma, so the inner step
is a three-variable bounded least squares. A coarse grid plus Nelder-Mead handles
(m, sigma). Residuals are weighted by one over the bid/ask spread in total
variance.

Butterfly arbitrage is checked with Gatheral and Jacquier's g(k), which is the
risk-neutral density divided by a positive factor. The tests check g against a
Breeden-Litzenberger second difference of call prices, and that the implied
density integrates to 1 with mean F. Axel Vogt's parameters, their example of an
SVI slice with arbitrage, give g down to -0.033 on k in [0.64, 1.26]. On SPY, 20 of 27
unconstrained fits have g < 0, always in the right wing past the last quoted
strike. `no_butterfly=True` then runs SLSQP on g >= 1e-4 over a wide grid, in
coordinates where the minimum variance stays positive and Lee's bound holds
automatically. It starts from both the unconstrained fit and an SSVI-shaped slice,
which is butterfly-free by construction, so it always has a feasible point. Every
constrained SPY fit has g > 0 on [-8, 8]. The vol RMSE over all strikes has a
median of 0.38 vol points (0.05 to 1.5, including puts down to k = -2.8). SPY's
quotes are 0.06 vol points wide at the median, and the fits land inside the spread
at 7 to 41% of strikes (94% on the longest expiry, where quotes are wide).

![SVI and SSVI fits](docs/spy_svi.png)

**SSVI.** w(k, theta) = theta/2 (1 + rho phi k + sqrt((phi k + rho)^2 + 1 - rho^2))
with phi(theta) = eta / (theta^gamma (1 + theta)^(1 - gamma)). theta_t is the ATM
total variance from each SVI fit, made non-decreasing with pool-adjacent-violators.
With eta(1 + |rho|) <= 2 and gamma <= 1/2 the surface has no butterfly arbitrage
(Gatheral and Jacquier 2014), and with theta non-decreasing it has no calendar
arbitrage, because d(theta phi)/d theta = (1 - gamma) phi / (1 + theta) stays inside
their calendar bounds. The fit maps (rho, eta, gamma) through tanh and
sigmoids so every candidate is admissible. Tests check both properties on a dense
(k, T) grid. On SPY the fit sits at the boundary (rho = -0.60, eta(1 + |rho|) = 2,
gamma = 1/2): one rho can't produce the steep short-dated put skew and the flatter
long-dated one at once. Near the money it is within 0.35 to 0.66 vol points past
two months, and 0.7 to 2.1 on the weeklies.

**Local vol.** In total-variance coordinates Dupire's formula is
sigma_loc^2(k, T) = (dw/dT) / g(k), with the same g as the butterfly check.
`local_variance` takes any w(k, T) and uses finite differences. The tests compare
it with Dupire's formula in call prices, 2 dC/dT / (K^2 d2C/dK^2), to 1e-4, and run
a Monte Carlo of dY = -v/2 dt + sqrt(v) dW under the extracted local variance: it
reprices the input SSVI smile within the Monte Carlo error. On the SPY surface the
local-vol skew at the money is 1.8 to 2.3 times the implied skew, close to the
short-maturity rule of two.

## Data

Market data goes into `data/` (gitignored). `chains.fetch_cboe` downloads from
`cdn-api.cboe.com` (no key; quotes are delayed about 15 minutes) and keeps every
snapshot under its quote time. `rates.bill_curve` downloads the Treasury's daily
bill-rate CSV for the year. Tests use small trimmed copies in `tests/data/` and
never touch the network.

## License

MIT
