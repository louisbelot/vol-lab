# vol-lab

Options pricing and volatility research in Python: Black-Scholes and Greeks, an
implied-vol solver, binomial and trinomial trees, a Crank-Nicolson PDE solver,
Monte Carlo with variance reduction, and implied-vol surfaces built from live SPY
quotes: de-Americanized with a tree, fitted with arbitrage-free SVI per expiry, SSVI
and eSSVI surfaces, and turned into Dupire local vol. Heston is priced through its
characteristic function (COS, Carr-Madan and Lewis) and calibrated to the same
quotes. SABR, Heston Monte Carlo and hedging simulators come next.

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

eSSVI and Heston:

```python
from vollab import essvi, heston
from vollab.heston import Heston

ext = essvi.fit(smiles, fits)  # (theta, psi, rho) per expiry, free of static arbitrage
ext.w(k=-0.1, T=0.5)

h = Heston(v0=0.0175, kappa=1.5768, theta=0.0398, xi=0.5751, rho=-0.5711)
h.price(100.0, [90.0, 100.0, 110.0], T=1.0)  # COS, undiscounted calls on F = 100
# array([12.70953177,  5.78515543,  1.787135  ])
heston.model_vols(h, 100.0, [90.0, 100.0, 110.0], T=1.0)
# array([0.17258899, 0.14513964, 0.1283755 ])
heston.calibrate(smiles)  # one Heston for every expiry, fitted between 5 and 95 delta
```

`python examples/spy_smile.py`, `python examples/convergence.py`,
`python examples/spy_svi.py`, `python examples/spy_essvi.py` and
`python examples/spy_heston.py` redraw the charts. The SPY ones take 50 to 80 seconds
each, most of it de-Americanizing 5,000 strikes three times (bid, mid, ask).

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

**eSSVI.** SSVI has one rho for the whole surface. Hendriks and Martini let rho
depend on the expiry and write each slice in terms of theta, psi = theta phi and rho:
w(k) = (theta + rho psi k + sqrt((psi k + theta rho)^2 + theta^2 (1 - rho^2))) / 2.
A slice has no butterfly arbitrage when psi (1 + |rho|) <= 4 and
psi^2 (1 + |rho|) <= 4 theta (Gatheral and Jacquier). Two consecutive slices have no
calendar arbitrage when psi_i >= p psi_{i-1}, with
p = max((1 + rho_{i-1}) / (1 + rho_i), (1 - rho_{i-1}) / (1 - rho_i)), and
psi_i / theta_i <= psi_{i-1} / theta_{i-1}. Mingone turned those conditions into a
box. The free coordinates are rho_i in (-1, 1), theta_1 > 0,
a_i = theta_i - p_i theta_{i-1} >= 0 and c_i in [0, 1], where c_i puts psi_i between
its lower bound and an upper bound that also looks ahead, so later slices always have
room. `essvi.build` maps a point of the box to a surface and `to_free` maps back, so
the fit is one bounded least squares over all 3N coordinates. Between expiries theta,
psi and rho psi are interpolated linearly in T. Before the first expiry the first
slice is scaled down towards zero, and after the last one theta grows at the last ATM
vol with psi and rho frozen. The tests draw random points of the box and check
g(k) >= 0 and dw/dT >= 0 on a dense grid, between the knots as well as on them.

The fit minimizes the vol error weighted by one over the bid/ask spread in vol, and
starts from the SSVI fit, which is a point of the box. On SPY's closing quotes on
2026-10-22 it brings the median per-expiry error from 1.83 to 1.30 vol points and
does better on 24 of 28 expiries. The four it loses all stop at k >= -0.41 while their
neighbours are quoted down to k = -1.1 to -2.4, and the calendar conditions tie them
to those neighbours. I expected rho to get more negative at the short end, and it
didn't: fitted rho stays between -0.48 and -0.64 with no clear trend. The extra skew
comes from phi instead, 9 to 30% above the SSVI power law. The steep put wing on
8 to 30 day expiries is still beyond what this family can draw.

![SSVI and eSSVI](docs/spy_essvi.png)

**Heston and Fourier pricing.** With X = ln(F_T / F), Heston's characteristic
function is exp(C + D v0) with closed-form C and D. The textbook form takes a complex
log whose argument winds around the origin. For Fang and Oosterlee's parameters at
T = 10 it first jumps at u = 0.76, by up to 1.6. `Heston.cf` uses the equivalent form
from Albrecher et al. ("the little Heston trap"), which stays on the principal
branch, and a test checks both. `fourier` has three pricers that take any
characteristic function:

- `lewis`: one integral per strike along Im u = -1/2, with adaptive quadrature. It
  takes 1.4 ms per strike and serves as the reference.
- `carr_madan`: the damped call price on an FFT grid of 4096 log-strikes, Simpson
  weights, cubic interpolation. 1000 strikes take 0.9 ms, accurate to about 3e-7. The
  damping alpha = 1.5 needs E[S_T^2.5] to be finite. Heston moments explode at a
  finite time, and with xi = 1, rho = 0.3 and T = 5 they already have, so the price
  comes out 13 off.
- `cos`: Fang and Oosterlee's cosine expansion of the density on [a, b]. Puts are
  priced directly and calls by parity, so the payoff coefficients stay bounded. The
  error falls exponentially in N.

Fang and Oosterlee size [a, b] from the cumulants: c1 +- L sqrt(c2 + sqrt(c4)) with
L = 12. I derived c2 myself, as Var(I)/4 + E[I] - Cov(I, M) with I the integrated
variance and M the martingale part of X, because the expression I first copied went
negative for some parameters. The tests check c1 and c2 against finite differences
of log cf. c4 comes from a fourth difference of log cf. It matters: without it the
range at T = 1 is about +-2.1, too narrow for Heston's exponential left tail, and the
ATM price is off by 4e-5 no matter how large N gets. With it, `Heston.price` (N = 512)
gives 5.7851554340 and 22.3189457912 for Fang and Oosterlee's T = 1 and T = 10 cases
(published: 5.785155450 and 22.318945791475), matches NAG's 7.2743 with r = 2.5%, and
prices 1000 strikes in 16.5 ms. COS also agrees with Lewis to 1e-9 at N = 2048 for
four parameter sets, including rho = -0.95 and xi = 1. A 100k-path Euler simulation
lands within four standard errors. As xi goes to zero the price tends to
Black-Scholes at the average variance, and the gap halves each time xi does.

**Heston on SPY.** `heston.calibrate` fits (v0, kappa, theta, xi, rho) to every
expiry at once by bounded least squares on the vol error, again weighted by one over
the spread, using only quotes between 5 and 95 delta. Model vols come from COS prices
of the out-of-the-money option, inverted with the same normalized solver as `iv`. On
the 2026-10-22 close it takes 2.1 seconds and gives v0 = 0.0276, kappa = 3.55,
theta = 0.0505, xi = 1.48 and rho = -0.67. That makes 2 kappa theta - xi^2 = -1.83,
far from the Feller condition, which is usual for an index. On an earlier snapshot
the same day, five different starting points ended within 0.02% of the same cost,
with kappa between 3.74 and 3.79 and xi moving with it: the flat valley Heston fits
are known for. Inside the band the per-expiry error is 0.17 to 0.87 vol points.
Outside it the model gives up. At the lowest 8-day strike, 31% below the forward,
it has 42% vol where the market has 83%. One diffusive variance factor can't build
that much skew in a week, which is the usual argument for jumps or rough
volatility. On
synthetic Heston smiles the calibration recovers the parameters to 1e-4, and still
does with every vol outside the band halved.

![Heston on SPY](docs/spy_heston.png)

## Data

Market data goes into `data/` (gitignored). `chains.fetch_cboe` downloads from
`cdn-api.cboe.com` (no key; quotes are delayed about 15 minutes) and keeps every
snapshot under its quote time. `rates.bill_curve` downloads the Treasury's daily
bill-rate CSV for the year. Tests use small trimmed copies in `tests/data/` and
never touch the network.

## License

MIT
