# The SPY surface

## Forwards and rates

For European options, a straight-line fit of C - P = D(F - K)
gives both F and D. On SPY the same fit returned D > 1, a negative rate. In-the-money
American puts carry early-exercise value, which tilts the C - P line. So
`surface` takes the rate from the Treasury bill curve and the forward from the
strikes where |C - P| is smallest, as in the VIX methodology. Near the money, the
vols then agree with CBOE's own to about 0.2 vol points.

## Arbitrage checks

`butterfly_violations` and `call_spread_violations` take bid
and ask (as undiscounted call prices) and flag only what could actually be traded:
a butterfly bought at the asks for a credit, or a call spread outside [0, width]. On
the SPY snapshot, the mid curve breaks convexity at 552 of 5004 strikes, nearly all
in the far put wing where quotes sit at the one-cent tick. At executable prices
there are none.

## De-Americanization

An American quote is turned into the European price with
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

![call/put gap](img/deamerican.png)

What's left grows with maturity too, which points at the inputs rather than the
tree. The rate comes from Treasury bills, the financing rate implied by the options
is probably higher, and SPY's dividends are discrete while the tree uses a
continuous yield. The forwards come out with an implied dividend yield near zero
on the long expiries. Estimating the rate jointly from de-Americanized parity was
unstable on SPY (it ran off to 20%), so the bill rate stays.

## SVI

Raw SVI is w(k) = a + b(rho(k - m) + sqrt((k - m)^2 + sigma^2)) in total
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

![SVI and SSVI fits](img/spy_svi.png)

## SSVI

w(k, theta) = theta/2 (1 + rho phi k + sqrt((phi k + rho)^2 + 1 - rho^2))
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

## Local vol

In total-variance coordinates Dupire's formula is
sigma_loc^2(k, T) = (dw/dT) / g(k), with the same g as the butterfly check.
`local_variance` takes any w(k, T) and uses finite differences. The tests compare
it with Dupire's formula in call prices, 2 dC/dT / (K^2 d2C/dK^2), to 1e-4, and run
a Monte Carlo of dY = -v/2 dt + sqrt(v) dW under the extracted local variance: it
reprices the input SSVI smile within the Monte Carlo error. On the SPY surface the
local-vol skew at the money is 1.8 to 2.3 times the implied skew, close to the
short-maturity rule of two.

## eSSVI

SSVI has one rho for the whole surface. Hendriks and Martini let rho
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

![SSVI and eSSVI](img/spy_essvi.png)

## Risk-neutral density and moments

Breeden and Litzenberger: the density of S_T is
d^2C/dK^2 divided by the discount factor. `rnd.from_calls` takes the second difference of
listed call prices on any strike grid. `rnd.density` takes a smile w(k) and works in log
strike, where the density of x = ln(S_T/F) is exp(-x) (c'' - c') for the normalized call c;
it matches SVI's closed form through Gatheral's g(k) to 5e-5.

Moments come from Carr and Madan's spanning formula around the forward. With
H(S) = ln(S/F)^j, a payoff of x^j is a strip of out-of-the-money options with weights
H''(K), so

    E[x^j] = int (j (j - 1) x^(j-2) - j x^(j-1)) exp(-x) p(x) dx

with p the OTM price over F. These are Bakshi, Kapadia and Madan's (2003) volatility, cubic
and quartic contracts, except that the mean comes exactly from the log contract (j = 1)
instead of their fourth-order expansion of mu. `rnd.log_moments` integrates quotes on any
strike grid with the trapezoid rule, and `rnd.smile_moments` integrates a smile out to 12 ATM
standard deviations. On Heston (v0 = 0.04, kappa = 1.5, theta = 0.05, xi = 0.6, rho = -0.7,
six months) the spanned moments match the cumulants of the characteristic function: mean
and variance to 1e-5 relative, skewness (-1.74) to 1e-4, kurtosis (8.35) to 1e-3. The
cumulants come from `fourier.cumulants`, which takes Cauchy's integral of the cumulant
generating function ln E[exp(z x)] around a circle of radius 0.25 with 64 points.

![SPY density](img/spy_density.png)

On the 2026-11-07 SPY chain the moments read off the quoted strikes alone form a sawtooth.
The 10 to 12 day weeklies have puts only down to k = -0.08 and give skewness between -0.81
and -1.05 and kurtosis near 3. The 13 day expiry has puts down to k = -0.73 and gives
skewness -4.54 and kurtosis 46.7. The same SVI fit integrated over each expiry's quoted range
reproduces the quoted numbers (within 0.1 of skewness on most expiries), so the jumps come
from where the strikes stop, not from noisy quotes: the truncation bias Jiang and Tian
(2007) measured for the VIX. Integrated out to 8 ATM standard deviations on every expiry
the skewness sits between -3.4 and -2.5 beyond two weeks and the kurtosis between 12.6 and
20.6. That smoother curve is the SVI wing talking, though. Widening the cut on the 27 day
expiry from 12 to 20 standard deviations moved its skewness from -3.86 to -4.25: with linear
wings the left tail of x is exponential, and the far wing is extrapolated, not quoted.

## Local vol from SVI slices

The eSSVI miss above is a shape problem: one rho and a
power law in theta for the whole surface cannot follow a 27-day smile whose put wing is
steeper than its neighbours'. `slices.SliceSurface` keeps one raw SVI slice per expiry and
builds the surface between them the way Gatheral and Jacquier (2014) suggest, by
interpolating call prices at fixed forward log-moneyness,
c(k, T) = a c(k, w_i(k)) + (1 - a) c(k, w_(i+1)(k)) with a linear in T, and scaling total
variance in proportion to T before the first slice and after the last. If the slices are
butterfly-free and ordered (w_i <= w_(i+1) everywhere), every interpolated slice is a
mixture of arbitrage-free prices and dc/dT >= 0, so Dupire's local variance is
non-negative. It is computed in closed form instead of by differences, because the
finite-difference version is 0/0 in the wings the PDE grid reaches:

    sigma_loc^2 = 2 (c_(i+1) - c_i) / (T_(i+1) - T_i) / (e^k (a p_i + (1 - a) p_(i+1))),

with p_i the SVI density in log-moneyness, so the denominator never cancels; the OTM Black
price uses erfcx and e^k phi(d2) = phi(d1) so it keeps full relative precision 30
standard deviations out. Before the first slice it reduces to Gatheral's
(dw/dT) / g(k, w). The analytic form matches finite differences to 5e-4 relative, and the
local vol PDE reprices the interpolated surface to 1e-3 at 80, 100 and 120 strikes between
and on slices out to a year.

Ordering is the hard part. Fitted one at a time, 13 of the 19 consecutive SPY pairs cross,
all of them in the wings beyond the quotes: the 10-day expiry only has strikes within 7% of
the forward, so its extrapolated wings are arbitrary. Fitting forward with a floor at the
previous slice dragged those wings into later expiries (up to 12 vol points RMSE at 12 and
13 days in the first run). `slices.fit` goes the other way, since longer expiries have the
wider strike ranges (down to a third of the forward from 132 days on): the longest expiry
is fitted freely, and each shorter one is capped by the slice after it on |k| <= 3
(`svi.fit(..., below=...)`). The cap is a penalty fit (least squares on
the quotes plus a hinge on cap violations and on g < 1e-4) with the penalty weight raised
from 1e-4 to 1e6 times the largest quote weight. Starting stiff converges to a poor
local minimum (cost 4,496 against 7.2 on the 12-day slice). SLSQP with the cap as 1,601
inequality constraints stalled at the start point.

![SPY local vol from SVI slices](img/spy_slice_barriers.png)

`examples/spy_slice_barriers.py` fits both surfaces to the 20 SPY expiries under six
months (2026-11-07). The slices fit inside 0.07 to 0.79 vol points RMSE between 5 and 95
delta, eSSVI 0.79 to 2.29, and the smallest gap between consecutive slices is -6e-8 in total
variance. Run through the local vol PDE, the 27-day vanillas come out at:

| strike | call delta | market | eSSVI local vol | slice local vol |
|---|---|---|---|---|
| 660 | 0.90 | 33.00 | 35.57 | 33.34 |
| 705 | 0.75 | 25.48 | 27.19 | 25.03 |
| 739 | 0.50 | 19.87 | 19.76 | 19.50 |
| 762 | 0.25 | 16.26 | 15.42 | 16.51 |

The slice local vol reprices its own slice to 0.002 points on a finer grid, so the 0.37 at
the money is the SVI slice missing the mid there, inside its 0.34 RMSE. Across expiries,
with daily fixings (undiscounted probabilities):

| days | DNT 5%, BS | eSSVI | slices | down one-touch 95%, BS | eSSVI | slices |
|---|---|---|---|---|---|---|
| 9 | 0.825 | 0.831 | 0.834 | 0.075 | 0.131 | 0.136 |
| 20 | 0.536 | 0.618 | 0.578 | 0.209 | 0.232 | 0.227 |
| 27 | 0.414 | 0.516 | 0.457 | 0.269 | 0.265 | 0.268 |
| 47 | 0.203 | 0.292 | 0.246 | 0.393 | 0.337 | 0.353 |
| 69 | 0.099 | 0.139 | 0.128 | 0.465 | 0.395 | 0.405 |
| 104 | 0.032 | 0.050 | 0.041 | 0.535 | 0.438 | 0.468 |

eSSVI puts the 5% double no-touch 4 to 6 cents on the dollar above the slices from 20 to
47 days. Its local vol is higher on the put side but dips just above spot (13.0%
against 15.1% at k = 0.03 on 27 days, top right in the chart), so the upper barrier is hit
less often. The one-touch differences between the two surfaces are at most 3 cents.
Black-Scholes at the ATM vol is off by up to 7 cents in both directions: it underprices the
touch at 9 days, where the implied vol at the 95% strike is far above ATM, and overprices
it from 47 days on.

## Interactive surface

`docs/img/spy_surface.html` is one self-contained page (1.4 MB of data
plus plotly.js from a CDN) written by `examples/spy_surface_page.py` through `viewer.py`. A
session picker runs over every cached SPY snapshot, the last one per trading session (eight
between 19 Oct and 17 Nov 2026). Each session shows a 3D surface with the mid quotes on it,
switchable between the SVI slices, one eSSVI surface fitted to all expiries, and Dupire
local vol on the slices, plus a smile panel with a slider over expiries (bid/ask band, mid,
SVI slice and eSSVI dashed). The slider keeps its tenor when the session changes. The grid
stops at the 5 and 95 delta quotes of each expiry, interpolated in T, since past the last
quote the short slices are extrapolation: on the 9-day slice the call wing local vol reached
10,000% before the mask. The largest gap between the slice and eSSVI surfaces inside the
quotes is 2.5 to 2.8 vol points in October and 4.4 on 6 November, after the 4.4% drop. Local
vol has ridges at every slice expiry, which is what price interpolation linear in T between
slices does: dC/dT jumps at each knot, so local variance is piecewise smooth in T, not
smooth. Building the page takes 50 to 100 s per session. Clone the repo and open the file in a browser.

---

[All write-ups](README.md) · Next: [Heston](heston.md)
