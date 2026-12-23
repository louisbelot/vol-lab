# SPX and VIX together

## The joint SPX/VIX calibration problem

A VIX option expiring at T pays on VIX_T^2 = (1/D) int_T^{T+D} xi_T(u) du with D = 30
days, so pricing it under a model needs the law of the forward variance curve at T, not a
path simulation. `vixmodel.py` gets that law exactly for each model family here.

- Heston: E_T[v_u] is affine in v_T, so VIX_T^2 = theta + (v_T - theta)(1 - e^{-kappa D})/(kappa D),
  and v_T is a scaled noncentral chi-square. The law uses 4,000 equal-probability bins with
  each node at the bin's conditional mean, from the identity
  E[X; X <= x] = k F_{k+2}(x) + lambda F_{k+4}(x). That keeps E[VIX^2] exact. Futures and
  calls match direct integration against the density to 2e-6.
- Bergomi with any kernel K (one or two exponential factors, rough, path-dependent):
  log xi_T(u) - log xi_0(u) = int_0^T K(u - s) dW_s minus half its variance, a Gaussian
  process in u. On 16 Gauss-Legendre nodes per piece of the window (split where the
  stepped forward variance curve jumps) its covariance comes from one vector quadrature.
  Exponential kernels give rank one or two, which gets a tensor Gauss-Hermite rule. The
  rough kernel is full rank and gets scrambled Sobol with antithetics. Covariances match
  the exponential closed forms to 1e-10 and the rough diagonal eta^2((a+T)^{2H} - a^{2H})
  to 1e-8, and the one-factor law matches an exact OU sample within Monte Carlo error.
- Quintic OU: vol is sqrt(xi_0(t)) p(X_t) / sqrt(E p(X_t)^2) with
  p(x) = a0 + a1 x + a3 x^3 + a5 x^5 and X an OU process with mean reversion
  (1/2 - H)/eps and vol eps^{H - 1/2}. Conditional on X_T, X_u is Gaussian, so VIX_T^2 is a
  degree 10 polynomial in X_T. Eight Gauss-Hermite nodes do the inner expectation exactly
  and 400 do the outer one. A test checks it against the paper's binomial expansion to 1e-10.

Every law reproduces E[VIX_T^2] = (1/D) int xi_0 to 1e-10 (1e-3 for rough Bergomi under
QMC), and Heston's VIX smile slopes down, as it should for a square-root process.

On the 6 November 2026 close, Heston, rough Bergomi and two-factor Bergomi were calibrated
to SPX alone (monthlies at 14, 42, 70 and 105 days, inside 5 to 95 delta, forward variance
from the monthly SPX strip), and the quintic OU to both markets: the same four SPX slices,
the VIX smiles for 18 November, 16 December and 20 January between 0.8 and 2.5 times the
forward, and the VIX futures. Its free parameters are rho, H, a0, a3 and a5 (a1 = 1, eps =
1/52), plus a multiplicative factor on each forward variance knot under the VIX windows.
SPX goes through the paper's turbocharged Monte Carlo: exact OU steps jointly drawn with
the Brownian increment, then the mixed estimator conditional on W.

| | Heston | rough Bergomi | two-factor Bergomi | quintic OU, joint |
|---|---|---|---|---|
| SPX vol RMSE, 14 / 42 / 70 / 105 days | 0.75 / 0.39 / 0.21 / 0.29 | 1.15 / 0.49 / 0.37 / 0.42 | 0.97 / 0.40 / 0.33 / 0.29 | 2.77 / 2.72 / 2.69 / 2.73 |
| VIX future 18 Nov (market 23.76) | 21.02 | 23.12 | 23.08 | 23.47 |
| VIX future 16 Dec (market 22.16) | 19.56 | 19.57 | 20.55 | 22.73 |
| VIX future 20 Jan (market 22.05) | 19.20 | 17.94 | 19.88 | 21.68 |
| VIX smile RMSE, three expiries | 91 / 44 / 22 | 60 / 71 / 67 | 55 / 45 / 36 | 8.1 / 3.9 / 4.8 |

All RMSEs are in vol points. The three SPX-only models fit SPX to within half a point past
two weeks and miss the VIX market the way Guyon describes. Their VIX at-the-money vol is far
too high (rough Bergomi prices the December VIX smile at 193% to 198% across strikes
against 106% at the money in the market), so their VIX futures sit 0.6 to 4 points under the market for the
same E[VIX^2]. Rough Bergomi's VIX is close to lognormal and its smile has almost no slope.
Heston's slopes the wrong way. The quintic OU gets the upward VIX smile, its level and the
futures to within 0.6, but it pays on SPX: its at-the-money SPX vol sits about 3 points
under the market from 42 days on. Raising the forward variance would fix that and push
its VIX futures further above the market. The fitted model has rho = -0.815, H = 0.174,
a = (1.04, 1, 0, 0.88), with knot factors 1.12, 0.99, 1.16, 1.05. In an earlier setup
that also freed the knot past the last VIX window, three different starts (the two
parameter sets in the paper and a third) landed on the same minimum to three decimals. eps cannot be
freed alongside the a's: rescaling X by c and a_k by c^{-k} gives the same model, so only
the mean reversion (1/2 - H)/eps is identified, which is why the paper fixes eps. A test
checks that the two parameterizations give identical VIX laws and identical paths.

![SPX and VIX smiles under four models](img/spx_vix_joint.png)

## Two-factor rough Bergomi on SPX and VIX

`rbergomi2.py` is the two-factor rough Bergomi of Jacquier, Muguruza and Pannier (Rough
multifactor volatility for SPX and VIX options, 2021), on a forward variance curve:

v_t = xi_0(t) [chi E(nu W^1_t) + (1 - chi) E(eta (rho W^1_t + sqrt(1 - rho^2) W^2_t))]

with E the Wick exponential, W^i_t = sqrt(2H) int_0^t (t - s)^{H - 1/2} dW^i_s two
independent Volterra processes sharing one H, and dB = rho1 dW^1 + rho2 dW^2 + rho3 dW^3 for
the spot. The sqrt(2H) is this repo's convention, so nu and eta read like the one-factor eta.
The variance is a mixture of two lognormals, which is what gives VIX an upward smile: the
nu factor can explode while the eta factor stays calm. chi = 1 is rough Bergomi with eta = nu
and rho = rho1, and a test checks that path by path against `rbergomi` on the same seed.

SPX goes through the hybrid scheme twice and the mixed estimator: given W^1 and W^2, log S_T is
Gaussian with variance (1 - rho1^2 - rho2^2) int v, and int sqrt(v) (rho1 dW^1 + rho2 dW^2) is a
martingale with quadratic variation (rho1^2 + rho2^2) int v, so the one-factor estimator and its
control variate carry over with rho = sqrt(rho1^2 + rho2^2). The calibration uses the plain
conditional price without the control variate. The control variate coefficient is a regression
on the paths and has an on/off switch, so the price it gives is not a smooth function of the
parameters, and least squares stalled on it. VIX_T needs both Gaussian vectors on the window
nodes. They are independent with the same covariance, so one Cholesky factor serves both.

Checks: E[v_t] = xi_0(t) on 100,000 paths, mixed against plain Monte Carlo within 4 standard
errors with under 0.6x the error bars, E[VIX_T^2] equal to the window average of the curve to 1e-3,
and the short-time ATM VIX vol of the paper's Proposition 4.5,
D^{H - 1/2} / (2H + 1) sqrt(2H) sqrt((chi nu + (1 - chi) eta rho)^2 + (1 - chi)^2 eta^2 (1 - rho^2)),
matched to 0.5% at T = 1e-6. That last check turned up a quadrature limit. With 8
Gauss-Legendre nodes the window integral of (u - s)^{H - 1/2} misses by 2.5% as T goes to 0,
because the integrand is singular at the start of the window. The error falls like n^{-1.2}
(1.2% at 16, 0.5% at 32, 0.2% at 64). At T = 1e-3 and beyond, 8 and 64 nodes agree to 0.3% in
vol and 1e-6 in the future, so the default stays at 8.

`joint.fit_rough2` fits it to SPX smiles, VIX smiles and VIX futures the same way as
`fit_quintic`: the four SPX monthlies inside 5 to 95 delta (every fourth strike, 20,000 paths,
96 steps), the first three VIX expiries between 0.8 and 2.5 times the forward, the futures
from put-call parity, and a factor on each strip forward variance knot under the VIX windows.
Any parameter can be held, so the one-factor model is the same fit with chi = 1, rho = 1 and
b = 0 held.

The spot loadings are written as rho1 and rho2 = b sqrt(1 - rho3_min^2 - rho1^2), so a box on
b keeps the spot's own noise rho3 = sqrt(1 - rho1^2 - rho2^2) above a floor `rho3_min`
(0 by default). The second factor can have its own roughness: `RoughTwoFactor(H2=...)`
simulates W^2 with H2 instead of H, and the Wick correction of the eta factor becomes
rho^2 Var(W^1_t) + (1 - rho^2) Var(W^2_t). Leaving H2 unset ties it to H.

### The Jacobian

The fit used to take its Jacobian from finite differences, one full SPX and VIX pricing per
parameter and per knot. It now comes from the same paths as the prices.

On the SPX side the conditional price is an average of Black(x, k, w) over paths, with
x = int sqrt(v) dM - rho_s^2 / 2 int v and w = (1 - rho_s^2) int v, where dM = rho1 dW^1 +
rho2 dW^2 and rho_s^2 = rho1^2 + rho2^2. Every parameter except rho1 and rho2 moves the price
only through the variance path, so

dP/dtheta = E[ Black_x (int dv/dtheta dM / (2 sqrt v) - rho_s^2 / 2 int dv/dtheta)
             + Black_w (1 - rho_s^2) int dv/dtheta ],

and dv/dtheta is explicit for nu, eta, rho and chi. The forward variance curve enters as
v_t proportional to xi_0(t), so each step's log curve derivative is v_t itself, and the knot
columns are sums over the steps in each piece. rho1 and rho2 enter x and w directly.

H needs dW^i_t/dH. In the hybrid scheme the Volterra path is sqrt(2H) (L10 z0 + L11 z1 +
sum_j g_j(H) dW_{t-j}), linear in the normals with coefficients that depend on H through
the 2x2 near-field Cholesky factor, the far-field kernel g and the scheme variance. Those
coefficients are differentiated by the complex step, f'(H) = Im f(H + ih) / h with h = 1e-30,
which is exact to machine precision because the coefficient formulas are analytic in H. One
more FFT convolution per factor then gives the path derivative. The VIX side does the same
on the Gaussian window vectors: dVIX^2/dtheta from the two Wick exponentials, with the window
Cholesky factor differentiated in H by a central difference (it comes from a numerical
quadrature, but it is a deterministic matrix, so no path crosses a strike).

Checks: SPX gradients against central differences on common random numbers to 1e-5 relative
in H, H2, nu, eta, rho, chi, rho1, rho2 and each curve piece; the gradient prices equal
`smooth_iv` to 1e-13; with nu = 0 and no spot loading it reduces to Black-Scholes, where the
curve sensitivities sum to sigma / 2. VIX: future and smile Jacobians against bumps to 1e-5.
The chain from (rho1, b) to (rho1, rho2) is checked against differences. On synthetic data the
fit recovers all eight parameters and two curve knots, with H2 = 0.3 against H = 0.12, to 1e-9
in 6 seconds, where the same fit by differences reaches 1e-6 in 28 seconds.

On the 6 Nov close the two-factor fit took 75 seconds with the pathwise Jacobian and 328
seconds by differences (33 and 36 evaluations, the same cost to eight digits and parameters
within 1e-4). The one-factor fits take about a minute.

`examples/spx_vix_rough2.py` runs three versions on the two closes where SPX and VIX options
were cached together (about 8 minutes), scored on 200,000 fresh paths: rough Bergomi, the
two-factor model with one H, and the two-factor model with H2 free and rho3 >= 0.1.

| | rough Bergomi, 6 Nov | two-factor, 6 Nov | rough Bergomi, 13 Nov | two-factor, 13 Nov |
|---|---|---|---|---|
| H | 0.016 | 0.052 | 0.014 | 0.051 |
| nu / eta | 4.18 | 6.87 / 1.70 | 3.72 | 6.35 / 1.89 |
| chi, rho | | 0.54, -0.61 | | 0.41, -0.85 |
| rho1, rho2 | -0.999 | +0.611, -0.790 | -0.999 | +0.845, -0.535 |
| SPX vol RMSE (mean of four) | 4.18 | 2.82 | 2.27 | 1.53 |
| VIX smile RMSE, three expiries | 40.9 / 26.2 / 21.0 | 2.2 / 3.2 / 2.8 | 67.2 / 32.2 / 25.6 | 9.2 / 4.7 / 7.0 |
| VIX futures miss | -1.25 / +0.02 / +0.03 | -0.14 / +0.27 / -0.09 | +0.71 / -0.10 / -0.03 | +1.20 / -0.06 / -0.39 |

![rough Bergomi and two-factor rough Bergomi on SPX and VIX](img/spx_vix_rough2.png)

The one-factor model, fitted to both markets, goes where the SPY fit with VIX options went:
H to 0.015, rho to its bound, the front knot raised 2.0 times on 13 Nov and to the bound of
e = 2.72 on 6 Nov, and a VIX smile that is still flat and 20 to 70 points off. The second
factor fixes the VIX side, with all three 6 Nov VIX smiles within 2.2 to 3.2 vol points,
better than the quintic OU on the same day (8.1 / 3.9 / 4.8), at an SPX cost of 2.8 vol
points against 2.7 for the quintic. The fit sorts the factors by job. The spot's
correlation with the eta factor's driver, rho rho1 + sqrt(1 - rho^2) rho2, is -1.00 on both
days, so that factor makes the SPX skew. The nu factor has a positive spot correlation
(+0.61 and +0.85), so it makes the VIX upside without steepening SPX. That is the
decoupling the paper argues for.

The earlier version of this fit had nu at its bound of 6 on both days. With the bound at 10,
nu settles at 6.9 and 6.4, and the errors drop a little (SPX 2.96 to 2.82 and 1.62 to 1.53,
VIX on 6 Nov from 3.5 / 3.3 / 2.5 to 2.2 / 3.2 / 2.8). The spot still has almost no noise of
its own: rho3 is 0.05 on 6 Nov and under 0.01 on 13 Nov. The third model holds rho3 at 0.1
or more and frees H2, and it ends at or near the floor both days with SPX errors of 2.83 and 1.63
against 2.82 and 1.53. One more parameter does not buy back the floor, so the 0.1 points on
13 Nov is roughly what keeping some spot noise costs.

A separate H for the second factor does not help either. It lands at 0.050 against 0.052 on
6 Nov and at 0.029 against 0.054 on 13 Nov, so the second factor gets rougher, not smoother.
Romer (2022) found classical, non-rough two-factor models largely solve the joint SPX and
VIX problem; in this parametrization the data push both factors rough. The SPX smiles are still too flat from
41 days on (the put wing 2 to 4 points under the market, the call wing above it), and the
13 Nov front VIX expiry, five days out, gives up 1.2 points on the future to get the smile.

## Classical two-factor Bergomi on SPX and VIX

Romer (2022) found that classical, non-rough two-factor models fit SPX and VIX jointly about
as well as their rough counterparts. The rough fit above pushes both of its factors rough,
so `bergomi2f.py` adds a classical model to test that on the same two closes: Bergomi's
two-factor model (Smile dynamics III, 2008) with two Ornstein-Uhlenbeck factors, each with its
own Brownian motion,

xi_t(u) = xi_0(u) exp(omega x_t(u) - omega^2 / 2 Var x_t(u)),
x_t(u) = alpha [(1 - theta) e^{-k1 (u - t)} X^1_t + theta e^{-k2 (u - t)} X^2_t],
dX^i = -k_i X^i dt + dW^i, d<W^1, W^2> = rho12 dt,

with alpha = ((1 - theta)^2 + theta^2 + 2 rho12 theta (1 - theta))^{-1/2}, so omega is the
instantaneous lognormal vol of every forward variance. The spot correlates rho1 with W^1 and
rho2 with W^2. In the basis (W^1, W^perp) with W^2 = rho12 W^1 + sqrt(1 - rho12^2) W^perp the
spot loads rho1 on W^1 and (rho2 - rho12 rho1) / sqrt(1 - rho12^2) on W^perp, and the model
checks that the 3x3 correlation matrix is positive semi-definite.

Simulation is exact on the grid. Over one step, (dW, int e^{-k1 (t + dt - s)} dW_s,
int e^{-k2 (t + dt - s)} dW_s) is Gaussian with covariance (1 - e^{-(a + b) dt}) / (a + b) for
rates a, b in (0, k1, k2), so one 3x3 square root for W^1 and one 2x2 for W^perp give the OU
innovations and the Brownian increments the spot needs, and `scipy.signal.lfilter` runs the
AR(1) recursion along the paths. SPX smiles use the same conditional estimator as the rough
models. The pathwise gradient follows the rough one: omega, theta and rho12 move the
variance path through explicit derivatives of alpha, the loadings and the Wick term
(rho12 also moves X^2 through its innovations), rho1 and the W^perp loading enter the
conditional log forward directly, and the curve enters as v_t itself. k1 and k2 change the
square roots of the step covariance, so the fit takes those two columns by one-sided
differences on the same seed, and the VIX block by differences of the quadrature below,
which is deterministic.

### VIX by quadrature

The model is Markov in (X^1_T, X^2_T), so VIX_T^2 = (1 / D) int_T^{T + D} xi_T(u) du is a sum
over window nodes of A_u exp(B1_u z1 + B2_u z2) for two independent standard normals. With
the Cholesky order (z1, z2) every B2_u is non-negative, so for fixed z1 the VIX is increasing
in z2. A call is then

E[(VIX - K)^+] = E_z1[ int_{z*(z1)}^inf (VIX(z1, z) - K) phi(z) dz ],

where z*(z1) solves VIX = K (bisection, 64 steps) and the inner integral is Gauss-Legendre on
[z*, 10]. The kink sits at the lower limit, so neither rule sees it, and the outer integral
over z1 is Gauss-Hermite on a smooth function. The future is the call at K = 0 and puts come
from parity, which then holds to 1e-14. At theta = 0 every B2_u is zero, the kink moves into
the outer variable, and the first version gave wavy smiles (1e-4 error in price). Rotating
(z1, z2) so the inner axis points along the A-weighted mean loading fixes that whenever all
loadings project positively on it, which covers theta = 0 and theta = 1.

Accuracy against a 160 x 160 reference, 15 strikes from 0.8 to 2.5 times the future (error
relative to the future):

| nodes per axis | max error | time for 15 calls |
|---|---|---|
| 16 | 1.2e-7 | 2.5 ms |
| 24 | 4.8e-10 | 4.1 ms |
| 32 | 1.8e-12 | 6.2 ms |
| 48 (default) | 4e-16 | 11.8 ms |
| Sobol, 2^16 points | 4.7e-6 | 15 ms |
| Sobol, 2^20 points | 3.3e-7 | 252 ms |

Kyakutwika, Alfeus and Schlogl (2025, arXiv 2506.23409) call quadrature too slow for
calibrating two-factor Bergomi to VIX options and use quantisation instead. Splitting at the
kink is what makes quadrature cheap here.

Checks: E[VIX_T^2] from the coefficients equals the window average of the curve to 1e-13; the
quadrature matches 2^18 Sobol points to 1e-6; with rho12 = 1 both factors share one Brownian
motion and the model is the sum-of-exponentials kernel of `bergomi.TwoFactor`, where the
future matches `vixmodel.volterra` to 1e-12 and the smile to 0.3 vol points (the Volterra
law prices a kinked payoff on a 400 x 400 Gauss-Hermite grid, so the gap is on its side),
and SPX smiles match `bergomi.smile` within Monte Carlo error. The first-order ATM skew,
omega alpha [(1 - theta) rho1 R(k1) + theta rho2 R(k2)] / (2 T^2) with
R(k) = T / k - (1 - e^{-kT}) / k^2, matches Monte Carlo to 5% at omega = 0.2 and T = 0.5. That
test first missed by 30%: on common random numbers the sample skewness of the paths adds the
same skew at every omega, so the test subtracts the omega = 0 run on the same seed. The
pathwise SPX gradient matches central differences to 1e-6 relative in every parameter and
curve piece, and the synthetic fit recovers omega, theta, rho12, rho1 and rho2 to 1e-3.

### Results

`examples/spx_vix_markov.py` fits the one-factor model (theta = 0), the two-factor model and
the two-factor rough Bergomi from the section above to the same quotes with the same settings
(four SPX monthlies, three VIX expiries, rho3 >= 0.1 for the classical ones). It then prices
the ATM skew (slope at k = 0 of a quadratic over 25 to 75 delta) on eleven SPX expiries from
7 days to a year, seven of them outside the fit.

| | 1F, 6 Nov | 2F, 6 Nov | 2F rough, 6 Nov | 1F, 13 Nov | 2F, 13 Nov | 2F rough, 13 Nov |
|---|---|---|---|---|---|---|
| omega (rough: nu / eta) | 10.0 | 10.0 | 6.87 / 1.70 | 10.0 | 10.0 | 6.35 / 1.89 |
| k1, k2 | 17.7 | 10.6, 0.99 | | 24.3 | 16.4, 0.99 | |
| theta, rho12 | | 0.24, -1.00 | | | 0.22, -1.00 | |
| SPX vol RMSE | 1.25 | 1.65 | 2.82 | 1.71 | 3.45 | 1.53 |
| VIX smile RMSE | 39.4 / 21.5 / 20.2 | 36.4 / 20.9 / 19.2 | 2.2 / 3.2 / 2.8 | 63.1 / 27.5 / 33.4 | 53.1 / 31.7 / 25.8 | 9.2 / 4.7 / 7.0 |
| fit time | 35 s | 132 s | 71 s | 42 s | 107 s | 53 s |

![classical and rough Bergomi fitted to SPX and VIX](img/spx_vix_markov.png)

On these two days the classical model does not solve the joint problem. Its VIX smiles are
nearly flat and 20 to 60 vol points off the market's upward smile, the second factor buys a
few points of that at the cost of SPX, and the fit runs to its bounds: omega at 10, k2 at 0.99
and rho12 at -1, with the factors loaded on the spot at -0.93 and +0.91 (6 Nov) and -0.99 and +0.99
(13 Nov). That is the
same split the rough fit found (one factor for the SPX skew, one with positive spot
correlation for the VIX upside), but inside one exponential it cannot make VIX convex. In
Bergomi's form VIX^2 is a window average of lognormals driven by the same two normals, so
log VIX stays close to Gaussian. The rough model's variance is a mixture
chi E(nu W^1) + (1 - chi) E(eta ...) of two lognormals, and the mixture is what bends the VIX
smile up.

The skew term structure goes the other way. The one-factor fit is within 10% of the market
ATM skew from 42 to 112 days on 6 Nov, where the rough fit is 30 to 40% too flat from 14 days
on. The classical front end is 13 to 36% too steep over the first three weeks, and past six months both classical fits
fall off faster than the market (the two-factor one turns negative past 280 days on 13 Nov,
from the rho12 = -1 corner).

Romer compared rough and classical models of the same structure, so the fair next test is a
mixture with OU kernels in place of the Volterra ones. The next section does that.

## Mixtures of lognormals on OU factors

Two classical mixtures live next to `TwoFactorBergomi` in `bergomi2f.py`.

`MixedBergomi` is Bergomi's mixed model (Smile dynamics III, 2008, and the two-factor form in
Kyakutwika, Alfeus and Schlogl 2025, arXiv 2506.23409): two exponentials of the same OU state,
with different vols of vol,

xi_t(u) = xi_0(u) [(1 - gamma) E(omega x_t(u)) + gamma E(omega2 x_t(u))],

where x_t(u) = alpha [(1 - theta) e^{-k1 (u - t)} X^1_t + theta e^{-k2 (u - t)} X^2_t] is the
state of the previous section and E the Wick exponential. gamma = 0 is `TwoFactorBergomi`, and
a test checks that VIX prices and SPX smiles agree to 1e-14 and 1e-13.

`OUMixture` is `rbergomi2`'s mixture with each Volterra kernel replaced by an OU one:

v_t = xi_0(t) [chi E(nu X^1_t) + (1 - chi) E(eta (rho X^1_t + sqrt(1 - rho^2) X^2_t))],

with dX^i = -k_i X^i dt + dW^i and independent W^1, W^2. It reuses the exact simulation of
`factors` with rho12 = 0. Each model supplies three things to the shared code: its instantaneous
variance, its VIX terms (weight and loadings of each exponential at time T), and the variance
path with its derivatives for the pathwise gradient (omega, omega2, gamma, theta, rho12 for the
mixed model, nu, eta, rho, chi for the OU mixture, plus the spot loadings and the curve). k1 and
k2 still go by differences on the same seed.

### VIX when the exponentials point in different directions

In the mixed model every exponential loads on (X^1, X^2) along the same direction, scaled by
omega or omega2, so the monotone axis of the previous section still exists. In the OU mixture
the second exponential loads rho X^1 + sqrt(1 - rho^2) X^2, and with rho < 0 the two point
partly against each other. At rho = -1 they point in opposite directions: VIX^2 is
a e^{c z} + b e^{-c z}, VIX has a floor at sqrt(2 sqrt(ab)), and no direction is monotone.

Every VIX^2 here is a positive combination of exponentials of linear functions of (z1, z2), so it
is convex along any line. For fixed z1, the set where VIX > K is the line minus one interval.
`VixLaw` now finds the minimum along the inner axis by bisection on the derivative (which is
increasing), then one root on each side, and integrates Gauss-Legendre on [-10, left] and
[right, 10]. When the derivative is non-negative at -10 for every outer node, it skips straight
to the old one-sided cut, so the one-exponential models cost what they did and give the same
numbers to 1e-17.

The inner axis is picked in three steps. The A-weighted mean loading, as before, if every
loading projects positively on it. Otherwise the bisector of the smallest arc that holds all
the loading directions, which is monotone whenever that arc is narrower than a half-plane.
Otherwise (rho = -1) the top eigenvector of sum A_j b_j b_j^T, so the two kinks at least sit on
the inner axis. With the eigenvector as the only fallback, rho = -0.9 converged at 7e-6 with 48 nodes;
with the bisector it is 9e-9 at 48 nodes and 1e-12 at 96. Close to the degenerate case
convergence is algebraic: at rho = -0.99 the error against 400 nodes is 1.4e-5, 1.4e-6 and
9e-8 at 48, 96 and 200 nodes.

Checks: the two-sided cut against adaptive quadrature with the kinks as breakpoints, on the
one-dimensional a e^{cz} + b e^{-cz}, to 1e-12 for strikes below the floor, just under it and
above it; puts below the floor are worth 0 to 1e-14. For both models E[v_t] = xi_0(t) on 400,000
paths, E[VIX_T^2] equals the window average of the curve to 1e-13, the quadrature matches 2^18
Sobol points to 1e-6 (rho = -1, -0.9 and 0.5 for the OU mixture), and the VIX future matches
VIX computed from 400,000 simulated (X^1_T, X^2_T) within three standard errors. For the mixed
model the conditional forward variance passes a tower-property check: E[v_u 1{X^1_T > 0}] on paths
run to u equals E[xi_T(u) 1{X^1_T > 0}] from the VIX terms, to 2%. The first-order ATM skew
generalizes to (l1 rho1 R(k1) + l2 rho2 R(k2)) / (2 T^2), where (l1, l2) are the linear loadings of
v on (X^1, X^2) at zero vol of vol (omega_bar alpha (1 - theta, theta) with
omega_bar = (1 - gamma) omega + gamma omega2, or (chi nu + (1 - chi) eta rho,
(1 - chi) eta sqrt(1 - rho^2))), and matches Monte Carlo to 5% for both. Pathwise gradients
match central differences to 1e-6 relative in every parameter, and synthetic fits recover
the parameters to 1e-3.

On the same parameters a single exponential with omega = omega_bar gives a VIX smile that rises
0.6 vol points from 0.9 to 1.5 times the future; the mixture rises 19 points.

The OU mixture's synthetic fit has a second basin: started at nu = 3, eta = 2, rho = 0 against a
true nu = 4, eta = 1.5, rho = 0.3, it stops at nu = 2.1, eta = 4.3, chi = 0.79, rho = 0.90, the
two components with their roles swapped and a cost of 9e-5 instead of 1e-20. Pathwise and
difference Jacobians land at the same point, so this is the objective, not the gradient.

The new cut also corrected the two-factor fit of the previous section. With rho12 = -1 the two
factors are one Gaussian with loadings of both signs, so VIX^2 is not monotone along any axis.
The old cut assumed it was. On the 13 Nov fit its 5-day VIX calls were off by 7e-5 (2 vol
points of VIX vol) against 2^20 Sobol points, where the new one is within 1e-7; the 33 and 68
day expiries were already right. Refitting moved that column of the table above from 3.42 to
3.45 SPX RMSE and from 53.2 / 31.8 / 25.8 to 53.1 / 31.7 / 25.8 on VIX.

### Results

`examples/spx_vix_markov.py` now fits all five models to the same quotes (same settings as
above, rho3 >= 0.1, every parameter free including k1 and k2).

| | mixed, 6 Nov | OU mix, 6 Nov | rough, 6 Nov | mixed, 13 Nov | OU mix, 13 Nov | rough, 13 Nov |
|---|---|---|---|---|---|---|
| vols of vol | 10.0 / 1.12 | 10.0 / 1.63 | 6.87 / 1.70 | 10.0 / 0.51 | 10.0 / 1.93 | 6.35 / 1.89 |
| weight on the first | 0.48 | 0.52 | 0.54 | 0.36 | 0.39 | 0.41 |
| k1, k2 | 1.00, 0.010 | 2.90, 0.99 | | 1.00, 0.010 | 2.45, 0.99 | |
| SPX vol RMSE | 2.40 | 2.92 | 2.82 | 2.49 | 2.88 | 1.53 |
| VIX smile RMSE | 13.1 / 4.3 / 5.2 | 7.0 / 5.5 / 3.9 | 2.2 / 3.2 / 2.8 | 30.0 / 5.3 / 9.4 | 21.3 / 4.7 / 7.4 | 9.2 / 4.7 / 7.0 |
| ATM skew, 7 / 31 days (market 1.59 / 1.14, then 1.53 / 0.99) | 1.04 / 0.58 | 0.88 / 0.49 | 1.34 / 0.70 | 0.76 / 0.36 | 0.54 / 0.21 | 1.34 / 0.74 |
| fit time | 2424 s | 206 s | 77 s | 1619 s | 132 s | 57 s |

Mixing is what fixes VIX. One exponential leaves the VIX smile 20 to 60 vol points off; either
classical mixture brings the 40 and 70 day expiries to between 3.9 and 9.4 points, close to the
rough model's 2.8 to 7.0, and the OU mixture does it on 6 Nov with nothing rough in it. The first expiry is where
roughness still pays: 5 and 12 days out, the classical mixtures miss by 7 to 30 points and the
rough one by 2 to 9.

The price is the SPX skew. Both classical mixtures put the spot correlation where the VIX needs
it, and their SPX ATM skew comes out 35 to 65% too flat at a week and falls off fast: on 13 Nov
the OU mixture's skew is under 0.02 from 126 days on, where the market has 0.55. The mixed Bergomi fit
runs both mean reversions to their lower bounds (k1 = 1, k2 = 0.01) and rho12 to -1, so it has
turned itself into a single slow factor with loadings of both signs. On these two days, then,
the classical mixtures match the rough one on VIX past the first expiry but not on SPX, which is
the opposite of what one exponential does.

## A fast skew factor on the OU mixture

The mixtures above fix the VIX smile and lose the SPX skew. A Markov model can only produce
short-dated skew through a factor that moves fast: under first order in the vols of vol the
ATM skew is sum_i l_i rho_i (T / k_i + (e^{-k_i T} - 1) / k_i^2) / (2 T^2), which tends to
sum_i l_i rho_i / 4 as T goes to 0 and falls like 1 / (k_i T) past 1 / k_i. A factor with
k0 = 50 (a half-life of five days) can carry a steep skew for the first few weeks and, since
VIX averages variance over 30 days, it reaches the VIX only through e^{-k0 (u - T)}, which
has a window mean of about 0.24.

`nfactor.OUBergomi` is the general form: N independent OU factors with rates k_i, spot
correlations rho_i, and a mixture of M lognormal terms,

    xi_t(t) sum_j w_j exp(B_j . X_t - 0.5 sum_i B_ji^2 (1 - e^{-2 k_i t}) / (2 k_i)).

`nfactor.FastMixture` is the OU mixture from the previous section times E(nu0 X0): weights
(chi, 1 - chi) and loading rows (nu0, nu, 0) and (nu0, eta rho, eta rhobar). With nu0 = 0 it
is `OUMixture` again, and the tests hold it to that: the variance on the same factor values
to 1e-14 relative, VIX calls to 1e-14, the first-order skew to 1e-13, and MC smiles within
noise. With only the fast factor live it is the one-factor `TwoFactorBergomi`.

The VIX law generalizes the two-sided cut. VIX^2 is sum_c A_c e^{b_c . Z} with Z standard
normal in N dimensions. Rotate so one axis d is the mean loading (or the top eigenvector of
sum A b b^T when the loadings disagree in sign), put a tensor Gauss-Hermite grid on the other
N - 1 axes (24^2 = 576 nodes for three factors), and fold each outer node into the weights,
A_c e^{b_c . Q z}. Along d the square of VIX is convex, so {VIX > K} is the line minus one
interval, and Newton from either end converges monotonically to its edges (the bisection the
two-factor code uses took 64 steps for the same thing; Newton cut the call from 0.50 to 0.30 s
for 12 strikes). Against 400,000 exact factor draws the calls sit inside 4 standard errors,
E[VIX^2] matches the window mean of the curve to 1e-13, and 48 x 48 outer and 96 inner nodes
move nothing past 1e-12.

Both sides of the fit have exact gradients. SPX is pathwise, as for the other Markov models,
with the derivative of each term through its weight and loading row; every column matches
central differences on common random numbers to 1e-9. On the VIX side the call is
E[(VIX - K)^+], and the derivative is E[1{VIX > K} dVIX^2 / (2 VIX)] because the integrand
vanishes on the cut. That is the same quadrature over the same exercise region, with
dVIX^2 = sum_c e^{b_c . Z}(dA_c + A_c db_c . Z). The rotation is held fixed (any fixed basis
gives the same expectation), so nothing has to be differentiated through the axis. Implied
vols follow from d sigma = (dC - N(d1) dF) / vega, which holds for calls and puts alike.
Against central differences: futures to 1e-11, implied vols to 3e-9, curve pieces included.
One gradient pass costs 0.53 s for eight strikes and replaces nine bumped laws (3.3 s). On the
synthetic fit in the tests that took a full fit from 20.7 to 6.7 s, and with every parameter
and the curve free from 99.7 to 15.8 s, with the same 6 and 13 evaluations.

`joint.fit_fast` holds the three rates and fits nu, eta, rho, chi, nu0, rho0 and the other
two spot correlations through (c1, c2) in [-1, 1]: rho1 = c1 r1, rho2 = c2 r1 sqrt(1 - c1^2)
with r1 = sqrt(1 - rho3_min^2 - rho0^2), so the box bounds of the optimizer can never leave
the unit ball.

`examples/spx_vix_fast.py` fits three models on the cached 6 and 13 Nov closes with the
settings of the previous section (four SPX expiries, three VIX expiries, rho3 >= 0.1): the
OU mixture with its rates free (yesterday's fit, reproduced to the digit), the same with the
rates held at k1 = 8 and k2 = 0.35, and the fast mixture with k0 = 50, k1 = 8, k2 = 0.35.

| | rates free, 6 Nov | held, 6 Nov | fast, 6 Nov | rates free, 13 Nov | held, 13 Nov | fast, 13 Nov |
|---|---|---|---|---|---|---|
| SPX vol RMSE | 2.92 | 2.41 | 1.54 | 2.88 | 3.10 | 2.91 |
| VIX smile RMSE | 7.0 / 5.5 / 3.9 | 14.4 / 4.0 / 2.0 | 13.5 / 3.3 / 2.1 | 21.3 / 4.7 / 7.4 | 28.3 / 5.2 / 7.3 | 26.7 / 4.5 / 6.3 |
| nu0, rho0 | | | 10.2, -0.70 | | | 5.9, -0.32 |
| ATM skew, 7 / 31 / 112 days | 0.88 / 0.49 / 0.21 | 1.10 / 0.54 / 0.24 | 1.94 / 0.95 / 0.36 | 0.54 / 0.21 / 0.01 | 0.59 / 0.15 / 0.01 | 0.83 / 0.26 / 0.01 |
| fit time | 343 s | 147 s | 474 s | 162 s | 99 s | 214 s |

The market's skew was 1.59 / 1.14 / 0.63 on 6 Nov and 1.53 / 0.99 / 0.55 on 13 Nov.

On 6 Nov the fast factor does what it was put there for. SPX RMSE halves to 1.54, against 2.40 for the
mixed Bergomi model and 2.82 for the two-factor rough model on the same quotes, the 40
and 70 day VIX smiles come within 2 to 3 vol points, and the skew goes from half the market's
to 22% too steep at a week and 17% too flat at a month. The first VIX expiry (five days) is
still 13.5 points off, against 2.2 for the rough model.

On 13 Nov it barely moves. The fit puts rho0 at -0.32 and stops at the same point when
started from the 6 Nov parameters, so it is the objective and not the optimizer: a steep
fast factor raises the 5-day VIX smile's error faster than it lowers SPX's, and that expiry
already misses by 21 to 28 points under every classical fit. The SPX smiles on 13 Nov are
nearly straight lines in log strike out to the call side, and every one of these models
curves up there (picture below). Several fits hit a bound: nu = 10 in all six, rho = -1 in
the fast fits, so the loadings want more room than the parameterization gives.

![fast skew factor fitted to SPX and VIX](img/spx_vix_fast.png)

---

[All write-ups](README.md) · Next: [Realized vol and variance swaps](realized.md)
