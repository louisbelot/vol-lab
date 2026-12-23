# Skew-stickiness ratio

A model that fits today's smile can still move it the wrong way tomorrow. Bergomi's
skew-stickiness ratio measures that: regress the daily change of the ATM implied vol of a
fixed maturity T on the daily log return, beta(T) = E[d sigma_ATM d ln S] / E[(d ln S)^2],
and divide by the ATM skew S(T) = d sigma / d ln K. R = 1 means the smile is sticky in
strike, R = 0 sticky in moneyness. Bergomi reports values around 1.5 for index options from
a month to a few years.

`ssr.first_order(kernel, T)` is the order-one answer for a forward variance model
d xi^u = xi^u sum_i omega_i K_i(u - t) dW_i with a flat curve, where only
kappa(u) = sum_i omega_i rho_i K_i(u) matters:

    R(T) = T int_0^T kappa(u) du / int_0^T (T - u) kappa(u) du

An exponential kernel gives 2 as T -> 0 and 1 as T -> infinity, a power law u^(H - 1/2) gives
H + 3/2 at every maturity (the short-end limit Friz and Gatheral prove in "Computing the SSR"
and Fukasawa in "On the skew stickiness ratio"). `nfactor.ssr_first_order` does the same for
any curve: the inner integrals int_t^T xi(u) e^(-k (u - t)) du are integrated exactly on each
segment of a piecewise-linear curve and swept backwards with one `lfilter` call per factor,
so a fast factor with k0 = 250 costs the same as a slow one.

`nfactor.ssr` drops the order-one approximation. Fukasawa points out that the usual
derivation replaces the ATM vol by the root mean forward variance; here the ATM vol is the
model's own. For the N-factor OU models the state is the factor vector X, and
Cov(dX_i, d ln S) / Var(d ln S) = rho_i / sqrt(v0), so

    beta(T) = (1 / sqrt(v0)) d/de sigma_ATM(T; X0 = e rho) at e = 0

`nfactor.Shocked` starts the factors at X0 = h, which adds h_i e^(-k_i t) to each factor path
and leaves the noise alone. The derivative is a central difference on common random numbers
through the conditional (mixing) estimator, so it is smooth and stable to a few parts in a
thousand. The skew is the hard part: its Monte Carlo estimate carries an offset from the
sample's own skewness that scales with the vol of vol, 12% between two seeds of 40,000 paths
on a moderate two-factor model. Two control variates fix that. The flat model (all loadings
zero) on the same paths has skew exactly 0. The same model with every loading scaled by
1e-3, divided by 1e-3, is the Monte Carlo's own first-order part, which is replaced by the
analytic one. That also removes the left-point discretization bias of the first-order term
(2.5% on beta at 64 steps). The seed spread drops to 0.3% on the moderate model and under 3%
on the fast mixture.

The market side needs a time series of ATM vols, which the cached chains don't have.
`ssr.beta` regresses daily changes of Cboe's VIX9D, VIX, VIX3M, VIX6M and VIX1Y (9 to 365
days, in vol units) on daily SPX log returns, and `ssr.skew_at` interpolates the SPX ATM skew
(the linear coefficient of a quadratic fit on the 25 to 75 delta band) in log-log to the same
maturities, averaged over the three cached closes (6, 13 and 17 Nov). The indices are
variance-swap vols, not ATM vols; at order one in vol of vol both move with the root mean
forward variance, so their beta is the same. `examples/spx_ssr.py` prints:

| days | 9 | 30 | 93 | 184 | 365 |
|---|---|---|---|---|---|
| SPX ATM skew, mean of 3 closes | -1.46 | -1.06 | -0.65 | -0.48 | -0.33 |
| beta, 1 year to 17 Nov | -2.51 | -1.73 | -1.03 | -0.73 | -0.42 |
| beta, 2 years | -2.56 | -1.79 | -1.13 | -0.81 | -0.53 |
| beta, 5 years | -1.80 | -1.32 | -0.90 | -0.67 | -0.43 |
| market SSR, 1 year | 1.72 | 1.63 | 1.58 | 1.53 | 1.27 |
| market SSR, 2 years | 1.76 | 1.68 | 1.74 | 1.70 | 1.60 |
| market SSR, 5 years | 1.23 | 1.24 | 1.39 | 1.39 | 1.32 |

Regression standard errors are 0.03 to 0.08 on the ratio. The window matters more than the
noise: the last two years give 1.6 to 1.75 at every maturity, five years give 1.2 to 1.4,
and both sit on either side of Bergomi's 1.5. The ratio uses this November's skew for every
window, so the 5-year row mixes skew and beta from different regimes.

The models are the fast mixture and the OU mixture with rates 8 and 0.35 (the fast mixture
with nu0 = 0), fitted to SPX and VIX on 6 and 13 Nov as in the previous section, then 8 seeds
of 50,000 paths and 256 steps at each maturity:

| days | 9 | 30 | 93 | 184 | 365 |
|---|---|---|---|---|---|
| fast, 6 Nov, exact | 1.67 | 1.54 | 1.55 | 1.54 | 1.49 |
| fast, 6 Nov, first order | 1.78 | 1.58 | 1.36 | 1.23 | 1.16 |
| two factors, 6 Nov, exact | 1.96 | 2.05 | 2.11 | 1.85 | 1.56 |
| two factors, 6 Nov, first order | 1.94 | 1.79 | 1.46 | 1.27 | 1.18 |
| fast, 13 Nov, exact | 1.88 | 2.15 | | | |
| two factors, 13 Nov, exact | 2.13 | 3.20 | | | |

On 6 Nov the fast mixture's exact SSR is flat at 1.5 to 1.7 from 9 days to a year, 0.1 to 0.2
under the 2-year market numbers and within 0.1 of the 1-year ones out to six months. The
two-factor model without the fast factor sits at 2 out to three months: its ATM vol moves
twice as far as a sticky-strike smile would move it. First order gets the short end right
and is 0.2 to 0.65 too low past three months for both models; with nu = 10 (on its bound in
every fit) the order-one expansion is well outside its range. On 13 Nov the fitted skews
vanish past 60 days (-0.04 at 93 days against -0.61 in the market that day), so the ratio
there is noise over noise; the table leaves it out and the chart only draws a ratio where the
model's skew is at least 4 standard errors from 0. At 9 days the two models give 1.9 and 2.1.

![skew-stickiness ratio](img/spx_ssr.png)

The k0 = 50 of the fast factor was a guess. `examples/spx_vix_k0.py` profiles it: refit
everything else at k0 = 20, 50, 100 and 250, warm-starting each from the previous fit.

| k0 | 20 | 50 | 100 | 250 |
|---|---|---|---|---|
| 6 Nov cost | 0.0093 | 0.0084 | 0.0083 | 0.0101 |
| 6 Nov SPX vol RMSE | 2.14 | 1.54 | 1.72 | 2.12 |
| 6 Nov nu0 | 2.96 | 10.24 | 20.00 | 20.00 |
| 6 Nov ATM skew 7 / 31 / 93 days | 1.23 / 0.64 / 0.32 | 1.94 / 0.94 / 0.45 | 2.48 / 1.06 / 0.48 | 1.67 / 0.69 / 0.33 |
| 13 Nov cost | 0.0266 | 0.0263 | 0.0269 | 0.0287 |
| 13 Nov SPX vol RMSE | 3.10 | 2.91 | 2.67 | 3.53 |
| 13 Nov nu0 | 2.15 | 5.88 | 14.76 | 20.00 |

Market skew was 1.59 / 1.14 / 0.72 on 6 Nov and 1.53 / 0.99 / 0.61 on 13 Nov. The objective
is flat between 50 and 100 on both days and rises at 250, where nu0 sits on its bound of 20:
a faster factor needs a larger loading to put the same skew in at a week, and the bound stops
it. k0 = 50 stays. No k0 helps the 93-day skew (0.33 to 0.48 against 0.72); that is the slow
factors' job.

## SSR of rough Heston and rough Bergomi

Friz and Gatheral ("Computing the SSR", 2024) write the SSR of any forward variance model
through its characteristic function. With phi(u) = E[e^(iu X_T)], psi = log phi and the Lewis
formula at the money, the ATM skew and the spot-vol beta are both integrals along u - i/2:

    skew(T) = -sqrt(2 / (pi T)) e^(w/8) int_0^inf u Im phi(u - i/2) / (u^2 + 1/4) du
    beta(T) = -rho sqrt(2 / (pi T)) e^(w/8) int_0^inf Re[D psi(u - i/2) phi(u - i/2)] / (u^2 + 1/4) du

where w is the ATM total implied variance and D psi = int_0^T kappa(u) d psi / d xi(u) du is the
derivative of the log characteristic function along the direction the forward variance curve
moves when the spot moves. The ratio is R = rho int Re[D psi phi] / int u Im phi; the prefactors
cancel. In an affine forward variance model (Gatheral and Keller-Ressel) psi = int_0^T xi(T - s)
g(s) ds, so d psi / d xi(u) = g(T - u) and D psi = (kappa * g)(T). For rough Heston the kernel is
kappa = nu t^(alpha - 1) E_(alpha, alpha)(-lambda t^alpha), the resolvent of the fractional
integral with mean reversion, and the fractional Riccati solution h already in the code is
exactly kappa * g / nu. So D psi = nu h(T), which the Adams scheme returns for free.

`ssr.affine(m, T)` takes any model with an `exponents(u, T)` method returning (psi, D psi):
`Heston` (closed form, D psi = nu D), `RoughHeston`, `RoughHestonXi` (any forward variance curve)
and `LiftedHeston`. The u integrals use Gauss-Legendre on 32 geometric panels up to a cutoff
found by doubling until |phi| is below 1e-13; a geometric first panel matters, because the ATM
price integrand is a Lorentzian of width 1/2 at u = 0, and uniform panels gave a Heston ATM
vol of 0.065 instead of 0.200 at T = 0.01. Any |phi(u - i/2)| above 1 (impossible for a
martingale, since |E e^((iu + 1/2) X)| <= E e^(X/2) = 1) stops the call: that is how a blown-up
Riccati solve shows itself. A maturity costs about 0.1 s at 200 Adams steps.

Checks, all in `tests/test_ssr.py`:

- Heston: beta against rho nu d sigma_ATM / d v0 from bumped COS prices (Bergomi's recipe,
  independent of the SSR integrals) to 1e-5, the skew against strike bumps to 1e-5, the ATM vol
  against the priced one to 1e-7. The short end is 2.
- Rough Heston at H = 1/2 against the Heston closed form to 2e-6.
- The resolvent identity D psi = int_0^T kappa(s) g(T - s) ds, with the Mittag-Leffler kernel and
  an algebraic-weight quadrature on a spline of g, to 1e-5 at lambda = 2.
- The rough skew against strike bumps of its own prices to 1e-4.
- Short end: R - (H + 3/2) = 0.018, 0.011, 0.0043, 0.0017 at T = 1e-5, 1e-6, 1e-8, 1e-10 for
  H = 0.1, nu = 0.3. The gap shrinks like T^(2H) (ratio 0.39 over two decades against
  100^(-0.2) = 0.40), which is why 1e-4 still reads 1.63.
- As nu -> 0 the ratio goes to `ssr.first_order` with the rough Heston kernel (H + 3/2 when
  lambda = 0), within 2e-4 at nu = 0.001.
- The lifted model's SSR converges to the rough one as factors are added: 0.093, 0.017, 0.004 off
  at 9 days with 10, 40 and 160 factors.

Rough Bergomi is not affine, so its SSR is the Monte Carlo of `nfactor.ssr` with a different
shock. Its curve is xi_t(u) = xi_0(u) exp(eta sqrt(2H) int_0^t (u - s)^(H - 1/2) dW_s - ...),
so a move e in W at time 0 multiplies xi(u) by exp(e eta sqrt(2H) u^(H - 1/2)) and

    beta(T) = (rho / sqrt(xi(0))) d/de sigma_ATM(T; shocked curve) at e = 0

`rbergomi.shock` builds that curve. The kernel is infinite at u = 0, so on the left-point grid
the factor uses the cell average of u^(H - 1/2) over [t_i, t_i + dt]; the cells integrate the
kernel exactly (tested to 1e-12). `rbergomi.ssr` keeps the two control variates of the OU case
(eta = 0 for the skew, eta scaled by 1e-3 for the first-order part, swapped for
`rbergomi.ssr_parts`, the analytic first-order beta and skew for any curve, with the
(u - t)^(H - 1/2) inner integral done exactly cell by cell). On a flat curve the first order is
H + 3/2 at every maturity and the skew is rho eta sqrt(2H) T^(H - 1/2) / (2 (H + 1/2) (H + 3/2)).
At eta = 0.03 the Monte Carlo ratio matches first order to 2e-3; at eta = 1 two seeds of 40,000
paths agree to 5% on the ratio and 2% on beta.

`examples/spx_ssr_rough.py` fits both models to ten SPX expiries from 9 days to a year on each
cached close (rough Heston with its forward variance curve by `calibrate_xi`, rough Bergomi with
`calibrate_curve`), then computes the exact rough Heston SSR and 6 seeds of 50,000 paths and 256
steps for rough Bergomi. The run takes about 12 minutes.

| days | 9 | 30 | 93 | 184 | 365 |
|---|---|---|---|---|---|
| market SSR, 1 year | 1.72 | 1.63 | 1.58 | 1.53 | 1.27 |
| market SSR, 2 years | 1.76 | 1.68 | 1.74 | 1.70 | 1.60 |
| rough Heston, 6 Nov (H 0.32) | 1.82 | 1.83 | 1.80 | 1.71 | 1.57 |
| rough Bergomi, 6 Nov (H 0.105) | 1.70 | 1.72 | 1.76 | 1.78 | 1.83 |
| rough Heston, 13 Nov (H 0.45) | 1.87 | 2.09 | 2.02 | 1.90 | 1.69 |
| rough Bergomi, 13 Nov (H 0.110) | 1.71 | 1.74 | 1.87 | 1.99 | 2.17 |
| rough Heston, 17 Nov (H 0.25) | 1.73 | 1.81 | 1.85 | 1.79 | 1.70 |
| rough Bergomi, 17 Nov (H 0.129) | 1.69 | 1.67 | 1.65 | 1.64 | 1.68 |
| rough Bergomi first order, 17 Nov | 1.63 | 1.57 | 1.50 | 1.48 | 1.51 |

Rough Bergomi standard errors are 0.02 to 0.11, growing with maturity. Rough Bergomi fits all
three closes to 0.30 to 0.39 vol points with H between 0.105 and 0.129. Rough Heston is much
less stable: H comes out at 0.32, 0.45 and 0.25, and its SSR follows H (2.0 to 2.1 from one to
three months on 13 Nov, where the fit is nearly Markov). On 17 Nov rough Bergomi is flat at
1.64 to 1.69 and within 0.1 of the 2-year market ratio at every maturity; on 6 and 13 Nov it
rises with maturity, to 1.83 and 2.17 at a year, where the market falls. The exact ratio sits
0.06 to 0.17 above first order on 17 Nov, the same sign as the 0.2 to 0.65 gap of the OU models
at their much larger vol of vol.

The right panel is Friz and Gatheral's point that the SSR depends on the forward variance curve
and not only on the dynamics: the 17 Nov rough Heston parameters on a flat curve at the fitted
one-year level, on a curve rising linearly from 0.6 to 1.4 times that level over the year, and
on the mirror image. The rising curve lifts the 30 to 60 day ratio from 1.83 to 1.95, the
falling one drops it to 1.77, and the fitted stepped curve makes the ratio wiggle between 1.72
and 1.85 where its steps sit. A model fitted on two days with identical parameters and
different curves would show different SSRs, so part of the day-to-day change in the table is
the curve.

![SSR in rough models](img/spx_ssr_rough.png)

---

[All write-ups](README.md) · Next: [Rebuilding the VIX](vix.md)
