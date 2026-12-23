# Rough Bergomi

The variance is V_t = xi exp(eta Y_t - eta^2 var(Y_t) / 2), with
Y_t = sqrt(2H) int_0^t (t - s)^(H - 1/2) dW_s, and the log price follows
d ln S = sqrt(V) dZ - V dt / 2 with Z = rho W + sqrt(1 - rho^2) W'. Y is a Volterra
integral with a singular kernel, so a plain Riemann sum gets it badly wrong for small
H. The hybrid scheme of Bennedsen, Lunde and Pakkanen (2017) with kappa = 1 treats
the most recent step exactly: the pair (dW_i, integral over the step of
(t_{i+1} - s)^(H - 1/2) dW_s) is Gaussian with a closed-form 2 x 2 covariance. Older
steps use the kernel evaluated at b*_k, the point where the kernel equals its own
average over cell k, and that sum is a convolution done with an FFT. The `exact`
scheme simulates the same grid by Cholesky on the 2n x 2n covariance of (Y, W). Its
Y-Y block uses Cov(Y_s, Y_t) = 2H s^(2H) x^(H - 1/2) 2F1(1, 1/2 - H; H + 3/2; 1/x) /
(H + 1/2) with x = t/s, which follows from Euler's integral for 2F1 and matches
quadrature to 1e-14.

Under the hybrid scheme Var(Y_t) comes out up to 0.08% below t^(2H) for H = 0.07.
The compensator uses the scheme's own variance, so E[V_t] = xi holds exactly on the
grid, and a test checks it at three dates for both schemes. With BLP's parameters
(xi = 0.235^2, eta = 1.9, H = 0.07, rho = -0.9, from Bayer, Friz and Gatheral) the
two schemes give the same smiles, as in BLP's Figure 4. Over 1M paths each, the
largest gap is 1.5 standard errors on the 15-day expiry. At T = 1 the hybrid smile
sits 0.07 vol points above the exact one between k = 0 and 0.2, 2.0 to 2.3 standard
errors; a 400k-path run with other seeds had it below there, so I read it as noise
(T = 1: 34.94% exact and 34.90% hybrid at k = -0.6, 19.76% and 19.83% at the money).

![rough Bergomi](img/rbergomi.png)

The right panel is the point of the model. The ATM skew follows a power law in T from
one day to one year, with a fitted slope of -0.461 where the short-time theory says
H - 1/2 = -0.430. The dashed line is the leading-order limit of Bayer, Friz,
Gulisashvili, Horvath and Stemper, rho eta sqrt(2H) / (2 (H + 1/2)(H + 3/2))
T^(H - 1/2). The simulation sits 10% under it at T = 0.002 and 26% under at T = 1,
which is not surprising with a vol of vol as large as eta = 1.9. With eta = 0.5 and
H = 0.1 the fitted slope is -0.39 to -0.42 across seeds against -0.40, and that is
the case the tests use. Heston's skew, by contrast, tends to a constant as T goes to
zero, which is part of why it could not fit the 8-day SPY smile above.

## Turbocharged pricing

Conditional on the Brownian motion W that drives the variance,
the log price is Gaussian (Romano and Touzi). With S1 = exp(rho int sqrt(V) dW -
rho^2 Q / 2) and the integrated variance Q = int V dt,
ln S_T given W is N(ln S1 - (1 - rho^2) Q / 2, (1 - rho^2) Q). So the payoff can be
replaced by its conditional expectation X = BS(S1, K, (1 - rho^2) Q), a Black-Scholes
price with none of the W' noise left in it. The control variate is
Y = BS(S1, K, rho^2 (Qmax - Q)), with Qmax the largest Q in the sample. Y is the time-T
value of a timer option on S1 that expires once S1 has accumulated rho^2 Qmax of
variance, so its mean is the known BS(1, K, rho^2 Qmax). The estimate is the mean of
X + alpha Y minus alpha E[Y], with alpha fitted by regression, on antithetic pairs of
(W, W'). At rho = 0 the control is a constant and only the conditioning helps; at
rho = -1 the conditioning does nothing and Y carries it. `mixed_otm` has a numpy and a
C++ version, which agree to 1e-11 on the same paths. Because the simulated grid is
conditionally lognormal too (the scheme freezes V over each step), the estimator is
unbiased for the discretized model, and a test checks it against plain payoffs on the
same paths.

With McCrickerd and Pakkanen's parameters (xi = 0.235^2, eta = 1.9, H = 0.07,
T = 0.25, 312 steps) the mixed estimator reproduces their Table 2 to 0.05 vol points.
`examples/rbergomi_turbo.py` repeats their variance experiment: 200 estimates of the 10
delta put, ATM and 10 delta call vols from 2,000 paths each, RMSE against Table 2 in
vol points, on one thread:

| rho | estimator | 10P | ATM | 10C | ms per estimate |
|---|---|---:|---:|---:|---:|
| -0.9 | plain | 0.84 | 0.50 | 0.36 | 18.4 |
| -0.9 | antithetic | 0.86 | 0.50 | 0.36 | 10.7 |
| -0.9 | mixed | 0.35 | 0.23 | 0.18 | 10.9 |
| 0 | plain | 0.63 | 0.84 | 0.86 | 18.4 |
| 0 | antithetic | 0.64 | 0.78 | 0.89 | 10.6 |
| 0 | mixed | 0.18 | 0.10 | 0.19 | 10.8 |

Runtime times mean squared error, the cost of a confidence interval of a given width,
drops 8.8 times at rho = -0.9 and 41 times at rho = 0 (the paper has 13 and 34).
Antithetics alone only save time (two price paths per Volterra path); at a fixed path
count the error does not move. For a fixed seed the mixed estimate is also smooth in the
parameters, which is what makes least squares on simulated vols work.

## Rough Bergomi on SPY

The model takes a whole forward variance curve xi(t), and the
market quotes one: E[int_0^T V dt] is the variance swap, which a log contract replicates
with 2 int OTM(K) / K^2 dK. `varswap.total_variance` integrates that over a smile on
(-inf, 0) and (0, inf), written with `log_ndtr` so the put times e^(-k) never
overflows. On a flat smile it returns the input to rounding, on an SVI smile it agrees
with Fukasawa's z-space formula, int w(k(z)) phi(z) dz with z = -d2, to 2e-16, and on a
Heston smile it gives E[int v dt] to 2e-7. Differencing the total variances of
consecutive expiries gives a piecewise-constant xi(t), so `calibrate` only has to find
H, eta and rho. It runs bounded least squares on spread-weighted vol errors between 5
and 95 delta, pricing each expiry with the mixed estimator on fixed seeds. On synthetic
smiles made with the same seeds it recovers the parameters to 5e-7. Against smiles from
400k independent paths, a 20k-path calibration returned H = 0.1008, eta = 1.498 and
rho = -0.7995 (truth 0.1, 1.5 and -0.8).

On the 2026-10-27 snapshot, with 7 expiries from 7 to 94 days, 40k paths and 128 steps,
it takes 6.7 seconds and gives H = 0.178, eta = 2.95 and rho = -0.647. Heston on the
same quotes gives v0 = 0.0202, kappa = 5.16, theta = 0.0514, xi = 1.51, rho = -0.626.
Inside the band the two are close: spread-weighted vol RMSE of 0.31 to 0.68 points for
rough Bergomi and 0.33 to 0.64 for Heston, each better on some expiries. Outside it they
are not. On the puts beyond 5 delta rough Bergomi is off by 0.7 to 2.8 vol points and
Heston by 2.0 to 7.3. At the lowest 7-day strike, 21% below the forward, the market has
about 57% vol, rough Bergomi 47% and Heston 34%.

![rough Bergomi on SPY](img/spy_rbergomi.png)

The skew panel measures all three the same way, as the slope at k = 0 of a quadratic
through the 25 to 75 delta vols. The market's ATM skew falls like T^-0.36 from 7 days to
5 months, rough Bergomi's like T^-0.41 and Heston's like T^-0.43. Between 7 and 17 days
rough Bergomi overshoots it by 12 to 21% and Heston by 21 to 24%. Abi Jaber and Li
(2024) found the same on SPX: rough Bergomi's skew is too steep at a week and then
decays too fast. The fitted H = 0.18 is a compromise between the steep wings and the
gentler ATM slope, not a measurement of roughness.

## Bergomi models without roughness

Abi Jaber and Li (2024) argue that SPX smiles do not need a rough kernel. They write
every model as V_t = xi_0(t) exp(X_t - Var(X_t) / 2) with X_t = int_0^t K(t - s) dW_s and
change only K: rough Bergomi has eta sqrt(2H) t^(H - 1/2), the one-factor model
eta eps^(H - 1/2) exp(-(1/2 - H) t / eps), the path-dependent model eta (t + eps)^(H - 1/2),
and the two-factor model adds a second exponential with H_l = 0.45 driven by the same
Brownian motion. eps is one week and H can be negative, so H is a shape parameter here.
`bergomi.py` has the three new kernels.

All three are bounded, which allows one simulator that is exact on the time grid for any
of them. On a uniform grid the vector (dW_1, ..., dW_n, X_t0, ..., X_t(n-1)) is Gaussian
with covariances that depend only on lags: Cov(X_ti, dW_j) is the integral of K over one
step at lag i - j, and Cov(X_ti, X_tk) adds one per-step term G[i - j, k - j] for every
step j below both. Eight Gauss-Legendre nodes per step give G and the lag integrals in
one matrix product, and the covariance builds up along diagonals. The dW block is
diagonal, so X = dW B^T / dt + R^(1/2) z, where R is what is left of Cov(X) once the dW
part is removed. R^(1/2) is the symmetric square root, not a Cholesky factor or a raw
eigenvector matrix, because calibration reuses the same normals for every parameter
value and needs the paths to move smoothly with the parameters. Each path costs two
matrix products. Pricing uses the same conditional (mixed) estimator as rough Bergomi.

Checks: the grid covariance matches the closed form for one and two exponentials to
1e-13 and the path-dependent variance and Cov(X_t, W_t) to 1e-12; E[S_T], E[S1_T] and
the realized variance are unbiased within four standard errors on a stepped xi curve; with
eta = 0 the smile is flat at the grid variance with zero standard error; and the
one-factor model agrees with an exact Ornstein-Uhlenbeck recursion, a different
algorithm, within four standard errors on 200k paths. `atm_skew` is the first-order
expansion rho / (2 T^2) int_0^T (T - u) K(u) du. It reproduces the published rough
Bergomi power law and the one-factor limit rho eta eps^(H - 1/2) / 4 as T goes to 0.
With eta divided by 10 the simulated skew matches it within 0.4% on six seeds, once the
1/n that left-point freezing of V removes on an n-step grid is accounted for.

![four Bergomi kernels on SPY](img/spy_bergomi.png)

On the same 2026-10-27 quotes and 7 expiries from 7 to 94 days as above, rough Bergomi
comes back unchanged (H = 0.178, eta = 2.95, rho = -0.647). The one-factor model gives
eta = 3.77, H = 0.251, rho = -0.620, a 28 day mean reversion, and the path-dependent one
eta = 0.620, H = -0.261, rho = -0.616. The two-factor fit sends eta_l to 1.6e-9 and
lands on the one-factor model: within three months the slow factor has nothing to add.
Inside 5 to 95 delta the one-factor model has the lowest vol RMSE on 6 of 7 expiries
(0.17 to 0.44 points, rough Bergomi 0.31 to 0.68). Rough Bergomi still has the best
7 day put wing (1.44 against 1.61 and 1.96) and the worst 24 to 38 day wing. On the ATM skew from
7 to 17 days the one-factor model is off by 3.2% on average, path-dependent by 8.7% and
rough Bergomi by 16.0%. Beyond 17 days all three are off by about 7%. Log-log skew
slopes: market -0.362, one-factor -0.370, path-dependent -0.383, rough Bergomi -0.405.

![rough, one-factor and two-factor Bergomi from 7 days to 2 years](img/spy_bergomi_term.png)

The second fit covers 10 expiries from 7 to 780 days with 256 steps. Rough Bergomi moves
to H = 0.087, eta = 2.40, rho = -0.815, so its H depends on which maturities it is asked
to fit. The one-factor model has to carry the long end with one decay rate and picks
H = 0.383 (a mean reversion of 60 days), which flattens its skew below a month. The
two-factor model splits the work: a fast factor with eta = 0.620, H = -0.091 (12 days)
and a slow one with eta_l = 2.86 (0.38 years), rho = -0.685. Mean vol RMSE over the 10
expiries is 0.33 points for two-factor, 0.50 for one-factor and 0.53 for rough
Bergomi, and two-factor is best on 8 of them. On the skew, rough Bergomi is the best
fit past six months (1.4% off) and the worst under a month (30.9%); two-factor is off by
11.2% and 4.2%. Every model overshoots the 30 to 180 day skew, so what the two-factor
model gets wrong is the middle of the term structure.

---

[All write-ups](README.md) · Next: [Rough Heston](rough-heston.md)
