# Local-stochastic volatility

## Local-stochastic volatility by the particle method

Local vol reprices every vanilla but has the wrong dynamics (its forward smile flattens),
and Heston has sensible dynamics but cannot fit a short-dated equity smile. LSV multiplies
a Heston variance by a leverage function,

    dX = -1/2 L(t, X)^2 V dt + L(t, X) sqrt(V) dW,   X = log(F_t / F_0),

and by Gyongy's theorem the model has the market's marginals when
L(t, k)^2 E[V_t | X_t = k] = sigma_Dup(t, k)^2. The conditional expectation depends on the
law of the process being calibrated, so this is a McKean-Vlasov SDE. Guyon and
Henry-Labordere (2011) simulate N particles forward and replace E[V_t | X_t = k] at each
step by a kernel regression across the particles. Calibration and pricing then cost one
simulation each. A mixing fraction (the share of the Heston vol of vol kept) moves the
model from pure local vol at 0 to Heston plus a small correction at 1, with the same
vanillas all along.

`lsv.py` uses a quartic kernel with bandwidth 1.5 sd(X_t) N^(-1/5), evaluated at 81 points
between the 0.1% and 99.9% quantiles of the particles. The particles are sorted once per
step and each grid point only touches the ones inside its window, so a step costs about
two passes over the particles. The variance moves by Andersen's QE step, and X by the
central scheme with the leverage frozen at the start of the step: the Brownian increment
driving V is recovered as (V_{n+1} - V_n - kappa (theta - Vbar) dt) / xi. Prices come from
a second simulation with the stored leverage, so the calibration noise is independent of
the pricing noise.

The first version also stored L on the 81-point kernel grid. On SPY that put the
up-and-out call at zero vol of vol 0.10 below the local vol PDE (4 standard errors). The
conditional variance is smooth, but the short-dated SPY local vol is not (66% at k = -0.1
against 14% at the money on day one), and linear interpolation of L between 81 nodes
missed it. Now E[V | X] stays on the kernel grid and the local vol is evaluated on 401
points, which brought the same price to 12.24 against 12.25 for a plain local vol Monte
Carlo and 12.23 for the PDE.

A Heston surface is the natural target for checking the method, since at mixing 1 the
leverage should come out as 1. Its local variance is E[V_T | x_T = k] by the same theorem,
and `Heston.local_variance` computes it from two Fourier integrals,

    sigma_loc^2(T, k) = int Re[e^{-iuk} psi(u)] du / int Re[e^{-iuk} phi(u)] du,
    psi(u) = E[V_T e^{iu x_T}] = -2 d_T phi(u) / (u^2 + iu),

because the generator applied to e^{iux} is -1/2 V (iu + u^2) e^{iux}. With
phi = exp(C + D v0), d_T phi = phi (kappa theta D + v0 D') and D' comes straight from the
Riccati equation. It matches Dupire on COS prices to 1e-3 at 6 months and 2 years. At 1.5
days the price finite differences are the worse of the two (a 2e-3 strike step against a
1.3% standard deviation). Accuracy goes where the density drops below about 1e-8, since
both integrals become small and oscillatory.

The tests check the kernel against its bias formula: for a local constant regression of
x^2 on a normal x the bias is h^2 mu_2 (m''/2 + m' f'/f) = h^2 (1 - 2 x^2) / 7, and the
estimate matches it to 2e-3 where the raw error is up to 8e-3. Other tests: an SSVI
surface is repriced within 0.25 vol points at 6 months for mixing 0, 0.5 and 1; on a
Heston target the leverage is within 3% of 1 inside 1.5 standard deviations and a daily
up-and-out call matches pure Heston Monte Carlo; with no vol of vol the same barrier
matches the local vol PDE.

![LSV mixing](img/lsv_mixing.png)

`examples/lsv_mixing.py` calibrates five LSV models to one Heston surface (v0 = theta =
0.04, kappa 1.5, vol of vol 0.8, rho -0.7) with 200,000 particles at four steps a day and
prices one-year barriers with daily fixings on 400,000 fresh paths. Every model reprices
the 1-year 0.74, 1 and 1.22 strikes within 0.08 vol points. Standard errors are 0.0001 or
less on the options and 0.0008 on the digitals:

| product | mixing 0 | 0.25 | 0.5 | 0.75 | 1 | pure Heston | local vol PDE |
|---|---|---|---|---|---|---|---|
| up-and-out call K = 1, U = 1.2 | 0.0377 | 0.0389 | 0.0405 | 0.0418 | 0.0426 | 0.0425 | 0.0377 |
| down-and-out put K = 1, L = 0.8 | 0.0109 | 0.0103 | 0.0100 | 0.0099 | 0.0101 | 0.0101 | 0.0108 |
| double no-touch 0.85 / 1.15 | 0.4297 | 0.4375 | 0.4648 | 0.4956 | 0.5236 | 0.5213 | 0.4308 |
| one-touch 0.85 | 0.3259 | 0.3291 | 0.3279 | 0.3234 | 0.3170 | 0.3184 | 0.3256 |

Both ends land on independent prices: mixing 0 on the PDE and mixing 1 on Heston, each
within two standard errors. In between, the vanillas are fixed and the double no-touch
still moves by 22% and the up-and-out by 13%. Local vol is the cheap end for both. The
forward smile below explains it: six months out, local vol leaves a higher at-the-money
vol than Heston (16.57% against 14.20%), so more paths reach a barrier in the second half
of the year. The one-touch moves by only 3% and turns over, since a touch at 0.85 is a
question about the downside, where the two models agree more.

The right panel is the forward smile, the implied vol of (S(1y) / S(6m) - K)+. The 90-110
forward skew grows from 4.24 vol points under local vol to 5.79 at mixing 1 (5.74 for
pure Heston), and forward ATM vol falls from 16.57% to 14.20%. That is the textbook
weakness of local vol in numbers: today's skew is a statement about spot dependence, so
six months later the smile has spent itself and a cliquet priced under local vol is
priced on a flatter, higher forward smile.

![SPY LSV](img/spy_lsv.png)

`examples/spy_lsv.py` does the same on the 29 January 2027 SPY expiry (83 days, 59 daily
fixings) from the 7 November close. The target is the eSSVI fit to 20 expiries, the base
is Heston fitted to the same expiries past two weeks (v0 0.060, kappa 8.6, theta 0.050,
vol of vol 2.20, rho -0.76), and the barriers need 32 steps a day: a plain local vol
Monte Carlo gives 12.18 for the up-and-out at 8 steps a day and 12.27 at 32, against
12.23 for the PDE, while the vanillas had converged at 8. Pure Heston misses the smile by
up to 1.34 vol points; every LSV model reprices 23 strikes from 640 to 838 within 0.12
(within 0.01 at mixing 0, the extra 0.1 on the downside at higher mixing being particle
and time-step bias). Prices in dollars, standard errors 0.001 on the digital and 0.03 or
less on the options:

| product | mixing 0 | 0.25 | 0.5 | 0.75 | 1 | pure Heston | local vol PDE |
|---|---|---|---|---|---|---|---|
| double no-touch 90/110 | 0.621 | 0.625 | 0.638 | 0.653 | 0.668 | 0.641 | 0.621 |
| up-and-out call K = S, U = 1.08 S | 12.200 | 12.802 | 13.843 | 14.673 | 15.216 | 13.593 | 12.229 |
| down-and-out put K = S, L = 0.9 S | 2.332 | 2.145 | 2.022 | 1.945 | 1.944 | 2.478 | 2.308 |

On the same smile the up-and-out call is worth 25% more at mixing 1 than under local vol
and the down-and-out put 17% less. The left panel shows how the work is shared: at mixing 0.5
the leverage on day 9 is around 3 below 700 and close to 1 just above the money, so on
the short end the local part still carries most of the skew. By expiry the leverage is
between 0.5 and 1 at every strike, because the fitted Heston variance (theta = 0.050) sits
well above the three-month local variance near the money. Pure Heston is not a fair comparison
on its own: its up-and-out lands near mixing 0.5 by accident, and its down-and-out put is
above every calibrated model because its smile is wrong at the put strike. The choice of
mixing fraction is a view on forward skew, and the market quotes no vanilla that settles
it; FX desks set it from quoted one-touches and double no-touches.

One calibration with 200,000 particles over 1,888 steps takes 40 to 70 seconds in numpy
and 2.7 seconds in the C++ core.

## LSV in the C++ core, and a conditional estimator for E[V | X]

![SPY LSV, kernel against conditional](img/spy_lsv_fast.png)

The particle calibration also runs in the C++ core (`cpp/src/lsv.cpp`), through
`lsv.calibrate(..., backend="cpp")` and `lsv.paths(..., backend="cpp")`. Each step has two
phases separated by a `std::barrier`. First every thread regresses V on X over its own
chunks of 4,096 particles, and the barrier's completion function sums the chunk
accumulators and builds the leverage row. Then the threads move their particles and collect
what the next step needs: mean and variance per chunk (merged with Chan's pairwise update),
and the particles beyond the previous step's 0.2% quantiles, from which the 0.1% quantiles
that bound the regression grid are selected exactly. If too few particles cross a
threshold, that step falls back to a selection over all of them. Each chunk owns its random
stream and the accumulators are summed in chunk order, so one thread and five threads give
the same bits (a test checks it). The local variance comes in as a table, one row per step
on a uniform strike grid, so the C++ side never calls back into Python.

On the 83-day SPY expiry from the 7 November snapshot at 32 steps a day (1,888 steps), with
200,000 particles:

| | kernel | conditional |
|---|---|---|
| numpy | 65.0 s | |
| C++, 1 thread | 12.7 s | 21.5 s |
| C++, 16 threads | 2.7 s | 3.9 s |

`build/bench_lsv` times the same loop on a synthetic surface. The first working version
took 57.3 ns per particle step on one thread for the kernel and 103 ns for the conditional
estimator. Drawing the QE normal from the ziggurat instead of inverting a uniform took the
kernel to 55.1, and `nth_element` instead of `partial_sort_copy` for the chunk tails to
51.6. The threshold filter above, a stored reciprocal in the grid lookups, fewer divisions
in the QE step and `sqrt(s * s + h * h)` instead of `std::hypot` then brought it to 34.1
(conditional: 65.9).

The kernel is the part with a free parameter. Muguruza (2019, "Not so particular about
calibration") removes it. Given the variance path over one step, the log-spot increment of
the scheme is Gaussian,

    X(t + dt) = mu + s Z,   mu = X(t) - 1/2 L^2 vbar dt + L rho dW_v,
                            s = L sqrt((1 - rho^2) vbar dt),

with dW_v backed out of the QE variance step. The density of X(t + dt) is then the average
of the particles' Gaussian densities, and

    E[V | X = k] = sum_i V_i phi((k - mu_i) / s_i) / s_i  /  sum_i phi((k - mu_i) / s_i) / s_i

has an unbiased numerator and denominator and no bandwidth. A test draws V from a gamma law
and X given V from N(0, V), where V given X = k is generalized inverse Gaussian with a
closed-form mean, and the estimator matches it to 0.5%. With Feller satisfied it reprices a
flat local vol as well as the kernel does.

It fails on SPY. The fitted Heston base has a Feller ratio 2 kappa theta / xi^2 of 0.18, so
many particles sit near zero variance with a tiny s, and the weights 1/s are heavy-tailed.
The sums are right on average, but a typical sample misses the spikes, overstates
E[V | X] and understates the leverage: the vanillas come out 0.85 to 1.15 vol points low
(green, right). Flooring the width at sqrt(s^2 + (0.1 h)^2), with h the kernel bandwidth,
fixes it. That floor is a Gaussian kernel of width 0.1 h applied to the conditional density
instead of to the particles, so the estimator keeps the conditioning and takes on a tenth
of the kernel's smoothing. `estimator="conditional"` uses it by default (`smooth=0.1`;
`smooth=0` is Muguruza's estimator).

With the floor, both estimators reprice the 90% to 104% strikes within 0.07 vol points at
200,000 particles. The difference shows in the barrier (left). The kernel's up-and-out call
moves from 15.36 at 25,000 particles to 15.19 at 400,000, as its O(h^2) bias shrinks with
h proportional to n^(-1/5). The conditional estimator prices it between 15.10 and 15.13 at
every size. The spread across calibration seeds is about the same for both (0.117 and 0.130
dollars at 25,000 particles, 0.033 and 0.036 at 400,000). What the conditioning removes is
the drift: its price does not move with the particle count, and the kernel's is still moving
toward it at 400,000.

## LSV on a rough Bergomi base

![SPY LSV on a Heston and a rough Bergomi base](img/spy_rough_lsv.png)

`rlsv.py` runs the same particle calibration with rough Bergomi as the stochastic part:

    dX = -1/2 L(t, X)^2 V dt + L(t, X) sqrt(V) dZ,
    V(t) = xi(t) exp(eta Y(t) - 1/2 eta^2 Var Y(t)),   Y(t) = sqrt(2H) int_0^t (t - s)^(H - 1/2) dW(s).

The variance never depends on the leverage, which is what makes a non-Markov base workable.
With the hybrid scheme (Bennedsen, Lunde and Pakkanen) the whole variance path is drawn up
front, by FFT convolution per chunk of 20,000 paths and stored in float32, and the particles
then march through it. Given that path, the Euler step for X is Gaussian with mean
X - 1/2 L^2 V dt + rho L sqrt(V) dW and variance (1 - rho^2) L^2 V dt, so Muguruza's
conditional estimator carries over without change (his paper calibrates a rough LSV model the
same way). The cost is memory: steps times particles. A 32-steps-a-day calibration of the
83-day SPY expiry with 200,000 particles would need 4 GB.

`rlsv.lift(H, n, T)` replaces the kernel with n exponentials, Y = sum_j c_j Z_j with
dZ_j = -x_j Z_j dt + dW, using the L2-optimal nodes and weights already fitted for lifted
rough Heston (Bayer and Breneis). The lifted model is Markov in (X, Z_1..Z_n) and simulated
exactly: over one step, dW and the n integrals int e^(-x_j (t + dt - s)) dW(s) are jointly
Gaussian with covariance dt, (1 - e^(-x_j dt)) / x_j and (1 - e^(-(x_j + x_k) dt)) / (x_j +
x_k), and Var Y(t) = c' G(t) c is known in closed form, so E[V(t)] = xi(t) holds with no
discretisation error. Its memory is n numbers per particle, and it runs in the C++ core:
`cpp/src/lsv.cpp` is now a template over the model, with the Heston QE step and the lifted
step as the two policies, so both share the barrier-synchronised regression.

```python
from vollab import rlsv
from vollab.rbergomi import RoughBergomi

m = RoughBergomi(0.035, eta=1.6, H=0.1, rho=-0.8)
lf = rlsv.lift(m.H, 8, 0.5)  # 8 exponentials, L2-optimal on [0, 0.5]
lev = rlsv.calibrate(m, lv, 0.5, 400, 200_000, estimator="conditional", lf=lf, backend="cpp")
x = rlsv.paths(m, lev, 400_000, every=4, lf=lf, backend="cpp")
rlsv.calibrate(m, lv, 0.5, 100, 60_000)  # hybrid scheme, numpy, uniform grid
```

Checks (`tests/test_rlsv.py`, `cpp/tests/test_lsv.cpp`): fed its own Dupire local variance,
E[V | X = x] estimated from 200,000 independent `rbergomi.simulate` paths (Gyongy), the
calibrated leverage has mean deviation from 1 under 0.01 and RMS under 0.03, and the
up-and-out call matches plain rough Bergomi within 4 standard errors. With eta = 0 the
up-and-out lands on the local-vol PDE. The lifted drivers match E[V] = xi, E[V^2] = xi^2
exp(eta^2 Var Y) to 1% and the cross moment E[V(t + dt) dW(t)] = xi eta sum_j c_j (1 -
e^(-x_j dt)) / x_j within 4 standard errors. Without leverage the rough base sits 1 to 3 vol
points under the SSVI target; with it, numpy and C++ reprice the smile within 0.3 vol points
and the forward stays a martingale. A deterministic variance gives leverage 1 to 1e-12 in
C++, and one thread or four give the same bits.

`python examples/spy_rough_lsv.py` (about 5 minutes with the C++ core) fits rough Bergomi to
the SPY short end of 7 November (H 0.110, eta 2.96, rho -0.90, xi from the eSSVI variance
swap curve) and Heston to the same surface (v0 0.060, kappa 8.6, theta 0.050, xi 2.20, rho
-0.76), then calibrates LSV on each base to the same eSSVI local vol at mixing fractions 0 to
1 (vol of vol scaled by the fraction) and prices three products on the 83-day expiry with
daily fixings.

The 8-factor lift misses Var Y(T) by 0.39%. Against the hybrid scheme, on the full rough base
at 4 steps a day with 100,000 particles:

| base | 90 / 95 / 100 / 104% vanilla error (vol pts) | up-and-out | down-and-out | fwd-start vol | time |
|---|---|---|---|---|---|
| hybrid, numpy | -0.04 / +0.07 / +0.22 / +0.37 | 14.480 (0.028) | 1.969 (0.012) | 14.24 | 59.7 s |
| 2-factor lift, C++ | +0.09 / +0.15 / +0.21 / +0.24 | 14.504 (0.028) | 1.833 (0.012) | 14.36 | 1.1 s |
| 4-factor lift, C++ | +0.06 / +0.16 / +0.30 / +0.41 | 14.493 (0.028) | 1.931 (0.012) | 14.35 | 1.4 s |
| 8-factor lift, C++ | +0.09 / +0.19 / +0.35 / +0.46 | 14.465 (0.028) | 1.996 (0.012) | 14.36 | 2.0 s |

The up-and-out does not tell the schemes apart. The down-and-out put does: two factors are 0.14
below the hybrid, eight are 0.03 above, within two combined standard errors. At 4 steps a day
the call wing is 0.4 vol points rich under both schemes, so that error is the step size, not
the lift: at 32 steps a day it goes away.

At 32 steps a day (2,656 steps), 200,000 particles and 400,000 pricing paths:

| fraction | up-and-out, Heston | up-and-out, rough | down-and-out, Heston | down-and-out, rough | fwd vol, Heston | fwd vol, rough |
|---|---|---|---|---|---|---|
| 0 | 12.008 | 11.986 | 2.244 | 2.227 | 17.57 | 17.54 |
| 0.25 | 12.479 | 12.334 | 2.081 | 1.995 | 17.12 | 17.09 |
| 0.5 | 13.481 | 12.993 | 1.966 | 1.827 | 16.38 | 16.36 |
| 0.75 | 14.439 | 13.931 | 1.890 | 1.743 | 15.52 | 15.31 |
| 1 | 15.071 | 14.831 | 1.868 | 1.808 | 14.69 | 14.06 |

Standard errors are 0.026 to 0.029 on the up-and-out and 0.011 to 0.013 on the down-and-out.
Every row reprices the four strikes within 0.11 vol points. At fraction 0 both bases reduce
to the same local vol model and agree within one combined standard error; from there they part. The
rough base prices the up-and-out up to 0.51 lower (at fraction 0.75) and the down-and-out up
to 0.15 lower, and at full mixing its forward-start ATM vol is 0.6 points lower. Its
down-and-out is not monotone: 1.743 at 0.75 and 1.808 at 1, a gap of four standard errors.
Three more calibration seeds at fractions 0.625, 0.75, 0.875 and 1 give means of 1.766, 1.743,
1.762 and 1.823 with a spread of about 0.01 per fraction, so the minimum is in the model, not
the noise. A
Heston LSV calibration takes 5.5 to 7.6 s and a rough one 17 to 19 s on 16 threads, pricing
included.

`build/bench_lsv` (1,888 steps, 200,000 particles, conditional estimator) first gave 116 ns
per particle step on one thread for 8 factors and 86 for 4, against 66 for Heston. That
version multiplied n + 1 normals by a dense (n + 1)-square root of the step covariance from
an eigendecomposition. The section below replaces it with a pivoted Cholesky factor.

## LSV follow-ups: a sparse lifted step, fused barrier Greeks, one-touch targets

![SPY one-touches under LSV](img/spy_lsv_touch.png)

**A cheaper lifted step.** The step covariance of (dW, dZ_1, ..., dZ_n) is close to
singular: at 32 steps a day the slow factors move with dW almost one for one (correlation
1.000 for the first three of eight on SPY's H = 0.11), while the fast ones are nearly
independent of everything. Truncating the eigendecomposition throws away the small
eigenvalues, and those carry the fast factors. A pivoted Cholesky factor that picks the
coordinate with the largest remaining variance relative to its own variance, and stops when
every remaining coordinate is below 1e-12 of its own variance, keeps each coordinate's
variance and correlations exact to 1e-12 whatever its scale. `rlsv.pivoted_cholesky`
returns the factor with rows in the original order: the row pivoted j-th has j + 1 nonzeros,
dW is pivoted first and needs one normal, and the C++ stepper reads each row's length from
its trailing zeros, so any root still works and a dense one costs what it did before. On the
SPY lift the factor has rank 8 of 9 at 32 steps a day and 44 multiply-adds instead of 81.
Measured with `build/bench_lsv`, old code and new on the same machine and the same synthetic
geometric lift:

| | old, dense root | new, dense root | new, pivoted root |
|---|---|---|---|
| 4 factors, 1 thread | 86.6 ns | 88.0 ns | 79.4 ns |
| 8 factors, 1 thread | 115.9 ns | 116.9 ns | 97.9 ns |
| 8 factors, 16 threads | 20.0 ns | 17.1 ns | 14.8 ns |

That is 16% at 8 factors, not the factor of two the multiply count suggests: the Gaussian
regression of the conditional estimator costs about 30 ns more per step than the kernel one
(Heston's conditional step is 67 ns against 35), and the ten normals and the exponential do not
shrink. The rough LSV tests now run both a triangular and a rotated dense root through the
same Black-Scholes repricing check.

**Fused calibration and pricing.** The particles that calibrate the leverage are already a
full LSV simulation, so `lsv.calibrate(..., monitor=k, carry=r - q)` (and the same in
`rlsv`) records each particle's terminal log-spot and its running minimum and maximum over
the fixings every k steps. Because the C++ calibration and `paths` draw from the same
chunked streams in the same order, the watched particles are bit for bit the paths
`paths` produces with the calibration seed (a gtest and two Python tests check this for
both bases and both backends). One pass prices every single and double barrier, one-touch
and vanilla on the expiry, and a Greek by bump and recalibration reuses the random numbers
exactly. On the SPY 83-day surface, rough Bergomi base at mixing 0.75, 32 steps a day,
200,000 particles, four seeds each:

| | value | delta | gamma | vega per vol point |
|---|---|---|---|---|
| down-and-out put (K = S, 0.9 S), common seeds | 1.755 (0.019) | 0.01590 (0.00077) | -0.00085 (0.00032) | -0.1020 (0.0021) |
| same, independent seeds | | 0.01610 (0.00258) | -0.00113 (0.00078) | -0.1071 (0.0080) |
| one-touch at 0.95 S, common seeds | 0.3980 (0.0014) | -0.01071 (0.00008) | 0.00012 (0.00001) | 0.01669 (0.00023) |
| same, independent seeds | | -0.01073 (0.00010) | 0.00013 (0.00008) | 0.01562 (0.00047) |

Numbers in brackets are the standard deviation across seeds. Spot is bumped by 1% sticky
strike (the local variance at a fixed dollar strike stays put, so lv(t, k) becomes
lv(t, k + ln 1.01)) and vol by a parallel 1 point shift of the implied surface before the
local vol is rebuilt. Common seeds cut the spread of the down-and-out delta by 3.4 times,
its gamma by 2.4 and its vega by 3.8. A fused price agrees with fresh paths on another
seed within 4 standard errors, so the McKean-Vlasov coupling between particles does not
show at 200,000.

**Mixing fraction against vanna-volga one-touches.** There is no free source of equity
barrier quotes, so the target is the FX convention: Castagna-Mercurio vanna-volga on the
25 delta put, ATM and 25 delta call of the 83-day eSSVI slice, with the market survival
weights (vanna weight gamma, volga weight 0.5 + 0.5 gamma) of Bossens, Rayee, Skantzos and
Deelstra, daily fixings by the Broadie-Glasserman-Kou shift. It does not work at this
expiry. The vanna-volga touch probabilities from 91% down are flat to rising (0.265 at 91,
0.266 at 89) and at 85% they are 5 times Black-Scholes, which no arbitrage-free model
gives. Fitting on the barriers with survival gamma of at least 0.6 (the range where the
earlier SPY study validated the weights), the RMSE is 5.3 probability points at fraction 0
for a Heston base and 5.4 for a rough one and only rises with the fraction, so the fit sits
on the boundary. On the fitted barriers mixing moves the touch probabilities by 1 to 4
points, less than the vanna-volga error. The study does say what mixing does to one-touches: more vol of vol
lowers every touch probability, most on the upside, where the 107% touch goes from 0.361
under local vol to 0.283 (Heston) and 0.288 (rough) at full mixing.

**A floor from the conditional widths.** The Rao-Blackwellised estimator needs a floor on
each particle's Gaussian width when Feller fails. The floor so far was a multiple of the
Silverman bandwidth of x; `floor="width"` makes it a multiple of the RMS conditional width
of that step instead. On the SPY Heston parameters (Feller ratio 0.18) with their own
Heston local variance as target, so that the exact leverage is 1, at 8 steps a day and
200,000 particles (`examples/lsv_floor.py`):

| multiplier | Silverman RMS | worst slice | mean | width RMS | worst slice | mean |
|---|---|---|---|---|---|---|
| 0.05 | 0.0148 | 0.0236 | +0.0001 | 0.0180 | 0.0340 | -0.0020 |
| 0.1 | 0.0127 | 0.0219 | +0.0002 | 0.0164 | 0.0258 | +0.0003 |
| 0.2 | 0.0111 | 0.0204 | -0.0001 | 0.0145 | 0.0254 | +0.0007 |
| 0.4 | 0.0101 | 0.0192 | +0.0009 | 0.0132 | 0.0222 | +0.0002 |
| 0.8 | 0.0170 | 0.0270 | +0.0050 | 0.0116 | 0.0212 | -0.0007 |

RMS and mean are of L - 1 on 21 points within 1.5 sd at five slices, over two seeds.

The width floor loses: its best RMS is 0.0116 at a multiplier of 0.8, against 0.0101 for
the Silverman floor at 0.4. Both rules are unbiased within the noise at those settings (mean of
L - 1 under 0.001), so the difference is variance; at 0.8 the Silverman floor starts to
oversmooth and its mean drifts to +0.005. The RMS conditional width scales
like the square root of the step, which at 8 steps a day is several times smaller than the
Silverman bandwidth for most of the expiry, and a floor that small lets a few low-variance particles dominate the
weights. The default stays Silverman; its multiplier of 0.1 gives 0.0127 and 0.4 would be
better on this case.

---

[All write-ups](README.md) · Next: [Path-dependent volatility](pdv.md)
