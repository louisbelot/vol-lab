# Rough Heston

## Jumps and rough Heston on the short end

Every model here hands `fourier.cos` a characteristic function of X = ln(F_T / F). For the
Levy models (`levy.py`) that is exp(T (psi(u) - i u psi(-i))), where psi is the Levy
exponent and the second term is the martingale correction, so each model only writes psi:
Merton's normal jumps, Kou's double exponential, variance gamma and CGMY. Bates multiplies
the Heston characteristic function by the Merton jump factor. `fourier.cos_price` takes the
COS interval from the first, second and fourth cumulants, which it reads off the Taylor
coefficients of ln E[e^(zX)] on a small circle (a 64-point FFT), so no model needs its
cumulants written out.

The checks do not reuse the pricing path: Merton against its Poisson mixture of
Black-Scholes prices to 1e-10, Kou against 400,000 exact compound-Poisson paths, cumulants
against the closed forms, Bates against Heston with no jumps and Merton with frozen
variance, and CGMY (Y = 0.5, 1.5 and 1.98) and variance gamma (T = 0.1 and 1) against Fang
and Oosterlee's reference prices to 1e-8. Variance gamma at T = 0.1 needed the default
L = 12; at their L = 10 the truncated tail costs 7.6e-8.

**Rough Heston.** El Euch and Rosenbaum show that the rough Heston characteristic function
is exp(lam theta I^1 h + v0 I^(1-alpha) h), where alpha = H + 1/2 and h solves the
fractional Riccati equation D^alpha h = -(u^2 + iu)/2 + (i u rho nu - lam) h + nu^2 h^2 / 2.
Since h = I^alpha F(h), the second term is just the ordinary integral of F(h), so both
pieces are trapezoid sums over the grid the solver already has. The usual solver is the
fractional Adams predictor-corrector of Diethelm, Ford and Freed. Its explicit predictor
is unstable at the frequencies COS needs: the linearized equation has a rate of order
nu |u| sqrt(1 - rho^2) and the step enters as dt^alpha, which shrinks slowly when alpha is
0.6. With 200 steps on T = 1 it returns NaN from u = 150 on, and below that it adds 1e-3
of noise to an out-of-the-money call (Boyarchenko and Levendorskii make the same point
about Adams in their 2024 paper). The version here keeps the Adams weights but makes the
corrector implicit. The equation for h_{k+1} is then a quadratic, solved in closed form
with the root that stays continuous with h_k, and it is stable at any u.

The checks: at H = 1/2 the scheme is the trapezoid rule and reproduces Heston with errors
2.8e-5, 6.9e-6 and 1.7e-6 at 100, 200 and 400 steps (order two exactly). E[int V dt],
read off the first cumulant, matches theta T + (v0 - theta) T E_(alpha,2)(-lam T^alpha)
with E the Mittag-Leffler function. The short-maturity ATM skew matches the leading-order
formula rho nu / (2 sqrt v0) T^(H - 1/2) / Gamma(H + 5/2): the ratio of the two is 0.946,
0.973, 0.988 and 0.994 at T = 1e-3, 1e-4, 1e-5 and 1e-6, so the skew blows up like
T^(-0.4) where Heston's stays flat at rho xi / (4 sqrt v0). One price takes 63 ms with 512
COS terms and 200 time steps.

**Lifted Heston.** Abi Jaber's lift writes the kernel t^(alpha-1) / Gamma(alpha) as a sum
of n exponentials, with weights c_i and speeds x_i from a geometric partition of its
Laplace measure, and gets an n-factor Markov model. Its Riccati system
psi_i' = -x_i psi_i + F(sum c_j psi_j) is stiff (x_i reaches 137 at n = 20), so it is
stepped with the exponential integrator ETD2RK, which is exact on the linear part. One
factor at speed zero is Heston, and a test checks that to 1.7e-5 with 800 steps. The
lift has a simulator, the implicit Euler scheme from the paper, and its prices converge to
the Fourier ones as the step shrinks. With v0 = theta = 0.02, lam = 0.3, nu = 0.3,
rho = -0.7 and H = 0.1, the largest vol gap to the Adams solution between 1.5 ATM standard
deviations below the forward and 1 above, in vol points:

| expiry | n = 10 | n = 20 | n = 40 | n = 160 |
|---|---:|---:|---:|---:|
| 1 month | 1.04 | 0.55 | 0.30 | 0.11 |
| 6 months | 0.62 | 0.35 | 0.21 | 0.09 |
| 2 years | 0.65 | 0.38 | 0.23 | 0.11 |

With the paper's partition (r_n = 1 + 10 n^(-0.9)) the 20-factor kernel is only 85% to
93% of the true one between 0.01 and 1 year, and the error falls slowly with n.

**Fit to the SPY short end.** `examples/spy_jumps.py` fits Heston, Bates, Kou and rough
Heston to eight expiries from 9 to 104 days (6 November close), with the same
spread-weighted vol errors between 5 and 95 delta as the other calibrations:

| days | quotes | Heston | Bates | Kou | rough Heston |
|---:|---:|---:|---:|---:|---:|
| 9 | 74 | 0.89 | 0.62 | 3.41 | 0.79 |
| 13 | 86 | 0.95 | 0.79 | 3.44 | 0.93 |
| 20 | 66 | 0.54 | 0.27 | 1.16 | 0.50 |
| 27 | 76 | 0.45 | 0.11 | 0.87 | 0.43 |
| 34 | 85 | 0.44 | 0.31 | 1.02 | 0.34 |
| 47 | 75 | 0.31 | 0.22 | 1.76 | 0.25 |
| 69 | 50 | 0.31 | 0.14 | 2.35 | 0.34 |
| 104 | 58 | 0.40 | 0.39 | 3.13 | 0.29 |

Bates wins on every expiry but the last. Its jumps are rare and large: 0.21 a year with a
mean log jump of -0.26 and a standard deviation of 0.27, on top of a Heston part with
v0 = 0.056, kappa = 20 (at its bound) and rho = -0.78. A start at half a jump a year
found a worse minimum with 20 tiny jumps a year, so the example runs three starts and keeps
the cheapest. Kou, with a constant diffusion vol, has nothing to carry the ATM term
structure and puts all its jumps on the downside (p = 6e-11). Rough Heston chose H = 0.32,
lam = 3.6 and nu = 1.19 and barely beats Heston: with a flat theta it spends its
parameters on the ATM level term structure instead of the skew.

The ATM skew (minus the slope of a quadratic fit between 25 and 75 delta) says the same.
The market's goes from 1.54 at 9 days to 0.52 at 160, a log-log slope of -0.40. Heston
and rough Heston start at 1.84 and 1.92, about 0.3 too steep through 20 days, and Bates
starts at 1.535. The 104 day smile shows what none of them does: more than about 30%
under the forward the market's put wing keeps rising in a straight line, and Heston,
Bates and rough Heston end 6 to 7 vol points under it at the last quote.

![jumps and rough Heston on SPY](img/spy_jumps.png)

## Few-factor lifts: an L2-optimal kernel

The geometric partition above needs 160 factors to get within 0.1 vol points of rough
Heston. Bayer and Breneis (2023) choose the nodes instead: pick weights c_i and speeds x_i
to minimize the L2 distance between t^(H-1/2) / Gamma(H+1/2) and sum c_i e^(-x_i t) on
[0, T]. That distance has a closed form. The kernel's own squared norm is
T^(2H) / (2H Gamma(H+1/2)^2), its inner product with e^(-x t) is
x^(-H-1/2) P(H+1/2, x T) with P the regularized lower incomplete gamma function, and two
exponentials give (1 - e^(-(x_i+x_j) T)) / (x_i + x_j). `rough_heston.kernel_error` is
that formula (a test checks it against adaptive quadrature to 1e-9), and
`rough_heston.kernel_fit` minimizes it over log c and log x with BFGS. It grows the set
one node at a time: the n-node start is the (n-1)-node optimum with the new node tried in
every gap, below the smallest speed and above the largest, plus the old nodes re-spread
over n points. A plain warm start that only appended a faster node stalled at 8 and 10
nodes; with every slot tried the error falls at each step, and at three nodes the result
matches the best of 30 random starts.

The relative error depends only on n and H, since rescaling t rescales every speed. For
H = 0.1 (`examples/lift_kernel.py`):

| n | L2-optimal | partition | optimal speeds |
|---:|---:|---:|---|
| 1 | 0.552 | 0.790 | 1.08 |
| 2 | 0.374 | 0.688 | 0.81, 180 |
| 3 | 0.269 | 0.626 | 0.67, 57, 9.5e3 |
| 4 | 0.201 | 0.584 | 0.58, 30, 1.8e3, 3.0e5 |
| 6 | 0.120 | 0.530 | 0.46 to 1.1e8 |
| 8 | 0.076 | 0.497 | 0.40 to 1.8e10 |

The log error is close to linear in sqrt(n), with slope -1.10 between n = 1 and 10, the
exp(-c sqrt(n)) shape of the bound in the paper. The optimal speeds spread over ten decades: they spend nodes on the
singularity at zero, where the L2 norm puts its weight. The ETD2RK Riccati step is exact
on the linear part, so a speed of 1e10 costs nothing.

Prices tell the same story more strongly. With the kernel fitted once on [0, 2y] and the
parameters of the lifted Heston table above, the largest vol gap to the Adams solution
between 1.5 ATM standard deviations below the forward and 1 above, in vol points:

| kernel | n | 1 month | 6 months | 2 years |
|---|---:|---:|---:|---:|
| L2-optimal | 1 | 1.864 | 0.248 | 0.066 |
| L2-optimal | 2 | 0.689 | 0.157 | 0.044 |
| L2-optimal | 3 | 0.126 | 0.131 | 0.030 |
| L2-optimal | 4 | 0.055 | 0.113 | 0.021 |
| L2-optimal | 8 | 0.024 | 0.021 | 0.007 |
| partition | 20 | 0.554 | 0.364 | 0.392 |
| partition | 160 | 0.116 | 0.093 | 0.114 |

Four fitted factors beat 160 partition factors at every expiry. At one month the gap stops
falling near 0.02 from six factors on, which is the size of the time-stepping error of
the two solvers rather than the kernel.

![L2-optimal lift](img/lift_kernel.png)

## L1 or L2: which kernel error the lift should minimise

The L2 fit above is a natural first choice, but Bayer and Breneis (2023, Weak Markovian
approximations of rough Heston) prove that for rough Heston the weak error of the lift is
bounded by the L1 error of the kernel, int_0^T |K(t) - sum c_i exp(-x_i t)| dt, and that
nodes chosen for L1 converge much faster. `rough_heston.kernel_l1` computes that error
exactly: it finds the sign changes of K minus the exponential sum by bisection on a
log-spaced grid, then sums the absolute increments of the closed-form antiderivative
t^alpha / Gamma(alpha + 1) - sum c_i (1 - exp(-x_i t)) / x_i between them. Moving a node
moves the crossings, but the integrand is zero there, so the gradient only needs the signs
of the pieces and is exact too. `kernel_fit(H, n, T, "l1")` runs BFGS on that value and
gradient in log coordinates, growing one node at a time from the n - 1 solution with
the same multistart as the L2 fit. The L1 problem is scale free (the fit on [0, T] is the
fit on [0, 1] with c scaled by T^(H - 1/2) and x by 1/T), so the fit runs on the unit
interval. Ten nodes take 7.5 s. The tests check the error against adaptive quadrature to
1e-9, the gradient against differences, and the 3-node fit against 8 random starts.

On the setup of their Table 3 (H = 0.1, v0 = 0.02, lam = 0.3, nu = 0.3, rho = -0.7,
T = 0.01, 301 log-strikes in [-1, 0.5] sqrt(T), nodes fitted on [0, T]) the largest
relative vol error against the Adams solution at 2000 steps (2.5e-6 relative from the
1000-step one) reproduces their numbers (`examples/lift_norms.py`, a few minutes, prints
every table in this section and draws the chart):

| n | L1, here | L1, paper | L2, here | L2, paper |
|---|---|---|---|---|
| 1 | 7.308% | 7.348% | 0.894% | 0.894% |
| 2 | 2.035 | 2.050 | 0.647 | 0.650 |
| 3 | 0.732 | 0.738 | 0.552 | 0.553 |
| 4 | 0.304 | 0.306 | 0.427 | 0.427 |
| 6 | 0.068 | 0.069 | 0.236 | 0.236 |
| 8 | 0.019 | 0.019 | 0.128 | 0.128 |
| 10 | 0.006 | 0.004 | 0.070 | 0.070 |

The L2 column agrees to the third digit and L1 to 1% up to six nodes. At 7, 9 and 10
nodes our L1 fit is a little worse than theirs; they find the nodes with a different
algorithm and the L1 landscape has several local minima there. With one to three nodes
the L2 fit is better, from four on L1 wins and keeps a convergence rate the L2 fit lacks.
Over a whole surface (25 expiries from 0.04 to 1 year, nodes fitted on [0, 1]) the
crossover moves to six nodes: 2.04% against 1.63% at four, 0.44% against 0.63% at six,
0.12% against 0.29% at eight.

The argument is specific to affine models, where the characteristic function solves a
Riccati equation that is linear in the kernel. Rough Bergomi is not affine: its variance
is exp(eta Y - eta^2 Var(Y) / 2) with Y a Gaussian Volterra process, so its law depends
on int K^2, which is the L2 error. To see whether that matters, the same experiment runs
on rough Bergomi (Bayer, Friz and Gatheral's xi = 0.235^2, eta = 1.9, H = 0.07,
rho = -0.9) with daily monitored barriers at three months. The reference simulates
(Y, W) on the 63 dates exactly by a Cholesky factor of their joint covariance; the lifts
use `rlsv.lifted`, which steps the n OU factors exactly too. Both use the same Euler step
for the log price, so the only difference is the kernel. One million paths each:

| lift minus exact, bp of spot (gap / se) | down-and-out put 85 | up-and-out call 110 |
|---|---|---|
| L1, 2 factors | -13.5 (-36) | -0.5 (-1) |
| L1, 4 factors | -13.0 (-35) | 8.4 (21) |
| L1, 8 factors | -7.6 (-20) | 5.1 (13) |
| L2, 2 factors | -9.6 (-25) | 8.8 (22) |
| L2, 4 factors | -3.1 (-8) | 2.0 (5) |
| L2, 8 factors | -0.6 (-1.7) | 0.5 (1.3) |

Here the order flips: eight L1 factors are still 20 standard errors off on the
down-and-out put, while eight L2 factors are within two. The L1 nodes buy their accuracy
near t = 0 with very fast factors (up to 1.9 x 10^5 per year at eight nodes), and fit K in
L1 rather than K^2: at eight nodes the lifted Var(Y_T) is 15.9% short of T^(2H), against
2.0% for the L2 fit. So the right norm follows the model: L1 for rough Heston, L2 for
rough Bergomi.

![L1 and L2 lifts](img/lift_norms.png)

The lifted Monte Carlo in `LiftedHeston.simulate` used an implicit Euler step for the
factors, which damps the fast ones: a factor with x dt = a keeps 2 / (a + 2) of its
stationary variance, so 1/26 at a = 50. With `scheme="exact"` it steps the factors as OU
processes given the variance at the start of the step, drawing the factor increments and
the Brownian increment together from their joint Gaussian law (covariance (1 - exp(-(x_i +
x_j) dt)) / (x_i + x_j), and (1 - exp(-x_i dt)) / x_i with dW). With a low vol of vol (nu
= 0.05, where the variance floor rarely binds) and six L1 nodes, 12 steps a year price
calls within 0.5 standard errors of the Fourier value with 400k paths, where the implicit
step is 4.6 standard errors rich. With the Table 3 parameters at one year both schemes are
4 to 60 standard errors rich (more for higher strikes), and the cause is the floor at
zero: at 200 steps the lifted variance is negative on 41% of path-steps, and max(V, 0)
averages 16% above theta. A positivity-preserving weak scheme (Bayer and Breneis, 2024) is
the fix for that, not a smaller step; it is the next section.

## A weak scheme for the lift, and nodes that suit it

`LiftedHeston.simulate(..., scheme="weak")` is the scheme of Bayer and Breneis (2024,
Efficient option pricing in the rough Heston model using weak simulation schemes). Write
the factors as Z with V = v0 + c.Z, so dZ_i = (-x_i Z_i + lam (theta - V)) dt +
nu sqrt(V) dW, the same Brownian increment for every factor. The generator splits in two.
The drift part is linear, dZ = (A Z + b) dt with A = -diag(x) - lam 1 c^T, and is solved
exactly: `drift_flow(h)` takes the matrix exponential of the bordered matrix [[A, b], [0, 0]],
which needs no inverse of A and works when a node is zero. The noise part moves every factor
by the same amount, so V alone follows dV = nu (sum c) sqrt(V) dW, a squared Bessel process
of dimension zero. Its step is the three-point law of Lileika and Mackevicius:
with z = nu^2 (sum c)^2 h and A = (6 + sqrt 3) / 4, the nodes are V + A z -+ sqrt((3V +
A^2 z) z) and V + (A - 3/4) z, and the weights solve the moment equations. The nodes are
never negative, so V stays at or above zero without any floor. The vol step is half a
drift flow, a three-point draw, and another half drift flow. The log price uses
int sqrt(V) dW = (dZ_j + x_j int Z_j - lam theta h + lam int V) / nu for the slowest
factor j, trapezoid integrals, and a Black-Scholes step for the part orthogonal to W, done
before or after the vol step with probability one half each.

The tests check the three-point law against the moments of the zero-dimension squared
Bessel process (exact to the fourth, the fifth off by O(z^3)), the drift flow against
`solve_ivp`, and the one-factor lift with x = 0 against Heston Fourier prices with the
Feller condition violated (8 steps a year, 400k paths, within 3 se, and the mean of V_T
exact). The paper's Table 2 setup (lam = nu = 0.3, theta lam = V0 = 0.02, rho = -0.7,
H = 0.1, T = 1, 16 log-strikes in [-0.1, 0.05], their BL2 nodes) reproduces almost to the
digit. The errors here are against the lift's own Fourier price; the paper's include the
lift's own error of about 0.01%, which is why its smallest entries sit a little higher:

| M | weak N=2 | paper | weak N=3 | paper | Euler N=2 | paper |
|---|---|---|---|---|---|---|
| 1 | 25.02% | 25.10% | 32.32% | 32.36% | 17.88% | 17.95% |
| 4 | 7.25 | 7.16 | 16.53 | 16.58 | 17.35 | 13.92 |
| 8 | 2.66 | 2.40 | 8.85 | 8.81 | 14.51 | 12.14 |
| 16 | 0.68 | 0.67 | 3.53 | 3.54 | 11.00 | 9.67 |
| 32 | 0.19 | 0.18 | 0.96 | 1.07 | 7.39 | 6.77 |
| 64 | 0.03 | 0.05 | 0.35 | 0.28 | 4.50 | 4.16 |

Our Euler column is the implicit factor step from before, not quite the paper's
fully drift-implicit one, so it agrees only roughly. With two factors the weak scheme is under 1% somewhere between 8 and 16 steps a year,
where Euler is still at 2.4% after 128, and the weak scheme never produces a negative
variance. The three-factor nodes converge more slowly because the fastest one
(46.8 a year) is stiffer.

That last point decides which lift to simulate. With six L1 nodes fitted on three months the
fastest factor runs at 18,000 a year, and a daily step then gives the three-point draw
z = 1.4 against V = 0.02: nearly all the noise lands in one step and the drift flow has
to undo it. ATM put bias against each lift's own Fourier price, one million paths
(`examples/rough_heston_weak.py` prints every table here and draws the chart):

| L1 factors | fastest node | 1 step a day | 4 | 16 | 64 |
|---|---|---|---|---|---|
| 2 | 61 | -0.90 bp (-1.6 se) | -0.80 (-1.5) | -0.59 (-1.1) | 0.00 (0.0) |
| 3 | 344 | -0.95 (-1.7) | -0.78 (-1.4) | -0.88 (-1.6) | -0.32 (-0.6) |
| 4 | 1494 | -2.84 (-5.2) | -0.87 (-1.6) | -1.00 (-1.8) | 0.00 (0.0) |
| 6 | 18061 | -9.13 (-16.8) | -2.91 (-5.3) | -0.93 (-1.7) | -0.47 (-0.9) |

(Every column uses the same seed, so the noise is correlated along a row.) The same holds
for daily monitored barriers at three months, 2M paths for the weak scheme:

| bp of spot (se) | put 95 | down-and-out put 100/85 | up-and-out call 100/110 |
|---|---|---|---|
| weak, 3 factors, 1 step a day | 127.95 (0.29) | 124.47 (0.19) | 216.86 (0.18) |
| weak, 3 factors, 32 a day | 128.79 (0.29) | 124.67 (0.19) | 217.85 (0.18) |
| weak, 6 factors, 1 a day | 117.97 (0.29) | 129.13 (0.18) | 199.38 (0.18) |
| weak, 6 factors, 32 a day | 128.62 (0.29) | 124.34 (0.19) | 217.70 (0.18) |
| Euler, 6 factors, 16 a day | 132.24 (0.42) | 125.39 (0.26) | 219.99 (0.26) |

Fourier gives 128.36 and 128.40 bp for the put on the two lifts. The three-factor lift is
done at one step a day; the six-factor lift needs 16 or more, and Euler on it is still 4 bp
rich on the put at 16 a day because of its floor. Converged, the two lifts agree on the
barriers to 0.3 bp, so this is a rough Heston barrier price, and the first one this repo
could produce: the earlier Euler and exact-OU steps both broke on the variance floor.

![weak scheme](img/rough_heston_weak.png)

Bayer and Breneis pick nodes for simulation with a penalised L2 fit (their BL2) that keeps
the fast nodes slow. I did not reproduce that fit. The simpler version of the same idea
is `kernel_fit(..., x_max=cap)`, the L1 or L2 fit with the nodes bounded by L-BFGS-B. A
cap tight enough to bind costs kernel error and pulls the other nodes down with it; at 200
a year, six nodes collapse onto four distinct ones, three of them at the cap. Against the rough model itself
(Adams at 4000 steps, T = 0.25, 11 strikes from 0.86 to 1.11, 4M paths,
`examples/lift_caps.py`, with the C++ backend):

| L1 factors | cap | fastest | L1 error | lift alone | weak, 1 step a day | 4 a day |
|---|---|---|---|---|---|---|
| 3 | none | 344 | 0.024 | 0.55% | 0.93% | 0.57% |
| 3 | 200 | 200 | 0.026 | 0.78 | 0.92 | 0.77 |
| 4 | none | 1494 | 0.011 | 0.23 | 2.15 | 0.37 |
| 4 | 500 | 500 | 0.015 | 0.46 | 1.04 | 0.49 |
| 6 | none | 18061 | 0.003 | 0.05 | 5.18 | 1.27 |
| 6 | 2000 | 2000 | 0.006 | 0.20 | 2.15 | 0.36 |
| 6 | 500 | 500 | 0.014 | 0.47 | 1.03 | 0.50 |

The cap does what it should for the six-factor lift (5.2% down to 1.0% at a step a day),
but at one step a day nothing gets below about 0.9%, whichever nodes are used. That floor
is the scheme's own error in the slow part of the model, not the kernel. At four steps a
day the best choices are four free nodes or six capped at 2000 (0.37% and 0.36%), so the
cap buys an extra two factors' worth of kernel accuracy at the same step.

`LiftedHeston.monitored(T, n_steps, n_paths, every, backend="cpp")` returns the terminal
log price, the running minimum and maximum over every `every`-th step, and V_T. The C++
version (`vl::lifted_weak`, one path at a time in chunks of 4096 with a Xoshiro stream per
chunk) gives the same numbers on any thread count. For 200k paths over 252 steps with
six factors it takes 2.9 s on one thread and 0.31 s on 16, against 8.7 s for the numpy
path.

## The lift as a pricer inside the SPY fit

`LiftedHestonXi` is the lift on a forward variance curve: since the lifted h is also the
kernel convolved with F(h), the same identity as for `RoughHestonXi` gives
ln E[e^(iuX_T)] = int_0^T (F(h) + lam h)(T - s) xi(s) ds, so it reuses the lift's
exponential Runge-Kutta Riccati step and the cumulative integral read off at the curve's
knots. With a flat curve it matches `LiftedHeston` to 3e-6 at 200 steps (the two integrate
different but equivalent forms), and with six L1 nodes it is within 1e-4 vol of the Adams
solution on a stepped curve.

A calibration changes H at every step, and refitting the nodes each time would cost more
than the pricing. `kernel_table(n, norm)` fits the unit-interval nodes once on 40 values
of H in [0.01, 0.4] and interpolates log c and log x with a cubic spline. The nodes move
smoothly in H on that range (past 0.43 the slowest node runs to zero speed and the fit
degenerates, which is why H is capped at 0.4), and the interpolated kernels are within
1e-10 of the L1 optimum between grid points. `rough_pade.calibrate(..., lift=n)` then
fits (lam, nu, rho, H) and the exponential xi curve with the lift in place of the rational
approximation; on synthetic smiles from a 3-factor lift it recovers all seven parameters
to 2e-3.

On the cached 18 Nov SPY snapshot (the 17 Nov close), 8 expiries from 10 to 101 days
(`examples/spy_rough_lift.py`, about three minutes):

| pricer | fit (s) | ms per cf | lam | nu | H | vol RMSE | rough model at the lift's parameters |
|---|---|---|---|---|---|---|---|
| Pade | 11.9 | 4.4 | 2.52 | 0.922 | 0.280 | 0.55 | |
| lift 2, L1 | 26.8 | 5.6 | 1.92 | 0.793 | 0.221 | 0.56 | 0.61 RMSE, 0.87 pts worst gap |
| lift 3, L1 | 16.2 | 5.4 | 2.28 | 0.872 | 0.261 | 0.55 | 0.56, 0.21 |
| lift 3, L2 | 39.1 | 5.4 | 0.393 | 0.431 | 0.060 | 0.57 | 0.71, 0.97 |
| lift 4, L1 | 20.7 | 7.5 | 2.47 | 0.910 | 0.275 | 0.55 | 0.55, 0.07 |

Every lift fits the smiles about as well as the rough model, so the fit error alone says
nothing about the kernel. The last column does: reprice the rough model at the lift's
parameters and see how far it lands from the lift. With L1 nodes the parameters walk
toward the Pade fit as factors are added, and at four factors the two models agree to 0.07
vol points. The 3-factor L2 lift absorbs its kernel error into the parameters instead
(H = 0.06, lam = 0.39), and the rough model at those parameters misses by a vol point. The
lift is not faster than the rational form here (100 Riccati steps against 24 quadrature
nodes); what it adds is a Markov model with the calibrated parameters that can be
simulated, which the rational approximation does not give.

## Rough Heston on a forward variance curve

With a flat theta, rough Heston has to spend v0, lam and theta on the ATM term structure,
and on SPY that is most of what it fits. El Euch and Rosenbaum (2018, Perfect hedging in
rough Heston models) let theta depend on time and write the characteristic function in
terms of the forward variance curve xi(t) = E[V_t] instead:

ln E[e^(iuX_T)] = int_0^T chi(u, T - s) xi(s) ds,
chi(u, r) = -(u^2 + iu)/2 + i u rho nu h(u, r) + nu^2 h(u, r)^2 / 2,

with h the same fractional Riccati solution as before. Since D^alpha h = F(h) and
F(h) = chi - lam h, chi is just f + lam h on the solver's grid, so the new model reuses
the Adams solver unchanged. Linearizing at u = 0 gives chi = -iu/2 exactly, so the first
cumulant is -int xi / 2 for any lam, and the model reprices any variance swap curve by
construction. `RoughHestonXi` takes a piecewise flat `varswap.ForwardVariance`; it
integrates chi cumulatively by trapezoids and reads the integral off at the curve's knots,
so the jumps in xi cost no accuracy.

Checks: with xi set to the flat-theta model's own mean curve, the two agree to 8e-6 at 800
steps, with errors falling by a factor of about 3 per halving of the step (the order
1 + alpha the h ~ r^alpha behavior near zero allows). At H = 1/2 with lam = 0 and a flat
curve it is Heston without mean reversion, with order-two convergence. The first cumulant
equals int xi to 1e-9 at maturities inside and past the last knot, and a fit to synthetic
smiles recovers nu, rho and H to 2e-3 and the curve to 1e-4.

`rough_heston.calibrate_xi` fits (lam, nu, rho, H) together with one xi level per expiry,
started from the ATM total variances, and with `jumps` adds an independent Merton jump
part (`levy.Jumps`) started from the jump-free fit. `examples/spy_rough_xi.py` runs it on
the same eight SPY expiries as above (6 November close), next to Bates, flat-theta rough
Heston and rough Heston on the variance swap curve read off the eSSVI surface:

| days | quotes | Bates | rough, flat theta | rough, strip xi | rough xi | rough xi + jumps |
|---:|---:|---:|---:|---:|---:|---:|
| 9 | 74 | 0.62 | 0.79 | 1.93 | 0.68 | 0.25 |
| 13 | 86 | 0.79 | 0.93 | 2.34 | 0.54 | 0.39 |
| 20 | 66 | 0.27 | 0.50 | 1.43 | 0.46 | 0.15 |
| 27 | 76 | 0.11 | 0.43 | 0.96 | 0.39 | 0.05 |
| 34 | 85 | 0.31 | 0.34 | 0.81 | 0.32 | 0.08 |
| 47 | 75 | 0.22 | 0.25 | 0.64 | 0.24 | 0.12 |
| 69 | 50 | 0.14 | 0.34 | 1.65 | 0.34 | 0.07 |
| 104 | 58 | 0.39 | 0.29 | 0.60 | 0.30 | 0.10 |

Rough Heston on a fitted curve with Merton jumps beats Bates on all eight expiries, by a
factor of two to five past 20 days. Its parameters: H = 0.34, nu = 1.0, rho = -0.82,
lam = 13.7, and 0.21 jumps a year with a mean log size of -0.27 and a standard deviation
of 0.30, almost exactly Bates' jumps (0.21, -0.26, 0.27). Without jumps rough Heston on a
fitted curve takes H = 0.27 and clearly beats the flat-theta version only at 9 and 13
days, then ties it: the free curve fixes the ATM level, but a diffusion still cannot make
the 9 day put wing, which the bottom left panel shows near 68% vol at ln(K/F) = -0.25.

The model-free curve is the surprise. The variance swap strip is the log contract, so it
includes all the variance in the far wings; interval by interval it runs 2 to 13 vol
points above the ATM curve and is bumpy (36% between 9 and 13 days, 18% between 13 and 20), because each expiry's wing
extrapolation moves it. A diffusion on that curve has to produce the ATM level with too
much variance, so the fit pushes H to its bound of 0.01 and is the worst model in the
table. The fitted curves sit between ATM and the strip. The jump model's curve plus its
jump variance 2 lam_J (e^(mu + delta^2/2) - 1 - mu) comes within 1.3 vol points of the
strip on every interval past 20 days except 47 to 69, where the strip jumps to 27%.

The ATM skew term structure (25 to 75 delta quadratic fit) separates the models at the
front: the market has 1.54 at 9 days and 0.64 at 104. Bates gives 1.535 and 0.630, rough
Heston with jumps 1.676 and 0.630, and both rough Heston fits without jumps start at 1.92
to 1.96. Rough volatility alone overshoots the front of the skew here; the jumps carry it.

![rough Heston on a forward variance curve](img/spy_rough_xi.png)

`examples/spy_rough_dates.py` repeats the fit on the seven SPY sessions cached between
19 October and 6 November, with the same eight target expiries. Mean spread-weighted
RMSE over the expiries, in vol points:

| quotes (UTC) | Bates | rough xi | rough xi + jumps |
|---|---:|---:|---:|
| 2026-10-19 20:37 | 0.26 | 0.38 | 0.14 |
| 2026-10-21 03:56 | 0.25 | 0.38 | 0.14 |
| 2026-10-23 02:06 | 0.23 | 0.36 | 0.09 |
| 2026-10-23 20:00 | 0.26 | 0.40 | 0.16 |
| 2026-10-27 19:08 | 0.26 | 0.36 | 0.15 |
| 2026-10-29 01:31 | 0.28 | 0.40 | 0.16 |
| 2026-11-07 13:42 | 0.36 | 0.41 | 0.15 |

The ranking holds on every session: rough Heston with jumps first, Bates second, and rough
Heston without jumps last. The fit quality is stable, the parameters are not. With jumps,
H ranges from 0.14 to 0.47 and lam from 0.2 to 13.7, on two sessions the mean log jump
sits at its bound of -0.6 with only 0.04 jumps a year (the fit wants a rare crash it can
barely see in strikes down to 5 delta), and on 21 October the jump size spread is at its
floor of 0.01. Without jumps H ranges from 0.24
to 0.47. The surface pins down the combination of roughness, mean reversion and jumps
much better than any one of them.

## Rough Heston by rational approximation

The Adams scheme costs O(n^2) per characteristic function and was most of the 30 seconds
the SPY calibration above takes. Gatheral and Radoicic (2019, extended to lam > 0 in 2023)
approximate the solution h(t; a) of the fractional Riccati equation

    D^alpha h = -a(a + i)/2 + (i rho nu a - lam) h + nu^2 h^2 / 2

by a rational function of y = nu t^alpha that matches both of its expansions. For small t,
h = sum_k b_k t^(k alpha) with b_1 = -a(a + i) / (2 Gamma(1 + alpha)) and

    b_k = Gamma(1 + (k-1) alpha) / Gamma(1 + k alpha) * (-lam~ nu b_(k-1) + nu^2/2 sum_(i+j=k-1) b_i b_j),

lam~ = lam/nu - i rho a. For large t, h tends to the stable root r_- / nu of the right-hand
side, r_-+ = lam~ -+ A with A = sqrt(a(a + i) + lam~^2), and the corrections go in powers
of t^(-alpha):

    g_k = -1/(A nu) * (Gamma(1 - (k-1) alpha) / Gamma(1 - k alpha) g_(k-1) - nu^2/2 sum_(i+j=k) g_i g_j).

Writing h = P(y)/Q(y) with deg P = deg Q = n and Q(0) = 1 leaves 2n unknowns, and matching
coefficients of both series gives a 2n x 2n linear system per a (`rough_pade.pade`, batched
over all a with one `np.linalg.solve`). The Gamma ratio is `scipy.special.poch`, which stays
finite where 1 - k alpha hits a pole of Gamma, so H = 1/2 needs no special case. The
characteristic function is then exp of the integral of xi(T - t) (D^alpha h + lam h) over
[0, T] by Gauss-Legendre, with t = t_1 s^3 on the first segment to absorb the t^alpha cusp,
one segment per knot of a step curve, and D^alpha h read off the Riccati right-hand side.

Two things came up that the papers do not dwell on. The coefficients grow like powers of
|a|, so for the u ~ 1000 that COS reaches on a 9-day option the linear system is singular in
double precision. Rescaling y by c = |g_0 / b_1| (where the short and long expansions
cross) and dividing everything by |g_0| makes every coefficient O(1), and the solve is then
fine at any a. The second is accuracy. D^alpha h is a difference of large terms near the
stable root, so a 0.4% error in h turned into a 30% error in phi at u = 100 for an 11-day
expiry, and the diagonal approximants stopped improving after n = 4. The long-time series is
asymptotic (its coefficients grow like Gamma functions) while the short-time one converges,
so matching more short terms and only three long ones works much better:

| approximant | worst vol error, 7 to 120 days (points) | ms per cf, 256 points |
|---|---|---|
| (3,3), 3 long terms, Gatheral-Radoicic | 0.185 | 0.72 |
| (4,4), 4 long | 0.052 | 0.94 |
| (5,5), 5 long | 0.024 | 1.13 |
| (6,6), 3 long | 0.013 | 1.35 |
| (8,8), 3 long | 0.0052 | 2.09 |
| (10,10), 3 long (default) | 0.0003 | 3.07 |
| Adams, 100 steps | 0.0012 | 13.5 |
| Adams, 200 steps | 0.0003 | 26.3 |
| Adams, 800 steps | 0.00003 | 110.1 |

The errors are against Adams with 3,200 steps at the parameters fitted to SPY below (H =
0.32, nu = 1.21, lam = 3.7), which are rougher on the approximation than the papers' test
case because nu is large. At equal accuracy (0.0003 vol points) the rational form is 8.6
times faster. Over 40 random parameter sets with nu up to 2 and lam up to 8, (10,10) is never
worse than 0.0026 vol points, while (8,8) has outliers up to 0.076.

Checks in `tests/test_rough_pade.py`: at alpha = 1 the short series is the Taylor series of
Heston's D(t) to 1e-12 and the (10,10) prices match Heston's closed form to 2e-5 vol points
out to two years (the diagonal (4,4) is 0.09 off); on Gatheral and Radoicic's case (H = 0.05,
nu = 0.4, rho = -0.65, lam = 1, a = 3 - i/2) D^alpha h agrees with a 2,000-step Adams run to
9e-5 on t in [0.5, 8] (|D^alpha h| reaches 2.0 there), where (3,3) is off by 6e-3;
prices on a step curve match a 800-step Adams run within 0.003 vol points at 11 days, 2.4
months and 8.4 months; phi(-i) = 1 and the first cumulant is -W(T)/2 to 1e-9 on every
curve; and a 7-parameter calibration recovers its own parameters to 0.2%.

![rough Heston by rational approximation on SPY](img/spy_rough_pade.png)

`examples/spy_rough_pade.py` refits the eight SPY expiries from 9 to 104 days (quotes of
2026-11-07) four ways. With one forward variance level per expiry the rational pricer
lands on the Adams fit (H = 0.27, nu = 1.0, rho = -0.76, same RMSE to two decimals) in 16
seconds instead of 30; the step curve evaluates the rational on every segment, so the cf is
4.8 ms there against 3.1 ms on one segment, and the speedup is smaller than the table
suggests. Replacing the twelve parameters with the exponential curve
xi(t) = xi_inf + (xi_0 - xi_inf) e^(-kappa t) takes 6.8 seconds and gives 0.54 vol points RMSE
against 0.43. All of the difference is the 9 and 13 day expiries: the step fit puts a
27% forward vol between them, a spike no smooth curve can follow.
Beyond 20 days the two fits are within 0.05 points. Baschetti, Bormetti and Rossi's
five-parameter generalized Nelson-Siegel curve (2024),
b0 + b1 e^(-t/tau1) + b2 (t/tau2) e^(-t/tau2), ends up on nearly the same curve (the two
lines overlap in the chart) and adds nothing on this date.

---

[All write-ups](README.md) · Next: [Skew-stickiness ratio](ssr.md)
