# Adjoint Greeks

## Adjoint Greeks for the QE simulator

`cpp/include/vl/aad.hpp` is a small reverse-mode tape built on expression templates.
Arithmetic on `aad::Number` returns a lightweight expression object that holds its operands
and its value; nothing reaches the tape until the expression is assigned to a `Number`.
At that point the expression tree is walked once, at compile-time-known shape, and one node
is written with an edge (parent index, partial) for every non-constant leaf, the partials
multiplied down the tree. Nodes have variable arity, stored as offsets into flat arrays of
parent indices and partials. The backward sweep walks the nodes from the top, adding
`partial * adjoint` into each parent, and takes N outputs at once (an array of N adjoints per
node). Constants carry index 0 and leave no edge. Each thread has its own tape. Per Monte Carlo block the inputs and the QE step
constants are recorded once, the tape position is marked, and every path rewinds to the
mark, so the tape never grows past one path. `dual.hpp` is forward mode with N tangents per
number.

The QE step (`qe.hpp`) is a template on the number type, so the plain simulator, the tape
and the duals all run the same code. The refactored double version gives bit-identical
paths to the old one. Theta is passed to each step, which turns the model into Heston with
a piecewise-constant mean-reversion level. Only the C term of the characteristic function
depends on theta, and since C(T) = kappa int theta(s) D(T - s) ds, a piecewise theta gives
C = kappa sum_j theta_j (J(T - t_j) - J(T - t_(j+1))) with J the theta-free Heston integral of
D. `HestonTerm` prices with that, checked against a direct ODE solve of the Riccati system
to 1e-9.

The Greeks of an ATM call with four quarterly theta buckets, 64 steps and a million paths,
against central differences of the COS price:

| input | COS | pathwise AAD (se) | mixed AAD (se) |
|---|---|---|---|
| F | 0.6762 | 0.6764 (0.0005) | 0.6763 (0.0003) |
| v0 | 44.0560 | 48.5376 (4.2612) | 43.8271 (0.1765) |
| kappa | 0.7362 | 0.7604 (0.0200) | 0.7383 (0.0035) |
| xi | -2.2690 | -2.8042 (0.4752) | -2.2555 (0.0241) |
| rho | 1.2352 | 1.2113 (0.0192) | 1.2363 (0.0087) |
| theta1 | 16.3023 | 17.5932 (1.3972) | 16.3005 (0.0841) |
| theta2 | 15.4893 | 15.5133 (0.2121) | 15.5014 (0.0618) |
| theta3 | 13.3487 | 13.6481 (0.2059) | 13.3909 (0.0631) |
| theta4 | 6.5042 | 6.6258 (0.0562) | 6.5403 (0.0252) |

The pathwise column is right on average but its errors are wild: the v0 standard error at
a million paths (4.26) is larger than at 200,000 paths (0.89), and over six seeds at
200,000 paths it ranged from 0.73 to 21.1. Chan, Joshi and Zhu (First and second order
Greeks in the Heston model) saw the same fat tails in QE sensitivities. The cause is in the log-price step. When the exponential branch
puts v at exactly zero and the next draw lands just above the atom, the term
sqrt(K3 (v + v')) Z has derivative proportional to 1 / sqrt(v'), and v' is close to linear
in the uniform near the atom, so the squared derivative integrates like 1 / u: the
per-path Greek has infinite variance.

The fix is to condition on the variance path. QE draws Z independently of the variance
uniforms, so given the variance path log S_T is Gaussian with mean sum(K0 + K1 v + K2 v')
and variance W = sum K3 (v + v'), and the call is a Black-Scholes price in those two
numbers (Willard's mixing estimator, the same idea as `vl_mixed_otm` for rough Bergomi).
The tape then differentiates two smooth outputs and the payoff is chained on afterwards,
with one backward sweep carrying two adjoint lanes whatever the number of strikes. That is the
mixed column: every Greek within 1.5 standard errors of COS and standard errors 1.7 to
24 times smaller. It is not fully tamed either: over the same six seeds its v0 standard error
ranged from 0.16 to 0.69.

![AAD cost and bump noise](img/aad_greeks.png)

Cost, single thread, 20,000 paths of 64 steps, relative to pricing alone (about 36 ms; the
mixed columns are relative to the mixed pricing):

| inputs | tape | tape, steps preaccumulated | forward | central bumps | tape, mixed | preaccumulated, mixed |
|---|---|---|---|---|---|---|
| 6 | 4.66 | 2.58 | 1.86 | 9.98 | 5.32 | 3.31 |
| 9 | 4.66 | 2.60 | 3.55 | 14.58 | 5.20 | 3.27 |
| 21 | 4.70 | 2.56 | 5.31 | 32.11 | 5.25 | 3.31 |
| 69 | 4.92 | 2.73 | 14.96 | 102.74 | 5.26 | 3.35 |

The first version of the tape wrote one 24-byte node per operation, two parents each, and
cost 7.2 to 7.4 pricings (9.3 to 9.6 for the mixed estimator, which swept the tape twice),
measured on the same machine before the changes below. Three things brought it down.

Expression templates (Savine, Modern Computational Finance, chapter 15). One QE step in the
quadratic branch used to record 43 nodes; it now records 14 nodes with 42 edges, since a
statement like `m = theta + (v - theta) * e` becomes one node with three edges instead of
three nodes. That took the tape from 7.3 to 4.8 pricings. The mixed estimator also gained
the two-lane sweep: one pass over the tape for both outputs instead of two passes, 9.4 to
5.2.

Preaccumulation. A QE step is a small function of five inputs (v, the step's theta, kappa,
xi, rho) to at most three outputs (v', the log-price increment, the integrated variance).
`StepPath` runs the step in forward mode with five tangents, seeded on those inputs (kappa,
xi and rho are seeded once per path in the step constants), and writes the local Jacobian
to the tape as one node per output through `aad::Local`, an expression leaf that carries a
value with its precomputed partials. A step is then 2 nodes and 11 edges (3 and 16 for the
mixed estimator). Gradients agree with the full tape to 1e-11. That gave 3.6 pricings (4.5
mixed).

Inlining. Templating the dual number over its scalar (for the second-order work below)
pushed the tape back up to 5.9 pricings without touching its code: dropping `noexcept` on
the dual operators added exception-handling paths to the translation unit, and the extra
instantiations crossed GCC's inlining budget, so the expression templates stopped being
inlined into the path loop. Restoring `noexcept` got back to 5.2, and `[[gnu::flatten]]` on
the two path functions forces everything they call inline: tape 4.7, preaccumulated 2.6,
and forward mode went from 3.3 to 1.9 at six inputs as a side effect. Forward mode is now
the cheapest up to about 7 inputs; past that, the preaccumulated tape stays near 2.6
pricings out to 69 inputs, against 103 for bumps.

The right panel is the other reason not to bump QE. With common random numbers, a bump
that moves a path across the psi_c switch between the quadratic and exponential branches
moves S_T by a finite amount, and that path contributes jump / 2h to the estimate. The
chance of a switch is proportional to h, so the variance grows like 1 / h: at xi = 0.9 the
pathwise bump goes from 0.25 at h = 1e-2 to 5.9 at h = 1e-6, and conditioning does not help
because the switch is in the variance path. At xi = 0.25, where paths stay in the quadratic
branch, the bump and the tape agree to three decimals for h from 1e-6 to 1e-4.

Checks: the tape and the duals agree to 1e-11 on every Greek and strike (they run the same
template, but along opposite directions); a single QE step's tape gradient matches central
differences to 1e-6 in both branches, with and without the martingale correction; with K = 0
the payoff is S_T itself, so E[S_T] = F gives a Greek of 1 for F and 0 for every other input,
and both estimators pass that within 4 standard errors at 100,000 to 200,000 paths; four
equal theta buckets give Greeks that sum to the flat-theta Greek to 1e-10; results do not
depend on the thread count, since partial sums are kept per block and added in order.

### Second-order Greeks

Gamma is impossible for the pathwise estimator (the call payoff has zero second derivative
almost everywhere) but comes for free from the mixed one. Per path the price is
c(F, a, b) = BS(G, K, b) with G = F e^(a + b/2), where a is the conditional mean of log
S_T / F and b the integrated variance. Neither a nor b depends on F, so every second
derivative that involves F needs only the first derivatives of a and b, which the tape
already returns:

    d2c/dF2       = G phi(d1) / (F^2 sqrt(b))
    d2c/dF dp_i   = (c_aa a_i + c_ab b_i) / F,   c_aa = G (N(d1) + phi(d1) / sqrt(b))

with c_ab the same idea in b (the payoff code carries all of c_aa, c_ab, c_bb). So the whole
F row of the Hessian (gamma, vanna in v0, and the cross-gammas in kappa, xi, rho and each
theta bucket) costs nothing beyond the gradient, in any of the three AD modes. On the ATM
call above at a million paths, gamma is 0.02846 by AD and 0.02846 from differences of the
COS gradient, and every cross-gamma is within 1.3 standard errors.

Rows in a model input need second derivatives of a and b themselves. `fwd::Dual` is now a
template on its scalar, and `Dual<1, aad::Number>` runs the path in forward mode on top of
the tape: the tangent along input q is itself a tape variable, so one backward sweep from it
gives the q row of the Hessians of a and b (reverse over forward). Four adjoint lanes (a, b
and their two tangents) go back in one sweep, and the row of the price is

    H_iq = c_aa a_i a_q + c_ab (a_i b_q + a_q b_i) + c_bb b_i b_q + c_a a_iq + c_b b_iq

plus the F terms. Rows are symmetric to 1e-9 across inputs, match differences of the AAD
gradient on common random numbers to 1e-5 where no path switches QE branch, and the v0 row
in the Black-Scholes limit (xi = 0.001) gives the closed-form gamma, vanna and volga to within 0.3%.

The rho row is right on the hard case too (xi = 0.9), because rho only enters the log-price
constants and never the variance path. Rows in v0, kappa, xi and theta need two more pieces.

### The kink term, and where pathwise stops working

The QE map v -> v' is continuous but has a kink in the exponential branch: v' = 0 when the
uniform u is below the atom probability p, and log((1 - p)/(1 - u)) / beta above it. Its
pathwise derivative jumps across u = p, from 0 to -p_q m / (1 - p)^2 (m the conditional mean,
p_q the derivative of p along input q), and the boundary itself moves with the inputs. Splitting
the u integral at p and differentiating the boundary gives the term the pathwise second
derivative misses:

    H_iq += sum over steps k of E[ lambda_k p_i p_q m_k / (1 - p_k)^2 | u_k = p_k ]

where lambda_k is the derivative of the payoff in v'_k with the rest of the path held fixed,
evaluated on the path where step k lands exactly on the atom (v'_k = 0). With `kink=True` (the
default in `heston_mc.greeks`) each path draws one step k uniformly, checks whether it is in
the exponential branch, reruns the rest of the path from v'_k = 0 in forward mode with one
tangent on v'_k to get lambda_k, and pulls the gradient of p_k out of the same backward sweep
through a fifth adjoint lane. Weighted by the number of steps, that is unbiased for the sum, and
it costs about 5% on top of the row.

The cleanest check is one QE step, where the mixed price is a one-dimensional integral over u
(the atom plus an exponential tail) and second differences of Simpson quadrature give
the exact Hessian of the discretized model. At xi = 0.9, v0 = 0.02, T = 0.25, ATM: quadrature
-920.02, kink-corrected -919.61 (0.54), plain pathwise -659.01. At K = 90 the plain estimator
has the wrong sign (+518 against -57).

Over the full path, ATM, 64 steps, 800,000 paths (`examples/v0_volga.py`, flat theta = 0.04):

| xi | COS d2P/dv0^2 | pathwise | pathwise + kink | likelihood ratio |
|---|---|---|---|---|
| 0.3 | -311.60 | -311.44 (0.41) | -311.44 (0.41) | -322.22 (45.48) |
| 0.5 | -264.89 | -234.87 (0.95) | -263.68 (1.42) | -267.99 (12.51) |
| 0.9 | -190.09 | 99,588 (87,921) | 93,191 (87,955) | -189.88 (2.52) |

The kink term fixes xi = 0.5 and does nothing at xi = 0.9, and tracing the bad paths shows
why: there the tangent dv_k/dv0 itself grows to the thousands, flipping sign each time the
variance passes near zero. That is a property of the model, not of QE. Write X = sqrt(v); by
Ito, dX = ((4 kappa theta - xi^2) / (8X) - kappa X / 2) dt + xi/2 dW, so the tangent of X
obeys dX'/X' = (-(4 kappa theta - xi^2) / (8 X^2) - kappa/2) dt. When xi^2 < 4 kappa theta
(Feller ratio above one half) the drift is negative, X' only decays and the pathwise
derivative is bounded by sqrt(v_t / v0) e^(-kappa t / 2). Below that line the coefficient
turns positive where X is small and the tangent is multiplied up on every visit near zero.
QE reproduces this faithfully. Here 4 kappa theta = 0.24, so the line sits at xi = 0.49.

So for v0 there is a second estimator. v0 enters the simulation only through the first QE
step, and that step has a density in closed form: an atom at 0 with mass p plus
(1 - p) beta e^(-beta v') in the exponential branch, a scaled noncentral chi-square with one
degree of freedom, (phi(r - c) + phi(r + c)) / (2 sqrt(a v')) with r = sqrt(v'/a) and
c = sqrt(b^2), in the quadratic one. Differentiating that density instead of the path gives

    d2P/dv0^2 = E[ c (S^2 + S') + 2 c_0 S + c_00 ]

with S = d log q(v1 | v0) / dv0, S' its derivative (both from a dual-of-duals pass over the
log-density) and c_0, c_00 the derivatives of the mixed payoff through the first step's drift
and variance with v1 held fixed. Nothing downstream of v1 is differentiated, so the tangent
blow-up never happens. The raw estimator is noisy (S is of order one over the standard
deviation of v1, about 1/0.02 at xi = 0.9), and the control is the same path rerun with v1 pinned at
its conditional mean: that path depends on u_2, ..., u_n but not on v1, so subtracting its
payoff from c leaves the mean alone and cancels most of the noise. `heston_mc.v0_greeks`
returns dP/dv0, d2P/dv0^2 and d2P/dv0 dF this way for two pricings per path, 0.07 s for
200,000 paths against 1.55 s for the tape row.

![noise of the three v0 estimators](img/v0_volga.png)

The two estimators fail on opposite sides. Likelihood-ratio noise grows as xi shrinks (the
first step's density gets narrower), pathwise noise explodes once xi passes the half-Feller
line, and they cross at about xi = 0.6. Past 0.6 the pathwise standard errors in the chart are
sample values of an estimator without a finite variance, so they understate the problem. Rows
in F and rho stay pathwise everywhere; rows in kappa, xi and theta still have the tangent
problem below the half-Feller line, which the per-step likelihood ratio further down removes.

### Preaccumulated Hessian rows

On the tape, a row costs about 37 mixed pricings, because the dual-over-tape records two
nodes for every arithmetic operation of the QE step. `method="preacc"` (the default in
`heston_mc.greeks`) now does for rows what it already did for gradients. Each step runs in a
forward-over-forward jet, `Dual<1, Dual<5>>`: the inner part is the gradient in the step's five
local inputs (v, the theta bucket, kappa, xi, rho), the outer tangent is the direction of the
row. For each step output y (the drift, the variance increment and the next v) that gives the
value, the local gradient J, the tangent y' = J . x' and the gradient of y' in the local
inputs, which is H x' without ever forming the Hessian H. Two nodes go on the tape per output:
y with five edges, and y' with six (the five inputs with weights H x', and the incoming
tangent v' with weight J_v). The tangents of theta, kappa, xi and rho are constants, so only v'
needs an edge. The kink probe reads p and its local gradient off the same jet.

Rows match the tape to 1e-10 in every entry, with and without the kink term, and the cost at
20,000 paths of 64 steps, single thread, relative to a mixed pricing:

| inputs | tape row | preaccumulated row | with kink term | preaccumulated gradient |
|---|---|---|---|---|
| 6 | 37.2 | 7.6 | 8.3 | 3.3 |
| 9 | 37.4 | 7.6 | 8.2 | 3.4 |
| 21 | 45.9 | 9.8 | 8.2 | 3.4 |
| 69 | 37.5 | 7.5 | 10.3 | 4.1 |

Run-to-run noise on this machine is about 10%, which is why the kink column is not monotone.

### Every row by likelihood ratio

The first-step trick generalizes. Hold the whole variance path fixed and write the price as
an integral against the product of QE transition densities q(v_{k+1} | v_k). Conditional on
that path, the mixed payoff c(a, b) is a smooth function of the inputs through the step
constants (the martingale correction, K1, K2, K3), so

    dP/dx_i = E[ c_i + c S_i ]
    d2P/dx_i dx_q = E[ c_iq + c_i S_q + c_q S_i + c (S_iq + S_i S_q) ]

where S is the sum over steps of log q, and c_i, c_iq are derivatives of the payoff with every
v_k frozen. No derivative ever flows along the path, so the tangent blow-up below the
half-Feller line cannot happen. `method="lr"` (with `mixed=True`) in `heston_mc.greeks` runs
this. Each step is simulated in plain doubles, then rerun in the same `Dual<1, Dual<5>>` jet as
the preaccumulated rows, pinned at the simulated v', and `QEStep::scored` returns the drift,
the variance increment and the log-density from one evaluation of the step's law. The jet is
seeded in v only on the first step (v0 is the only input that is not a constant of every
step), and its five local entries scatter into the global gradient and row of a, b and S.

The raw score terms are noisy, so every c and c_i multiplying a score gets a baseline: a pilot
of n/16 paths on an independent seed estimates E[c] and E[c_i] per strike, and the main pass
uses (c - E[c]) and (c_i - E[c_i]). Because the pilot is independent and E[S] = 0, the mean is
unchanged. At 64 steps and 200,000 paths it cuts the standard errors of the xi gradient and the
xi row by 1.8x at xi = 0.3 and 3.2x at xi = 0.9. Prices are bit-for-bit the price mode's, a
row costs the same as a preaccumulated row (0.30 s for 200,000 paths of 64 steps), rows are
symmetric to 1e-9, and bucket gradients sum to the flat theta gradient to 1e-9.

On one QE step the gradient and the kappa, xi and theta rows match second differences of
Simpson quadrature in all six inputs at three strikes, in both branches. Above the half-Feller
line they agree with the preaccumulated pathwise rows within 4 combined standard errors at
200,000 paths. Both estimators drop the same term: the QE law switches branch where psi
crosses psi_c, and a bump in the inputs moves that boundary, so the derivative of the
discretized price has a boundary piece neither path nor density sees. Moment matching keeps
it small, and the comparisons with COS below are inside the noise.

ATM, 64 steps, 400,000 paths (`examples/qe_lr.py`), kappa = 1.5, theta = v0 = 0.04:

| xi | entry | COS | pathwise + kink | likelihood ratio |
|---|---|---|---|---|
| 0.3 | d2P/dkappa^2 | -0.11 | -0.11 (0.00) | -0.08 (0.04) |
| 0.3 | d2P/dxi^2 | -4.41 | -4.41 (0.09) | 7.33 (18.15) |
| 0.3 | d2P/dtheta^2 | -356.43 | -358.16 (1.31) | -282.19 (80.60) |
| 0.5 | d2P/dkappa^2 | -0.25 | -0.25 (0.01) | -0.30 (0.04) |
| 0.5 | d2P/dxi^2 | -0.39 | -0.47 (0.55) | 2.75 (5.34) |
| 0.5 | d2P/dtheta^2 | -402.51 | -405.99 (15.59) | -450.52 (69.92) |
| 0.9 | d2P/dkappa^2 | -0.35 | 10.67 (11.92) | -0.34 (0.01) |
| 0.9 | d2P/dxi^2 | 1.50 | 2,534 (2,538) | 1.10 (0.81) |
| 0.9 | d2P/dtheta^2 | -369.96 | 24,087 (23,583) | -358.61 (17.87) |

![noise of pathwise and likelihood-ratio rows](img/qe_lr.png)

The picture from v0 repeats for all three rows, and the crossover sits at xi = 0.55 to 0.6,
just past the half-Feller line at 0.49. The pathwise curves past 0.7 are sample standard
deviations of estimators without a finite variance, which is why they jump around.

The likelihood ratio is not free, though, and the price is paid in the step count. At xi = 0.9
and 200,000 paths:

| steps | d/dkappa | d2/dkappa2 | d/dxi | d2/dxi2 | d/dtheta | d2/dtheta2 |
|---|---|---|---|---|---|---|
| 16 | 0.0047 | 0.006 | 0.0310 | 0.327 | 0.166 | 7.55 |
| 32 | 0.0057 | 0.010 | 0.0425 | 0.606 | 0.206 | 13.73 |
| 64 | 0.0072 | 0.018 | 0.0592 | 1.132 | 0.266 | 25.22 |
| 128 | 0.0094 | 0.034 | 0.0829 | 2.200 | 0.350 | 47.00 |
| 256 | 0.0123 | 0.061 | 0.1163 | 4.320 | 0.458 | 85.29 |

Gradient errors grow like n^0.35 to n^0.5 and Hessian errors like n^0.85 to n^0.93. For xi
that is the usual story for a volatility parameter: each step's score is O(1), so S has
variance of order n and S^2 of order n^2. kappa and theta look like drift parameters and
should not behave this way in a diffusion, but QE's exponential branch near zero does not
scale with dt: for v near 0, psi tends to xi^2 / (2 kappa theta) whatever the step, so the
atom probability and the exponential rate carry an O(1) dependence on kappa and theta on every
step the path spends near zero. At 64 steps that is still far better than pathwise below the
line. Making it step-independent would need a coarser score (a conditional expectation over a
block of steps, or Daluiso's distributional pathwise second derivative), which is the next
thing to try.

## Pathwise Greeks for rough Bergomi

The QE work needed a tape because the Heston step is a pile of nonlinear algebra. The rough
Bergomi engine is simpler, and its whole adjoint fits in a page of hand-written code
(`vl::rbergomi_greeks`, `rbergomi.greeks`). The mixed estimator only needs two numbers per path,
the conditional log-forward ls1 = rho sum sqrt(V_t) dW_t - rho^2 q / 2 and the integrated
variance q = sum V_t dt, with V_t = xi_t exp(eta Y_t - eta^2 Var(Y_t) / 2). Every input reaches
them through V_t:

    d log V_t / d eta = Y_t - eta Var(Y_t)
    d log V_t / d H   = eta dY_t/dH - eta^2 dVar(Y_t)/dH / 2
    d V_t / d xi_t    = V_t / xi_t

and rho enters ls1 and the conditional variance (1 - rho^2) q directly. H is the only input
that touches the Volterra process: it moves the hybrid kernel g(b*_k dt), the 2x2 covariance
of the near-field pair (dW, w1) and so its Cholesky factor, the scale sqrt(2H) and the scheme
variance. All of that runs once per call in `fwd::Dual<1>` (which now has `pow`), and the
path carries dY/dH by a second convolution alongside Y. The derivative of the Black price in
ls1 and in total variance closes the chain, so a path gives the price and its gradient in
eta, H, rho and every forward variance step at once. Antithetic pairs are supported, and the
prices are exactly the mixed estimator without its control variate (same draws as
`vl_rbergomi`, equal to 1e-12).

Checks: central differences of the same estimator on common random numbers agree with the
pathwise gradient to 1e-6 relative in eta, H, rho and the xi buckets, which is the strongest
test available because the per-path map is smooth. Against an independent implementation,
the numpy hybrid scheme (FFT convolution, different draws) bumped in H, eta and rho, the
gradient agrees within 4 combined standard errors at three strikes. With eta = 0 and rho = 0
the price is Black-Scholes on the integrated forward variance and each xi gradient equals the
total-variance vega times dt to 1e-13. The xi buckets sum to the slope under a parallel shift
of a sloped curve to 1e-6.

Cost, single thread, 100,000 antithetic paths, 11 strikes (`examples/rbergomi_greeks.py`), where
the pricing is `vl_rbergomi` plus `vl_mixed_otm`:

| steps | inputs | pricing | gradient | ratio | bumped pricings |
|---|---|---|---|---|---|
| 32 | 35 | 0.109 s | 0.117 s | 1.07 | 70 |
| 64 | 67 | 0.146 s | 0.194 s | 1.33 | 134 |
| 128 | 131 | 0.280 s | 0.433 s | 1.55 | 262 |
| 256 | 259 | 0.565 s | 0.847 s | 1.50 | 518 |
| 512 | 515 | 1.204 s | 1.751 s | 1.45 | 1030 |
| 1024 | 1027 | 2.559 s | 3.480 s | 1.36 | 2054 |

The first version of the gradient engine ran per path and did the O(n^2) Volterra sum twice
(Y and dY/dH), and its ratio grew to 2.9 at 256 steps. Two changes fixed that. The gradient
now runs eight paths at a time with the lane index innermost, like the pricer, which took 256
steps from 1.45 s to 1.05 s with bit-identical output. Then both engines got an FFT
convolution (`vl::LaneConvolution`): zero-pad to N = 2^ceil(log2 2n), one forward transform
of the eight lanes of dW, a pointwise product, one inverse. The gradient needs Y and dY/dH
from the same draws, so it packs the two kernels into one complex spectrum G + i dG/dH and
reads Y off the real part of the inverse and dY/dH off the imaginary part: two transforms for
both. The butterflies run across the eight lanes, so the twiddle factor is loaded once per
eight paths and the inner loop vectorizes. A scalar radix-2 FFT done per pair of paths lost
to the lane-vectorized direct sum at every size up to 1024. The lane FFT ties the direct sum
near n K = 256 (K the number of kernels) and switches on at n K >= 512; at 1024
steps it takes the pricer from 1.00 s to 0.55 s and the gradient from 1.70 s to 0.81 s
(25,000 paths). The FFT and the direct sum agree to 3e-14 relative on prices and gradients.

At the BLP parameters (H = 0.07, eta = 1.9, rho = -0.9, xi = 0.235^2), T = 1, 64 steps,
2,000,000 paths:

| log K | price | d/dH | d/deta | d/drho |
|---|---|---|---|---|
| -0.30 | 0.01676 (0.00004) | 0.01700 (0.00024) | -0.00061 (0.00002) | -0.00461 (0.00006) |
| -0.15 | 0.03532 (0.00006) | -0.01990 (0.00032) | -0.00512 (0.00002) | -0.00253 (0.00008) |
| 0.00 | 0.07883 (0.00006) | -0.10970 (0.00046) | -0.01214 (0.00004) | 0.00864 (0.00010) |
| 0.10 | 0.03174 (0.00004) | -0.16005 (0.00038) | -0.01120 (0.00003) | 0.02179 (0.00008) |

The forward variance gradient is the more interesting output. Under Black-Scholes, or any
model where variance is deterministic, every option is equally sensitive to every bucket of
the curve. Under rough Bergomi it is not:

![forward variance sensitivity by bucket](img/rbergomi_xi_profile.png)

The ATM option is 1.49 times as sensitive to the first 1/64 of a year as to the average
bucket, the 10% OTM call 1.79 times, and the 30% OTM put only 0.85 times. Rerunning with
rho = 0 keeps most of the tilt (ATM 1.49, OTM call 1.33, OTM put 0.80), and with eta = 0.3 it
disappears (all within 1% of flat), so vol of vol drives it and correlation only skews it
across strikes. A reading that fits these numbers: bumping xi_t multiplies V_t on every path
by the same amount, so the gradient is the option's total-variance vega averaged with weights
e_t = V_t / xi_t. Near the money the price is concave in total variance, so paths where e_t is
high (high integrated variance) carry a smaller vega. Y is self-similar, so the window of the
path that Y_t is correlated with scales with t, and an early bucket is close to independent of
the integrated variance while a late one is not. Far out of the money the price is convex in
total variance and the sign of that covariance flips. For hedging with variance swaps or VIX
futures this says the hedge ratio on the front of the curve is not the one Black-Scholes vega
suggests.

### Calibrating the forward variance curve with the exact Jacobian

`rbergomi.calibrate` holds the forward variance curve at the variance swap strip and fits H,
eta and rho by finite differences. The strip is model-free but noisy: on the 17 Nov 2026 SPY
close it puts the forward vol between 31 and 44 days at 17.2% and the next interval at 31.1%,
while the ATM vols of the seven expiries run smoothly from 23.0% down to 18.8%. Small errors
in total variance become large ones in its differences over short intervals. `rbergomi.calibrate_curve` fits the curve instead, one flat forward variance per
expiry interval, alongside H, eta and rho, so ten parameters for seven expiries.

Finite differences would cost ten extra smile evaluations per Jacobian. The pathwise engine
already gives dP/dH, dP/deta, dP/drho and dP/dxi for every simulation step, so the Jacobian is
one gradient call per expiry: step buckets are summed into the piece of the curve they fall
in, and price sensitivities become implied vol sensitivities through dIV = dP / vega. The
residuals come from the cheaper pricer on the same seeds, and the two agree to 1e-15, so the
optimizer sees one smooth objective and its exact derivative. Against central differences of
that objective on common random numbers the Jacobian agrees to 1e-8 relative in all inputs.
This is the adjoint Monte Carlo calibration of Kaebe, Maruhn and Sachs (2009), with a
hand-written pathwise gradient in place of their adjoint equations.

`examples/spy_rbergomi_curve.py` runs both fits on the last snapshot of each of the eight
cached SPY sessions, seven expiries from about one week to three months, 5 to 95 delta, 128
steps and 40,000 antithetic paths, then scores each model on 200,000 fresh paths:

| session | strip xi: H | eta | rho | RMSE | fitted xi: H | eta | rho | RMSE |
|---|---|---|---|---|---|---|---|---|
| 2026-10-19 | 0.148 | 3.27 | -0.716 | 0.523 | 0.156 | 2.91 | -0.729 | 0.228 |
| 2026-10-20 | 0.205 | 3.44 | -0.617 | 0.467 | 0.218 | 3.06 | -0.656 | 0.209 |
| 2026-10-22 | 0.196 | 3.48 | -0.652 | 0.546 | 0.221 | 3.14 | -0.682 | 0.202 |
| 2026-10-23 | 0.169 | 3.30 | -0.712 | 0.611 | 0.233 | 3.10 | -0.718 | 0.206 |
| 2026-10-27 | 0.178 | 2.95 | -0.647 | 0.441 | 0.229 | 3.04 | -0.645 | 0.185 |
| 2026-10-28 | 0.209 | 3.15 | -0.612 | 0.489 | 0.237 | 3.09 | -0.628 | 0.189 |
| 2026-11-06 | 0.111 | 2.98 | -0.897 | 0.789 | 0.199 | 3.00 | -0.813 | 0.266 |
| 2026-11-17 | 0.143 | 3.10 | -0.761 | 0.821 | 0.215 | 2.95 | -0.752 | 0.301 |

RMSE is the vega-weighted (bid/ask) implied vol error in vol points, averaged over the
expiries. The fitted curve has seven more parameters, so it fitting better is not the
finding. The finding is where the parameters go: with the curve free, H lands at 0.16 to
0.24 and eta at 2.9 to 3.1 on every session, while with the strip H wanders from 0.11 to
0.21 and rho from -0.61 to -0.90 to absorb the strip's wiggles. On 6 Nov the strip fit hits
rho = -0.90 and H = 0.11; the free fit gives -0.81 and 0.20.

![rough Bergomi with a fitted forward variance curve](img/spy_rbergomi_curve.png)

On the 17 Nov session the exact-Jacobian fit takes 9.4 s and the same fit by finite
differences (scipy's two-point scheme on the same objective) 66.0 s, and the two land on the
same ten parameters to 1.5e-5.

Both fits stop on the gradient tolerance after 7 evaluations, so the speedup is all in the
cost of a Jacobian: one gradient call (about 1.5 to 2 pricings at 128 steps) against eleven
pricings.

### VX futures in the fit, a smoothness penalty, and parameters shared across sessions

A curve fitted to SPY smiles alone has to be checked against something that sees the curve
directly. VX futures do: the future expiring at T settles on VIX_T, the square root of the
average forward variance over [T, T + 30 days] seen at T, so its price depends on the curve
under that window and on how much the curve moves before T. Under rough Bergomi
(Jacquier, Martini and Muguruza 2018, On VIX futures in the rough Bergomi model) the forward
variance at T is xi_0(u) exp(eta Y_u - eta^2 Var(Y_u) / 2), with Y_u = sqrt(2H) int_0^T
(u - s)^(H - 1/2) dW_s a Gaussian vector over the window. `vixmodel.rough_future` puts
Gauss-Legendre nodes on the window (split at the curve's knots), factors the covariance of Y
over those nodes by Cholesky, and averages sqrt(VIX^2) over 16,384 antithetic Sobol points.
The same points give the gradient: dF/deta and dF/dxi_j in closed form per point, and dF/dH by
central differences on the same points (the Cholesky factor moves smoothly with H, an
eigendecomposition would not, because eigenvector signs and the truncation rank jump). Against
bumps all three agree to 1e-7, and the price agrees with the eigen-truncated law in
`vixmodel.law` to 2e-5 relative.

`rbcurve.calibrate` takes a list of sessions, each with its smiles, its VX futures and
optionally its own knots, and fits H, eta and rho shared by all sessions with one stepped
curve per session. The residuals are the vega-weighted smile errors, one row per future
(weight times model minus settlement, in vol units, so a weight of 1 makes one future count
like one expiry's RMSE), and, with `smooth = lam`, rows lam (sqrt(xi_j+1) - sqrt(xi_j)) on
neighbouring knots. The Jacobian is assembled block by block: the smile and futures rows of a
session touch only the three shared columns and that session's knots. With one session and no
extras it reproduces `rbergomi.calibrate_curve` to 1e-12. On synthetic data from two sessions
sharing H, eta, rho it recovers all three and both curves to 1e-4, and a knot that no smile
expiry reaches is pinned by the futures whose windows cover it, while without them its column
is zero and it stays where it started.

`examples/spy_rbergomi_joint.py` fits the eight SPY sessions four ways (128 steps, 40,000
paths, scored on 200,000 fresh paths), with the monthly VX settlements of the same day whose
window ends before the last fitted expiry (two or three per session, the front one sometimes
a day from expiry):

| fit | mean smile RMSE (vol pts) | mean abs futures miss (VIX pts) |
|---|---|---|
| smiles only | 0.223 | 2.38 |
| smiles + VX | 0.501 | 0.43 |
| smiles + VX, smooth = 0.25 | 0.585 | 0.47 |
| joint: H, eta, rho shared, smooth = 0.25 | 0.668 | 0.59 |

![rough Bergomi with VX futures in the fit](img/spy_rbergomi_joint.png)

The smile-only curve prices every VX future too low, by 0.3 to 3.9 VIX points, and on every
session the miss grows with expiry. That is the SPX/VIX problem showing up in its cheapest form: the eta of 2.9
to 3.1 the SPY skew needs makes VIX_T so dispersed that E[sqrt(VIX_T^2)] sits far below
sqrt(E[VIX_T^2]). With the futures in the fit the optimizer lowers eta to 2.6 to 2.9 (6 Nov is
the exception at 3.19) and raises the curve under the windows, and the misses fall to 0.2 to
0.6, all still negative. On 19 and 20 Oct it gets there by pushing rho to the -0.999 bound
and H to 0.05 or 0.06, and with the penalty on 27 and 28 Oct too, which says the model is out of room
rather than that the market is that rough.
The smile error more than doubles. Part of the gap is the underlying: VX settles on SPX
options and these are SPY smiles, but a 2.4 point miss is far too large to be that alone.

The smoothness penalty costs 0.08 vol pts of smile error and moves the misses by at most
0.3, so at this weight the smiles and the futures pin the curve and the penalty mostly
trims the 8-to-14-day dip. Sharing H, eta and rho across all eight sessions (59 parameters,
12 Jacobians, 150 s) lands on H 0.124, eta 2.64, rho -0.775 and costs another 0.08 vol pts
against per-session parameters with the same penalty. Holding the three fixed over four weeks
costs less than a third of what adding the futures did.

VIX options go into the same least squares. `vixmodel.rough_calls` prices VIX calls on the
Cholesky QMC points the futures use, with pathwise gradients: dC/dtheta is the mean of
1{VIX > K} dVIX/dtheta, and the future is the call struck at zero. `rough_smile` turns that
into Black implied vols with the model future as forward, and their Jacobian is
(dO - dO/dF dF) / vega, where O is the out-of-the-money price and dO/dF is N(d1) for a call
and N(d1) - 1 for a put. Implied vols match the eigen-truncated Gaussian law to 2e-3 and the
Jacobian matches bumps of 1e-7. Larger bumps disagree by up to 2% in the knot columns,
because a bump of 1e-5 moves some of the 16,384 points across a strike and the bumped price
picks up those kinks while the pathwise derivative does not. A `Session` takes `vix=` smiles,
weighted inside the 0.8 to 2.5 forward band by inverse bid-ask spread like the quintic fit.
On synthetic data the VIX options pin a forward variance knot that no SPY expiry reaches to
0.2%.

`examples/spy_rbergomi_vix.py` fits the 6 November SPY session (seven expiries out to 83
days) with the two VX futures, then again with the 18 November and 16 December VIX smiles
(the January one ends past the last SPY expiry):

| fit | H | eta | rho | SPY RMSE | VX miss | VIX RMSE, 12 / 40 days |
|---|---|---|---|---|---|---|
| smiles + VX | 0.218 | 3.19 | -0.810 | 0.40 | -0.40 / -0.37 | 65.8 / 86.2 |
| smiles + VX + VIX options | 0.021 | 3.72 | -0.999 | 3.67 | -1.29 / +0.04 | 36.3 / 25.7 |

![rough Bergomi with VIX options in the fit](img/spy_rbergomi_vix.png)

The one-factor model has no way to fit both. Without the VIX smiles it prices VIX options
at 210% to 250% vol against 100% to 160% at the money, flat across strikes. Asked to fit
them, it drives H to 0.02 and rho to its bound, raises eta, and carves the forward variance
curve into a sawtooth with two knots at the floor, which buys a slope in the VIX smile and
lowers its level at a cost of 3.3 vol points on SPY. The VIX smile still rises far less
than the market's, and the 40-day level sits 25 points high. Fitting the rough Bergomi with
the same data on SPX (next section) lands in the same corner.

---

[All write-ups](README.md) · Next: [The SPY surface](surface.md)
