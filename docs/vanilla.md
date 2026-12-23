# Vanilla options

## Implied vol

The solver works in Jaeckel's normalized coordinates: with
x = ln(F/K) and total vol s = sigma*sqrt(T), the undiscounted call over sqrt(FK) is
b(x, s) = e^{x/2} N(x/s + s/2) - e^{-x/2} N(x/s - s/2). Puts and in-the-money calls
map to an out-of-the-money call by parity, so there is one equation to solve. b is
convex in s below s_c = sqrt(-2x) and concave above it. Above s_c, Newton from s_c
climbs to the root without overshooting. Below it, the solver runs Newton on ln b,
written with `erfcx` so it never underflows, which inverts prices as small as 1e-246.
Over a 60 x 60 grid of moneyness and vol it needs 11 iterations at most (median 5) and
takes about 0.4 microseconds per option, vectorized. The tests check it against
50-digit mpmath prices.

## Trees

CRR's error oscillates as the strike moves between terminal nodes.
Leisen-Reimer picks the up-probability by Peizer-Pratt inversion so the tree
reproduces N(d1) and N(d2), and converges at O(1/n^2) for European options:

![convergence](img/convergence.png)

The CRR tree for an American call with rates (r, q) maps node by node onto the tree
for the put with (q, r), so McDonald-Schroder put-call symmetry holds there to 1e-12.

## Crank-Nicolson

The grid is uniform in ln S, so one tridiagonal matrix serves
every step. Starting values are cell averages of the payoff, and the first two
Crank-Nicolson steps are replaced by four implicit Euler half steps (Rannacher).
Without those half steps, with 25 time steps on a 1000-node grid, gamma at the money
comes out 3.0 off when the true value is 0.039. With them it is within 1.3e-5.
American exercise uses Brennan-Schwartz. For a put, elimination runs from the top of
the grid down and back-substitution runs back up, applying the exercise floor as it
goes. The American put above matches the 1001-step Leisen-Reimer tree to 6e-5.

## Fast American pricing

`alo` is Andersen, Lake and Offengenden's (2015) method. Kim's
representation writes the American put as the European put plus an early exercise premium,
an integral over the exercise boundary B(u). Value matching at S = B(tau) rearranges into a
fixed point

    B(tau) = K exp(-(r - q) tau) N(tau, B) / D(tau, B)
    N = Phi(d-(tau, B/K)) + r int_0^tau exp(r u) Phi(d-(tau - u, B(tau)/B(u))) du
    D = Phi(d+(tau, B/K)) + q int_0^tau exp(q u) Phi(d+(tau - u, B(tau)/B(u))) du

which is the paper's FP-A. Smooth pasting gives FP-B (`scheme="B"`): the same kind of
equation with densities in place of the normal CDFs, after adding the identity
B exp(-q tau) phi(d+) = K exp(-r tau) phi(d-) to both sides. The boundary lives on n + 1
Chebyshev nodes in sqrt(tau), stored as H = ln(B/X)^2 with X = K min(1, r/q), which flattens
the sqrt(tau ln tau) shape near expiry. Calls go through put-call symmetry (swap S with K and
r with q), and prices scale with the strike, so one boundary solved for a unit strike prices
a whole strike strip.

Two things changed from my first version. Gauss-Legendre with the paper's z = sqrt(tau - u)
substitution converged only algebraically: on a 1-year ATM put with K = 100 the error was
1.4e-5 with 16 quadrature nodes, 2.5e-7 with 64 and 1e-8 with 256, while going from 16 to
128 Chebyshev nodes changed nothing. B(u) has a sqrt(u ln u) singularity at u = 0 that the
substitution leaves alone. Tanh-sinh quadrature on u handles both endpoints, and with it the
price converges to 1e-10 at n = 16. Second, FP-B takes fewer iterations when it converges,
but with sigma = 5% and r = 10% it wanders off to a boundary below the perpetual one, while
FP-A converges (0.0045443 per unit strike against 0.0045433 from a 4001-step tree). Andersen's
own slides say FP-A is the more robust of the two when drift dominates, so it is the default. A
Jacobi-Newton step built from the derivative with B(u) frozen did not cut the iteration
count in any case I tried, so it is not in the code.

Andersen publishes 0.10695270275 as the premium for S = K = 100, r = q = 5%, sigma = 0.25,
T = 1, computed with 1024 quadrature nodes. `alo` gives 0.10695270275 with n = 32 and
0.10695270247 with the defaults. At the boundary node the value matches K - B(T) to 4e-15,
and the one-sided delta is -1 within 2e-4. A boundary solved over 200 years ends within 0.2%
of the perpetual boundary K lambda / (lambda - 1).

![American pricing](img/american_alo.png)

On 394 random puts (T from 0.05 to 3 years, r up to 10%, q up to 10%, sigma from 10% to
60%, spot within 20% of the strike), against a converged ALO price:

| method | settings | RMSE | microseconds per option |
|---|---|---|---|
| ALO | n = 6, h = 0.5, 6 iterations | 6.8e-5 | 556 |
| ALO | n = 12, h = 0.25, 12 iterations | 4.9e-7 | 1396 |
| ALO | n = 16, h = 0.25, up to 64 iterations | 1.5e-7 | 5178 |
| Leisen-Reimer tree | 1001 steps | 8.1e-4 | 2751 |
| Leisen-Reimer tree | 10001 steps | 7.9e-5 | 583279 |

Both are numpy, the tree vectorized over 20 options at a time. The paper reports about
100,000 options a second in C++; most of the 0.5 ms here is Python overhead per call, not
arithmetic.

## Longstaff-Schwartz with a dual upper bound

`lsm.fit` simulates paths, walks back over
the exercise dates and regresses the realized discounted cash flow on a small basis, using
in-the-money paths only (Longstaff and Schwartz 2001). Under GBM the basis is 1, m, m^2, m^3
with m = S/K; under Heston (`lsm.HestonQE`, Andersen's QE steps) it adds v, v^2 and m v.
`lsm.lower` runs the fitted rule on fresh paths, so its estimate is the value of one
feasible exercise policy and a true lower bound, without the optimism of reusing the
regression paths.

`lsm.gap` is Andersen and Broadie's (2004) primal-dual bound. For any martingale M with
M_0 = 0, V_0 <= E[max_t (h_t - M_t)]. The martingale comes from the policy's own value
process L_t, with increments L_{t+1} - E_t[L_{t+1}] estimated by nested simulation from
every outer path. If D_t is the sum, over earlier dates where the rule exercised, of
continuation minus payoff, the term inside the max telescopes to L_0 + h_t - L_t + D_t. So
continuation values are only needed on in-the-money dates (Broadie and Cao 2008), the
per-path gap is never negative, and the upper bound is the lower bound plus the mean gap.
The 95% interval runs from the lower bound minus 1.96 se to the upper bound plus 1.96 se.

Both estimators use the discounted European price stopped at the exercise date,
e^{-r tau} P(tau, S_tau, v_tau), as a control: it is a martingale, so its mean is P(0)
(Rasmussen 2005). Under GBM P is Black-Scholes. Under Heston the characteristic function
is exp(C(u, tau) + D(u, tau) v), so one set of COS coefficients prices every path at once
with a matrix of exp(D v) terms. Paths are grouped into bands where v changes by at most a
factor of two, each with its own truncation interval: one interval over the whole v range
needed 256 terms for 1.3e-4 accuracy at tau = 0.005, the bands reach 2.2e-7 with 128.
Inside the nested simulations the control enters with coefficient 1, which keeps each
continuation estimate unbiased.

The Longstaff-Schwartz put (S = 36, K = 40, r = 6%, sigma = 20%, T = 1, 50 dates) is a
Bermudan, and a 20,000-step binomial tree that only allows exercise on the 50 dates gives
4.4778. That is the "finite difference" 4.478 in their Table 1; the American price is
4.4867. Twenty thousand paths and 200 x 100 nested paths bracket 4.4778 in intervals 0.021
to 0.025 wide.

Under Heston, the American put of Ikonen and Toivanen (K = 10, T = 0.25, r = 10%,
kappa = 5, theta = 0.16, xi = 0.9, rho = 0.1), with 50 exercise dates, 200,000 regression
and pricing paths and 1,000 x 200 nested paths:

| v0 | S | Ikonen-Toivanen | lower (se) | upper (se) |
|---|---|---|---|---|
| 0.0625 | 9 | 1.107629 | 1.104920 (6.5e-5) | 1.108064 (2.0e-4) |
| 0.0625 | 10 | 0.520038 | 0.518234 (3.5e-5) | 0.519898 (1.6e-4) |
| 0.0625 | 11 | 0.213681 | 0.212834 (1.9e-5) | 0.213598 (1.4e-4) |
| 0.0625 | 12 | 0.082046 | 0.081745 (1.0e-5) | 0.081936 (4.6e-5) |
| 0.25 | 9 | 1.333640 | 1.330881 (6.0e-5) | 1.333709 (2.3e-4) |
| 0.25 | 10 | 0.795983 | 0.793625 (4.2e-5) | 0.795860 (1.6e-4) |
| 0.25 | 11 | 0.448277 | 0.447011 (2.9e-5) | 0.447968 (1.2e-4) |
| 0.25 | 12 | 0.242813 | 0.241975 (2.1e-5) | 0.242789 (1.6e-4) |

The reference prices are American, the bounds are for a Bermudan with 50 dates, so upper
bounds a little below the reference (0.519898 against 0.520038) are expected; Haentjens
and in 't Hout's table lists the same references to four digits. Six of the eight 95%
intervals contain the American price and the other two end 2e-5 and 7e-5 below it. The
widths run from 3e-4 to 3.7e-3, almost all of it on the lower side, where the regression
policy gives away a little value.

![Longstaff-Schwartz and Andersen-Broadie](img/american_lsm.png)

The right panel is the part that makes the dual bound usable. With plain inner paths the
gap is mostly noise in the continuation estimates (a max of noisy terms is biased up): it
falls from 0.154 with 10 inner paths to 0.0080 with 500, roughly as n^-0.76. With the
stopped European control it is 0.0025 at 10 inner paths and flat at about 1.4e-3 from 50
on. What is left is the real duality gap of the regression policy, not simulation noise.

## Monte Carlo

Antithetic pairs are averaged before computing the standard error.
Treating 2n correlated draws as independent would misstate it, and a test checks the
reported error against the spread of 400 independent runs. The arithmetic Asian uses
the geometric Asian as a control (Kemna and Vorst), since it has a closed form. On
the example above the control cuts the standard error by 36x.

## Variance reduction, side by side

`examples/variance_reduction.py` runs every Monte
Carlo pricer in the repo with and without its variance reduction, at the same path count
(2^16, or 2^20 for the European), three seeds each. The variance ratio is plain variance
over reduced variance; the efficiency gain also charges for time, plain variance x time
over reduced variance x time, so a trick that doubles the cost has to more than halve the
variance to win.

| case | technique | price | stderr | ms | variance ratio | efficiency |
|---|---|---|---|---|---|---|
| European call | plain | 10.4706 | 1.4e-2 | 23.2 | 1.0 | 1.0 |
| European call | antithetic | 10.4630 | 1.0e-2 | 21.7 | 2.0 | 2.1 |
| European call | stock control | 10.4565 | 5.5e-3 | 30.4 | 6.9 | 5.3 |
| European call | both | 10.4519 | 2.7e-3 | 25.4 | 28.5 | 26.0 |
| Asian call, 64 fixings | plain | 8.0357 | 4.8e-2 | 44.7 | 1.0 | 1.0 |
| Asian call, 64 fixings | antithetic | 7.9692 | 3.5e-2 | 30.1 | 1.8 | 2.7 |
| Asian call, 64 fixings | geometric control | 8.0465 | 2.0e-3 | 43.9 | 584 | 596 |
| Asian call, 64 fixings | RQMC, forward | 8.0532 | 9.4e-3 | 126.6 | 25.6 | 9.1 |
| Asian call, 64 fixings | RQMC, bridge | 8.0468 | 1.8e-3 | 139.7 | 719 | 230 |
| Asian call, 64 fixings | RQMC, bridge + control | 8.0447 | 3.2e-4 | 139.4 | 22,933 | 7,359 |
| Down-and-out call | plain | 9.0047 | 6.9e-2 | 67.0 | 1.0 | 1.0 |
| Down-and-out call | antithetic | 8.9728 | 5.8e-2 | 53.6 | 1.4 | 1.7 |
| Down-and-out call | vanilla control | 9.0778 | 3.2e-2 | 67.6 | 4.6 | 4.6 |
| Down-and-out call | both | 9.0681 | 3.1e-2 | 57.8 | 4.8 | 5.6 |
| Heston call, 5 years | plain | 33.8162 | 2.2e-1 | 201.7 | 1.0 | 1.0 |
| Heston call, 5 years | antithetic | 33.5968 | 2.0e-1 | 170.5 | 1.3 | 1.5 |
| Heston call, 5 years | forward control | 33.5212 | 6.2e-2 | 174.7 | 12.9 | 14.9 |
| Heston call, 5 years | both | 33.5685 | 5.9e-2 | 161.0 | 14.2 | 17.7 |
| Bermudan put, LSM lower bound | plain | 4.4738 | 1.1e-2 | 53.0 | 1.0 | 1.0 |
| Bermudan put, LSM lower bound | stopped European control | 4.4746 | 7.9e-4 | 58.0 | 205 | 188 |
| Bermudan put, duality gap | plain | 0.1965 | 7.9e-3 | 670.4 | 1.0 | 1.0 |
| Bermudan put, duality gap | inner European control | 0.0107 | 8.1e-4 | 769.4 | 95.7 | 83.4 |

![variance reduction](img/variance_reduction.png)

Notes on the table:

- A control works as well as its correlation with the payoff, and the variance ratio is
  1 / (1 - corr^2). The geometric Asian is almost the same payoff as the arithmetic one
  (ratio 584); the stock is a weak control for an ATM call (6.9) and so is the vanilla for a
  knock-out (4.6).
- Antithetics help when the payoff is close to monotone in the normals and do nothing for
  the rest. On the European they double the variance ratio, and with the stock control on top
  it reaches 28.5. On the knock-out and on Heston they barely move.
- `qmc.asian` is randomized quasi-Monte Carlo: 16 independent Owen-scrambled Sobol sets of
  4,096 points, with the standard error taken from the spread of the 16 estimates (a test
  checks it against 60 independent runs). With the forward construction (one dimension per
  fixing) Sobol gains only 26x, because most of the variance sits in the last, badly
  stratified dimensions. With a Brownian bridge the first dimension sets W_T, the next
  W_{T/2}, and so on, so the low, well-stratified Sobol coordinates carry the large-scale
  moves (Caflisch, Morokoff and Owen's effective dimension). That makes it 719x, and the
  geometric control on top brings the standard error of the 64-fixing Asian down to 3.2e-4
  with 65,536 paths. Scrambled Sobol plus the bridge costs about 3x per path in numpy.
- The duality gap row is the most important one. Its "price" is the gap itself, and the
  control does not just shrink the error bar: it removes the upward bias of a max over
  noisy continuation estimates, so the gap drops from 0.197 to 0.011.

## Asian options

Vecer (2001) replicates the average. Holding
Delta_t = (e^{-q(T-t)} - e^{-r(T-t)}) / ((r - q) T) shares, financed in cash, turns
X_0 = Delta_0 S - e^{-rT} K into X_T = A_T - K. With the stock as numeraire,
z = X_t / (S_t e^{-q(T-t)}) follows dz = sigma (phi_t - z) dW, where
phi_t = (1 - e^{-(r-q)(T-t)}) / ((r - q) T), and the call is S e^{-qT} u(0, z_0) with

    u_t + sigma^2 (phi_t - z)^2 u_zz / 2 = 0,    u(T, z) = max(z, 0).

That is one space dimension with no drift and no discounting. A discrete average only
changes phi_t, which becomes a step function that drops by e^{-(r-q)(T - t_i)} / n at
each fixing t_i, so `asian.vecer` takes `n_fix` and lines its time steps up with the
fixings. Delta and gamma come from u by the chain rule, and gamma is
e^{-qT} u_zz (K e^{-(r-q)T})^2 / S^3. The call minus the put is z itself, a linear
function the scheme reproduces exactly, so put-call parity holds to 1e-11.

z - phi_t is roughly lognormal, so the grid reaches down to
phi_0 - (K/S) e^{-(r-q)T} e^{n_sd sigma sqrt(T)}. With n_sd = 6 the long, volatile case
below was 7e-5 off on 800 nodes, worse than on 400, because the grid was mostly empty
space. n_sd = 4 gives at most 4e-6 over Linetsky's seven cases on 800 nodes and 1e-6 on
1600. On 1600 x 800 (about 50 ms each), against Linetsky's (2004) spectral expansion:

| S | r | sigma | T | Linetsky | Vecer error | lognormal error |
|---:|---:|---:|---:|---:|---:|---:|
| 2.0 | 0.02 | 0.10 | 1 | 0.0559860415 | -2.4e-8 | 6.8e-5 |
| 2.0 | 0.18 | 0.30 | 1 | 0.2183875466 | -1.5e-7 | 1.44e-3 |
| 2.0 | 0.0125 | 0.25 | 2 | 0.1722687410 | 3.9e-8 | 1.22e-3 |
| 1.9 | 0.05 | 0.50 | 1 | 0.1931737903 | 9.9e-7 | 2.21e-3 |
| 2.0 | 0.05 | 0.50 | 1 | 0.2464156905 | 1.5e-7 | 3.38e-3 |
| 2.1 | 0.05 | 0.50 | 1 | 0.3062203648 | -4.3e-7 | 4.43e-3 |
| 2.0 | 0.05 | 0.50 | 2 | 0.3500952190 | 8.9e-7 | 9.11e-3 |

The errors fall by about four on each doubling of the grid. The discrete version agrees
with the Kemna-Vorst controlled Monte Carlo within four standard errors at 12 and 52
fixings, and its delta with the pathwise Monte Carlo delta. `asian.lognormal` is the
Levy (continuous) and Turnbull-Wakeman (discrete) approximation: a lognormal with the
average's first two moments. E[A^2] for the continuous average is
(2 S^2 / T^2) int_0^T e^{gu} u exprel((g + sigma^2) u) du with g = r - q, done with
32-point Gauss-Legendre, so r = q needs no special case. It overprices every case, by
0.1% at 10% vol and 2.6% at 50% vol over two years.

---

[All write-ups](README.md) · Next: [Barriers](barriers.md)
