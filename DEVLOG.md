# vol-lab devlog

## 2026-10-19: Pricing core, then real SPY smiles

First real day: Black-Scholes, implied vol, trees, the PDE solver and Monte Carlo,
plus real option chains and the first smiles.

Built:

- Scaffold: hatchling `src/` layout, ruff, pytest, GitHub Actions on Python 3.10 and
  3.12. Runtime dependencies are numpy and scipy (plus tzdata on Windows); mpmath is
  test-only.
- `bs.py`: Black-Scholes-Merton prices and Greeks (delta, gamma, vega, theta, rho,
  vanna, volga) with a dividend yield, all broadcasting over arrays.
- `iv.py`: implied vol in Jaeckel's normalized coordinates. Manaster-Koehler
  inflection point s_c = sqrt(-2x) splits the problem: plain Newton above s_c
  (concave, monotone convergence), Newton on ln b below it with a bisection guard. ln b
  is computed through `erfcx`, so it has no underflow. At the money it inverts in
  closed form with `erfinv`.
- `trees.py`: CRR and Leisen-Reimer binomial trees and a trinomial tree, European and
  American.
- `pde.py`: Crank-Nicolson in ln S with cell-averaged payoffs, Rannacher start-up and
  Brennan-Schwartz for American exercise.
- `mc.py`: European Monte Carlo with antithetics and an S_T control, the closed-form
  discrete geometric Asian, and the arithmetic Asian with the Kemna-Vorst control.
- `chains.py`: CBOE delayed-quote loader with a snapshot cache, plus an OCC symbol parser.
- `rates.py`: Treasury daily bill rates turned into a continuous zero curve.
- `surface.py`: per-expiry forward and discount, OTM smiles with bid/ask vols,
  call-spread, butterfly and calendar checks.
- Two charts: tree/PDE convergence and the SPY smiles.

Checks (all measured today):

- Black-Scholes matches Hull's Example 15.6 (4.76 and 0.81) and numerical
  integration of the payoff against the lognormal density to 1e-10. Each Greek is
  checked against a central difference.
- Implied vol round-trips 50-digit mpmath prices to 1e-13, including b ~ 3e-246.
  Over a 60 x 60 grid of x in [-3, -1e-6] and s in [0.02, 4] it takes at most 11
  iterations (median 5), about 0.4 microseconds per option vectorized.
- CRR 5-step American put on Hull's example gives 4.488459. Leisen-Reimer's
  European error falls by 4x per doubling of n (1.5e-6 at n = 401).
- Crank-Nicolson European error ratios are 4.0 per grid doubling. The American put
  (Hull's example, 800 x 800) gives 4.284111 against 4.284172 for the 1001-step
  Leisen-Reimer tree.
- Brennan-Schwartz output satisfies the LCP conditions to 1e-12 on a real put step.
- Monte Carlo: the reported standard error matches the spread of 400 independent
  runs within 15%, for plain and antithetic sampling. Kemna-Vorst cuts the Asian
  standard error from 0.0254 to 0.00070 at 100k paths.
- SPY, 2026-10-19 20:37 UTC: 12730 quotes, 27 expiries at least a week out, 5004
  OTM strikes after cleaning. Near the money my vols are within 0.2 vol points of
  CBOE's. Executable-price arbitrage checks find nothing. Mid prices violate
  convexity at 552 strikes, falling to 73 with a one-cent tolerance, so it's tick
  noise in the wings. Calendar check: 2 grid points, in the far put wing between
  the Dec 2028 and Jan 2029 expiries.

Design notes and things that went wrong:

- The first implied-vol version took 55 iterations on some inputs. A converged
  iterate landed exactly on the bracket edge, the non-strict bracket test called that
  "outside", and the solver bisected away from the root. Making the test strict fixed
  it. Later the wide-grid check found a second problem near the money: rounding noise
  in ln b kept steps just above a 1e-14 tolerance until max_iter. With quadratic
  convergence a 1e-12 step bound loses nothing, so the tolerance is now 1e-12, and a
  regression test pins the iteration count.
- Rannacher matters for Greeks more than prices. With 25 time steps on 1000 space
  nodes, plain Crank-Nicolson gets ATM gamma wrong by 3.0 (true value 0.039). Four
  implicit half steps bring that to 1.3e-5.
- Parity regression on SPY returned D > 1, a rate of -30% on the weekly expiries.
  Early-exercise value in ITM puts (and ITM calls before ex-dividend dates) tilts the
  C - P line. Narrower strike windows only reduced the bias. American chains now
  use the Treasury bill curve for D and the VIX recipe for F. The regression stays
  for European chains and is tested on synthetic Black-Scholes quotes. FRED's
  keyless CSV timed out, and the Treasury's own CSV worked first time.
- The butterfly check uses the lam-weighted butterfly price instead of comparing
  slopes. Both are the same inequality, but slope differences flipped sign on
  rounding where mid curves are exactly linear. Mid counts moved from 939 to 687
  between two equivalent formulas. A 1e-9 tolerance makes the count stable.
- `.gitignore` had `data/`, which also hid `tests/data/`. It is now `/data/`.

Next: de-Americanize the SPY quotes with a tree, then SVI per
expiry fitted to the bid/ask vols, using the arbitrage checks from
today as acceptance tests.

## 2026-10-21: De-Americanized quotes, SVI, SSVI and local vol

The SPY smiles from the first day were American quotes read as European. Today
they get converted properly, then fitted: raw SVI per expiry with a butterfly
constraint, an SSVI surface on top, and Dupire local vol from that surface.

Built:

- `american.py`: a Leisen-Reimer tree vectorized across options that rolls back
  the American and European values together (`lr_pair`), and
  `european_equivalent`, the fixed point E = A - (amer(s) - euro(s)) with s the
  Black-Scholes vol of E. It converges in 2 to 8 iterations.
- `surface.american_forward` and `smile(..., american=True)`: the forward is
  re-estimated from de-Americanized near-the-money pairs until it stops moving,
  then the OTM bid, mid and ask are converted before inverting for vols.
- `svi.py`: raw SVI with first and second derivatives, Gatheral-Jacquier g(k) and
  the implied density, the quasi-explicit fit and an optional butterfly-free
  polish.
- `ssvi.py`: SSVI with the power-law phi, pool-adjacent-violators for theta, and
  a global fit of (rho, eta, gamma) inside the no-arbitrage region.
- `localvol.py`: local variance from any w(k, T) and an antithetic Monte Carlo of
  the log-forward under it.
- `examples/spy_svi.py` and two charts: the call/put vol gap before and after
  de-Americanizing, and six SPY expiries with their SVI and SSVI fits.

Checks (all measured today, on the CBOE snapshot from 2026-10-21 03:56 UTC, which
holds the 2026-10-20 closing quotes):

- `lr_pair` matches the scalar tree to 1e-12. De-Americanizing Crank-Nicolson
  American prices (1500 x 1500 grid) gives back the input vol to 1e-4 for puts
  and calls. The error halves with each doubling of tree steps (1.1e-4, 5.5e-5,
  3.1e-5, 1.5e-5 at n = 51, 101, 201, 401), which is the O(1/n) you expect from an
  American tree. Without the conversion a two-year 95-strike put reads 1.1 vol
  points too high.
- On a synthetic two-year American chain, `american_forward` is 0.006 off the
  true forward and plain parity is 1.22 off. Smile vols come back within 1e-4,
  against 1.2 vol points without de-Americanizing.
- SPY call/put vol gap at the same strike: 0.7 to 5.7 vol points as European,
  0.07 to 2.0 after.
- SVI: the fit recovers known parameters to 1e-6. g(k) agrees with a
  Breeden-Litzenberger second difference to 1e-5 relative, and the density
  integrates to 1 with mean 1 to 1e-8. Vogt's slice has g down to -0.033.
- On SPY, 20 of 27 unconstrained SVI fits have g < 0, all in the right wing past
  the last strike. Constrained fits all have g >= 9.6e-5 on [-8, 8], with a median
  vol RMSE of 0.38 points over every quoted strike.
- SSVI static-arbitrage properties hold on a 4001 x 300 (k, T) grid for 12
  parameter sets at the eta bound. The fit recovers synthetic parameters to 1e-3.
  On SPY it is pinned at the boundary: rho = -0.60, eta(1 + |rho|) = 2, gamma = 1/2.
- Local vol matches Dupire's call-price formula to 1e-4 relative. A 100k-path
  Monte Carlo under it reprices the SSVI smile within 2.6 standard errors at four
  strikes. On SPY the ATM local-vol skew is 1.84 to 2.34 times the implied skew
  between 0.1 and 2 years.

Design notes and things that went wrong:

- The first plan was to estimate the rate as well, by running the parity
  regression on de-Americanized quotes and iterating. On synthetic data it
  recovered r to 5e-4, on SPY it diverged to r = 20%. The bill rate stays. The
  implied dividend yield on long SPY expiries comes out near zero, which most
  likely means the options are priced off a financing rate above bills.
- The Zeliade bounds put a >= 0, and that pinned a at zero for every expiry
  under a year, and most expiries had under 10% of strikes inside the spread. Short smiles
  need negative a. Dropping the lower bound fixed it, and minimum variance stays
  positive in every SPY fit.
- Zeliade bound c by 4 sigma, which is a wing slope of 4. Lee's moment formula
  caps the slope at 2, so the box here is [0, 2 sigma].
- SLSQP on the raw parameters with g >= 0 failed on the short expiries. It
  started far outside the feasible set and stepped into regions with w < 0,
  where g isn't defined. Two fixes: optimize in coordinates where minimum
  variance and Lee's bound can't be violated, and also start from an SSVI-shaped
  slice, which is feasible by construction.
- I first wrote the second SSVI bound as phi <= sqrt(theta * lim) instead of
  sqrt(lim). Short slices became nearly flat and the fallback fits were 26 vol
  points off on SPY, which is how it showed up. The bound test covers
  theta = 1e-4 now.
- In the example the first gap numbers were 45 vol points, because the put
  vols were inverted as calls.

Next: eSSVI, with rho depending on theta, so the surface can carry the steep
weekly skew; then Heston through its characteristic function.

## 2026-10-22: eSSVI, Heston and Fourier pricing

Two things today. The surface gets a correlation per expiry (eSSVI), built so
that every candidate the optimizer tries is free of static arbitrage. Then Heston:
the characteristic function, three Fourier pricers, and a calibration to the same
SPY quotes.

Built:

- `essvi.py`: eSSVI slices in (theta, psi, rho), Hendriks-Martini interpolation
  between expiries and extrapolation at both ends, and Mingone's global
  parametrization (`build`, `to_free`, `from_free`), in which a box of free
  coordinates maps onto surfaces that satisfy the butterfly and calendar
  conditions. `fit` starts from SSVI and runs one bounded least squares over all
  3N coordinates on the spread-weighted vol error.
- `fourier.py`: Lewis's single integral (adaptive quadrature, the reference),
  Carr-Madan FFT, the COS method, the Fang-Oosterlee truncation range and a
  numerical fourth cumulant.
- `heston.py`: the characteristic function in the "little Heston trap" form, c1
  and c2 in closed form, COS pricing, model implied vols, and `calibrate`.
- `surface.vol_weights`, shared by both fits.
- `examples/spy_essvi.py` and `examples/spy_heston.py`, with two charts.

Checks (all measured today, on CBOE's SPY snapshot from 2026-10-22 20:12 UTC):

- Twelve random points of the eSSVI box give g(k) > -1e-10 on k in [-4, 4] and
  w non-decreasing in T, over 400 maturities between and on the knots. On the SPY
  fit, min g over [-6, 6] x [0.002, 3] is 0.25. The fit recovers a synthetic
  surface with rho moving from -0.85 to -0.5 to 1e-4, where SSVI can't.
- eSSVI on SPY: median spread-weighted vol RMSE per expiry 1.83 (SSVI) to 1.30,
  better on 24 of 28 expiries. Fitted rho is between -0.48 and -0.64 with no
  trend, and phi runs 9 to 30% above the SSVI power law.
- Lewis, COS and Carr-Madan reproduce Black-Scholes to 1e-10, 1e-12 and 1e-6.
  COS on Black-Scholes reaches 1e-12 by N = 64.
- Heston: 5.7851554340 and 22.3189457912 against Fang and Oosterlee's published
  5.785155450 and 22.318945791475, and 7.27423 against NAG's 7.2743. COS agrees
  with Lewis to 1e-9 at N = 2048 on four parameter sets. A 100k-path Euler
  simulation agrees within four standard errors. With xi at 0.04, 0.02 and 0.01,
  the gap to Black-Scholes at the average variance halves each step.
- Speed for 1000 strikes at T = 1: COS (N = 512) 16.5 ms at 4e-10, Carr-Madan
  0.9 ms at 3e-7, Lewis 1.4 ms per strike.
- Calibration on SPY: 2.1 s, v0 = 0.0276, kappa = 3.55, theta = 0.0505, xi = 1.48,
  rho = -0.67. Per-expiry vol RMSE between 5 and 95 delta is 0.17 to 0.87 vol
  points. On synthetic Heston smiles it recovers the parameters to 1e-4, also with
  the wing vols halved.

Design notes and things that went wrong:

- The first eSSVI objective was the SSVI one, error in total variance over theta.
  It halved the weighted cost on an earlier SPY snapshot but beat SSVI in vol
  terms on only 11 of 29 expiries, because total variance weights the wings by sigma squared. Switching
  to the vol error weighted by one over the spread fixed the comparison and is
  what the chart reports.
- I tried pinning theta to the market ATM variance (rho then lives in an interval
  set by theta_i / theta_{i-1}, which is also a box). It didn't help the ATM fit,
  so the ATM loss is the SSVI shape and not theta. Free theta stayed.
- With xtol = ftol = 1e-12, least_squares was still running on SPY after ten
  minutes. 1e-8 stops after 70 Jacobians in about 6 seconds, at the same cost to
  seven digits as 1e-10.
- The c2 formula I copied for the COS range was wrong, 1% off at T = 2 and
  negative for xi = 1. I derived it from Var(X) = Var(I)/4 + E[I] - Cov(I, M),
  checked it against numerical integrals of the CIR moments and against
  finite differences of log cf, and replaced it. My first derivation used the CIR
  variance with v0 - theta in place of v0, and the finite differences caught
  that too.
- Even with the right c2, COS at T = 1 was 4e-5 off for every N. The range was
  too narrow for Heston's exponential tail. Adding sqrt(c4) fixed it, with c4
  from a fourth difference of log cf.
- Carr-Madan with alpha = 1.5 was 13 off for xi = 1, rho = 0.3, T = 5: E[S^2.5]
  is infinite there (moment explosion). The tests run it only on parameter sets
  where that moment exists. COS needs no damping, so it is the default.
- In the calibration test I first corrupted the wings by doubling their vols, and
  the fit broke. Doubling a wing vol moves its delta back inside the 5-95 band,
  since the band is computed from the market vol. Halving keeps them outside.
- Heston can't reach the short-dated skew: on the 8-day expiry it gives 42% vol at
  the lowest strike against 83% in the market.

Next: Heston Monte Carlo with Andersen's QE scheme, checked against the COS
prices from today, then SABR.

## 2026-10-23: Heston QE Monte Carlo and SABR

Two models today. Heston gets a simulator that is unbiased at realistic step
sizes, checked against Andersen's own tables. Then SABR, with Hagan's and Obloj's
formulas, checked against QuantLib and two numerical references, and fitted to SPY.

Built:

- `heston_mc.py`: Andersen's QE scheme for the variance (quadratic branch for
  psi <= 1.5, exponential with a mass at zero above), the log-price step from the
  exact integral relation with trapezoid weights, the martingale correction, and
  full-truncation Euler for comparison. `terminal` returns S_T and v_T, `european`
  prices one strike with optional antithetic pairs and the forward as a control.
- `sabr.py`: `SABR.vol` with `formula="hagan"` or `"obloj"`, a stable z / x(z),
  `alpha_from_atm` (the cubic for alpha given the ATM vol) and `calibrate`.
- `Heston.price` now picks N itself unless told: it doubles from 128 until two
  passes agree to 1e-11 F.
- `mc._estimate` became `mc.estimate` so other modules can share it.
- `examples/heston_qe.py` and `examples/spy_sabr.py`, three charts.

Checks (all measured today):

- QE on Andersen's case I with a yearly step, 1M paths: bias -1.033 (paper -1.022),
  QE-M -0.245 (paper -0.233), Euler -6.362 (paper -6.394), all three strikes within
  four combined standard errors. Down to 1/32 the table matches his to within noise
  except Euler at 1/32 (-0.280 against -0.243, 1.9 combined standard errors).
- QE converges to the COS price within four standard errors for all three of
  Andersen's cases at four steps a year, 200k paths. Euler's bias halves when the
  step does (ratio 1.7 to 2.2 between 40 and 80 steps).
- The QE tests also pass with three other seeds.
- SABR: Hagan equals QuantLib 1.44's `sabrVolatility` to 1e-13. Against a
  conditional Black-Scholes mixing simulation for beta = 1 (nu = 0.3, T = 1): within
  7 bp from 67% to 135% of the forward, 1 bp at the money. Against QuantLib's
  finite-difference SABR engine for beta = 1/2 (grid 800 x 1600 x 200, converged to
  1e-4): 1.1 bp at the money, 14 bp at 60% of the forward.
- SPY, 2026-10-23 02:06 UTC: 56 SABR fits in 0.6 s. rho between -0.60 and -0.71,
  nu sqrt(T) between 0.83 and 1.01. Weighted vol RMSE 0.05 to 0.50 past one month,
  1.0 to 1.5 on the weeklies (SVI: 0.2 to 0.3).

Design notes and things that went wrong:

- The QE variance step uses one uniform per path: inverted directly in the
  exponential branch, through `ndtri` in the quadratic one. That keeps antithetic
  pairs simple (U and 1 - U). `ndtri` is most of why a QE step costs 1.8 Euler steps
  in numpy, where Andersen measured close to 1 in compiled code.
- Antithetic pairs only took about 10% off the standard error on these cases. The
  payoff is far from linear in the uniforms. The forward as a control variate does
  4x on deep in-the-money calls, and with it put-call parity holds exactly, because
  the regression coefficients for the call and the put differ by exactly one.
- My first test expected antithetic sampling to cut the error by 20%. It doesn't,
  so the test now asks for a smaller gain and leans on the control variate.
- While checking QE against COS I found the old default N = 512 was 0.08 off on case
  I. The Fang-Oosterlee interval with the c4 term is +-43 in log space there, and the
  cosine series needs 4096 terms. Doubling N until the price stops moving costs 3.5x
  at T = 1 (57 ms for 1000 strikes) and is right on long maturities. The
  calibration still passes N = 256 explicitly.
- Andersen defines bias as exact minus Monte Carlo. I had it the other way round at
  first and spent a minute thinking every sign in his table was flipped.
- The Obloj leading term, nu ln(F/K) / x(zeta), is 0/0 at the money and has a
  1/(1 - beta) at beta = 1. Rewriting the integral as K^(1 - beta) expm1(u) / u with
  u = (1 - beta) ln(F/K) removes both. The textbook x(z) loses digits when z is far
  below rho and rho is near 1; the reciprocal form fixes it, and a test
  differentiates x numerically against 1 / sqrt(1 - 2 rho z + z^2) out to |z| = 50.
- The first calibration took the ATM vol by linear interpolation, which misses the
  smile's curvature: alpha came out 6e-4 off on a synthetic smile. A quadratic
  through the three nearest strikes brings that to 1e-4. The remaining error is the
  cubic term on a grid spaced 0.024 in log strike; real SPY strikes are closer.
- Obloj was not better than Hagan against the finite-difference prices (15 bp
  against 14 at 60%). His correction is about the short-maturity limit and helps
  most at small T and far strikes, which is not where I could get a converged FD
  reference.
- SABR with beta = 1 fits the weeklies much better than Heston did (75% vol at the
  lowest 8-day strike, against Heston's 42% and the market's 83%), but it still
  falls short.

Next: the Hagan density problem in practice (arbitrage-free SABR via its PDE, or at
least a check that flags negative density on fitted smiles), then interactive 3D
surface plots and the first delta-hedging simulator.

## 2026-10-23 (evening): arbitrage-free SABR and delta hedging

Two pieces. SABR gets Hagan's arbitrage-free density PDE for the cases where his
formula implies a negative density, plus a check that finds those cases on a fitted
smile. Then the first hedging simulator, checked against four known results.

Built:

- `sabr.SABR.density` (second difference of out-of-the-money prices) and
  `sabr.arbitrage_strike`, the highest strike below the forward where it goes negative.
- `sabr_pde.py`: the effective forward equation of Hagan, Kumar, Lesniewski and
  Woodward on a grid uniform in the unit-vol variable y, finite volumes with the two
  absorbed masses as unknowns, TR-BDF2 in time. `solve` returns a `Density` with
  node masses, call and put prices and implied vols.
- `hedging.py`: `gbm` paths, `hedge` (long or short, priced at one vol, hedged at
  another, proportional costs, discounted P&L and the gamma P&L sum), `leland_vol`.
- `examples/sabr_arbfree.py` and `examples/delta_hedging.py`, one chart each.

Checks (all measured today):

- Mass and forward are conserved to 1e-14 on five parameter sets, T = 10 included.
  That holds by construction: the tridiagonal operator's columns sum to zero against
  both the mass weights and the first-moment weights.
- nu = 0 is CEV with absorption. Prices converge to Schroder's non-central chi-square
  formula at second order (1.4e-4, 3.5e-5, 8.6e-6 of the forward at 100, 200, 400
  nodes) and the absorbed mass to the incomplete gamma formula (0.209612 against
  0.209611). beta = 1, nu = 0 is Black-Scholes to 0.07 bp.
- At T = 0.5 the PDE agrees with Hagan's formula to 0.14 bp at the money and 1.7 bp
  one standard deviation out.
- Low-rate case (f = 4.88%, alpha 0.026, beta 1/2, rho -0.1, nu 0.4, T = 10): Hagan's
  density is negative below K = 0.90% and reaches -65. Against a 200k-path, 2000-step
  simulation with absorption, at 10% of the forward: simulation 37.7%, PDE 40.0%,
  Hagan 46.4%. At the money 12.5%, 13.1%, 13.3%. The PDE absorbs 4.4% of the mass,
  the simulation 3.0%.
- SPY, 2026-10-23 20:00 UTC: no negative Hagan density on any of 27 expiries, beta 1
  or 1/2.
- Hedging: mean P&L equals V(sigma_r) - V(sigma_i) when the drift is r (1.992 against
  1.982, within one standard error); the P&L tracks the gamma P&L with correlation
  0.9955 at daily rebalancing; the hedging error matches Derman and Kamal's
  sqrt(pi/4) vega sigma / sqrt(N) to 1.6% at daily and 1.0% at four times a day;
  call and put hedges give the same P&L to 1e-13 on every path. The tests pass with
  three other seed sets.
- Leland: at a 10 bp cost, selling at 20% and hedging daily loses 0.555 on average.
  At Leland's 21.23% it loses 0.053, of which 0.054 is the initial hedge.

Design notes and things that went wrong:

- Node masses instead of a piecewise-constant density. On a grid that is not uniform
  in F, a constant density over [F_j-1/2, F_j+1/2] has its centroid off F_j, so the
  forward is only right to O(h^2). Point masses keep it exact, and prices that are
  piecewise linear in K are still convex. The cost is the linear interpolation between
  nodes, h^2 q / 8, which on the lognormal test is under 0.1 bp at 800 nodes.
- The initial delta goes to the two nodes around f with weights that preserve both
  mass and mean. Putting f exactly on a node would tie the grid to f; this does not.
- I checked Crank-Nicolson before settling on TR-BDF2. With 10 time steps over 10
  years it produces node masses down to -0.2 on all three test cases; TR-BDF2 never
  went negative at any step count.
- In y, the left edge for beta < 1 is y(z0) with z0 = -f^(1-beta)/(1-beta). The textbook
  log form of y loses everything for large negative z. Multiplying by the conjugate
  (root - u)(root + u) = alpha^2 (1 - rho^2) gives a form that is stable on both sides.
  My first version divided by root - u inside np.where and threw a divide-by-zero
  warning from the branch it didn't use.
- When I tidied `grid` I wrote `lo = y0 = -hi`, which made the beta = 1 grid start at
  F = 0. The forward was still conserved (the operator is consistent with whatever
  grid it gets), so no conservation test caught it. The lognormal test now pins F_0.
- I first misread a table and thought the low-rate case absorbed 4% of the mass in one
  year. It was T = 10. The simulation is what convinced me the number is reasonable.
- `Density.put` went through parity first and returned 6e-14 for strikes below every
  node; summing the lower tail directly returns 0.
- Leland's mean P&L was 10% of the naive loss at every cost level, which looked like
  a bias in the formula. It is exactly the cost of buying the first delta: Leland
  prices the rebalancing, not the setup.
- Derman and Kamal is asymptotic. The test first checked it at N = 50, where the
  simulated sd is 4% below the formula, and failed at a 3% tolerance. It now runs at
  N = 100 and 400.

Next: interactive 3D surface plots, then gamma scalping on historical SPY data and
vega, vanna and volga hedging. Rough Bergomi after that.

## 2026-10-23 (night): C++ core and rough Bergomi

The first C++ in the repo: Heston QE, the GBM path averages behind the Asian pricer
and the Crank-Nicolson solver, behind a C ABI that Python loads with ctypes. Then a
first rough volatility model, rough Bergomi with the hybrid scheme, checked against
exact Cholesky simulation.

Built:

- `cpp/`: `rng.hpp` (xoshiro256**, its 2^128 jump, one stream per block of 1024
  paths), `normal.hpp` (Wichura's AS241), `ziggurat.hpp` (256 layers),
  `parallel.hpp` (atomic counter over blocks), `mc.cpp` (QE with the martingale
  correction and antithetic pairs, GBM arithmetic and geometric averages), `pde.cpp`
  (the numpy solver ported: Rannacher start, Thomas, Brennan-Schwartz), `capi.cpp`.
- CMake builds a static library, the shared `libvollab_core` (written next to the
  Python package) and a GoogleTest binary with 30 tests. CI builds the C++ with gcc
  and clang under `-Werror` and runs pytest twice, without the library and with it.
- `vollab.core` (ctypes wrapper) and a `backend="cpp"` option on
  `heston_mc.terminal`, `heston_mc.european`, `mc.arithmetic_asian` and `pde.price`.
  `mc.gbm_averages` is the old Asian loop pulled out so both backends share the
  payoff and control-variate code.
- `rbergomi.py`: `volterra` (hybrid or exact), `simulate`, `smile`, plus the pieces
  the tests check on their own (`bstar`, `pair_cov`, `hybrid_variance`,
  `volterra_cov`, `exact_cov`).
- `examples/bench_core.py` and `examples/rbergomi_smile.py`, one chart each.

Checks (all measured today):

- The C++ PDE matches the numpy one to 1e-11 on 24 cases (call/put, European/American,
  two grids, three parameter sets); on Hull's American put both print
  4.284110934882667.
- The Heston Monte Carlo tests now run on both backends. The C++ QE lands within four
  standard errors of Andersen's Table 2 biases and of the COS prices on all three of
  his cases, keeps the forward, and raises when the martingale correction is undefined.
- RNG: the first six xoshiro256** outputs from state (1, 2, 3, 4) match the reference
  generator; `jump()` equals the 256 x 256 GF(2) transition matrix raised to 2^128 by
  repeated squaring; paths are bit-identical on 1, 2, 3 and 16 threads.
- AS241 against scipy's `ndtri`: 8.3e-16 relative at worst over p from 1e-300 to
  1 - 1e-15. Phi(ndtri(p)) / p - 1 is within 1e-15 (1 + z^2) down to p = 1e-300,
  which is what a few ulps of error in z turns into in the far tail.
- Ziggurat: KS statistic times sqrt(n) under 1.63 on 1M draws, 100-bin chi-square
  under its 4-sigma bound on 4M, tail counts past 3.65 and 4.5 within 4 sigma, top
  layer area equal to the others to 1.4e-13.
- Speed, best of 3 on this machine (16 threads): Heston QE 500k x 32 in 1218 ms with
  numpy, 305 ms in C++ on one thread, 30.4 ms on sixteen. Asian 100k x 252: 304, 161,
  19.9 ms. PDE 400 x 200: European 7.26 against 0.502 ms, American 65.9 against
  0.841 ms.
- Rough Bergomi: the closed-form Volterra covariance matches quadrature with an
  algebraic weight to 1e-14; b*_k is the cell average of the kernel to 1e-12;
  simulated Var(Y), Cov(Y_T, W_T) and Cov(Y_s, Y_T) match their formulas for both
  schemes; E[V_t] = xi at three dates and E[S_T] = 1; eta = 0 gives Black-Scholes.
  With BLP's parameters and 1M paths, hybrid and exact smiles differ by at most 1.5
  standard errors at T = 0.041 and 2.3 at T = 1 (0.07 vol points). ATM skew from
  T = 0.002 to 1 has a fitted slope of -0.461 against H - 1/2 = -0.430, and sits 10 to
  26% under the leading-order formula. With eta = 0.5 and H = 0.1 the slope is -0.39
  to -0.42 over four seeds against -0.40.

Design notes and things that went wrong:

- ctypes over a C ABI instead of pybind11 or nanobind. The Windows Python is MSVC and
  the compiler here is MinGW; a C interface on numpy buffers needs nothing else, and
  `-static` on the DLL removes the libstdc++ and winpthread dependencies, which
  Python 3.8+ would not find on PATH anyway. `objdump -p` shows only the UCRT imports
  and the seven `vl_` exports.
- Reproducibility comes from tying random streams to blocks of paths, not to threads.
  The block size is part of the definition of a seed, so changing it changes every
  result; the thread count never does.
- My first Asian kernel used AS241 for every normal and was slower than numpy on one
  thread (342 ms against 253). A micro-benchmark put the inverse CDF at 6.6 ns and
  exp at 3 ns per step. numpy uses a ziggurat for `standard_normal`, so I wrote one.
  The Asian step went to 6.3 ns and QE from 384 to 305 ms. QE keeps AS241 for the
  variance step: its uniform needs to stay a uniform so the antithetic pair can use
  1 - U.
- `apply(M, v)` in the jump test compiled to `std::apply` through argument-dependent
  lookup, because the arguments are std containers. Renamed it.
- I started with `std::jthread` and switched to `std::thread` with an RAII join, so
  the build does not depend on jthread support in whatever clang and libstdc++ CI
  pairs together, which I can't test here.
- The skew in rough Bergomi comes from the kernel's singularity, so the simulation
  cannot treat the most recent step like the others; that is what the hybrid scheme's
  exact first step is for. Using the scheme's own Var(Y_t) in the compensator, rather
  than t^(2H), keeps E[V_t] = xi exact on the grid. The difference is at most 0.08%
  of the variance for H = 0.07, but it is free.
- My first `volterra` test failed one seed in eight on Var(W_T) with a 1% tolerance.
  The relative standard error of a variance from 200k draws is 0.32%, so 1% was a
  3-sigma bound checked many times over. The tolerances are now set from the actual
  standard errors, and the rough Bergomi tests pass on eight seed sets.
- The level of the ATM skew is noisy (plus or minus 25% between seeds at 200k paths)
  while its slope across maturities is stable to about 0.03, because with a fixed number of
  steps every maturity reuses the same normals rescaled. The test checks the slope.

Next: rough Bergomi in the C++ core (the convolution is the expensive part, so
probably a direct O(n^2) sum for small n and an FFT above it), a turbocharged
estimator with the mixed control variate of McCrickerd and Pakkanen, and a
calibration of rough Bergomi to the short end of the SPY surface where Heston failed.
Barriers and Asians in the core after that.

## 2026-10-27: Rough Bergomi in C++, turbocharged pricing and SPY calibration

Rough Bergomi moved into the C++ core, got McCrickerd and Pakkanen's mixed estimator,
and was calibrated to the short end of the SPY surface on a forward variance curve
taken from variance swaps.

Built:

- `cpp/include/vl/paths.hpp`: the block and stream logic that `mc.cpp` had inline,
  shared by every Monte Carlo kernel now (`for_blocks`, `for_paths`).
- `cpp/src/rbergomi.cpp`: the hybrid scheme with kappa = 1 (b*_k, the 2 x 2 exact
  first step, the Volterra sum), returning ln S_T, ln S1_T and the integrated variance
  per path, with antithetics on all three Brownian motions. `mixed_otm` evaluates the
  conditional payoff and the timer-option control for each strike, in parallel over
  strikes. Both are behind `vl_rbergomi` and `vl_mixed_otm`; the ABI is now 2.
- `rbergomi.terminal` (numpy or C++), `base_otm`, `mixed_otm`, and `smile` with
  `estimator`, `antithetic` and `backend`. `RoughBergomi.xi` can be a curve.
- `varswap.py`: `total_variance` (the log-contract integral over a smile),
  `ForwardVariance` (piecewise-constant xi(t), right-continuous) and `from_surface`.
- `rbergomi.calibrate`: H, eta and rho by least squares on simulated vols with fixed
  seeds and xi held fixed. `surface.delta_band` is now shared with `heston.calibrate`.
- `examples/rbergomi_turbo.py`, `examples/spy_rbergomi.py`, and a rough Bergomi row in
  `bench_core.py`.

Checks (all measured today):

- C++: b*_k sits between k - 1 and k and approaches k - 1/2 + (alpha - 1) / (24 (k -
  1/2)) at k = 100 and 1000; the scheme variance is exact on the first step and within
  0.1% of t^(2H) after. With eta = 0 the integrated variance is exact and antithetic
  ln S1 pairs sum to -rho^2 xi T to 1e-14. E[S], E[S1] and E[Q] are right within four
  standard errors on a two-level xi curve. The variance of Q matches a closed form built
  from the scheme's own covariance of (Y_s, Y_t), on four seeds; shifting the kernel by
  one step in that formula fails at about 8 sigma, so the test can see an indexing bug.
  Threads and path count do not change the paths.
- The mixed estimator is exact (zero standard error) when rho = 0 and eta = 0, agrees
  with plain payoffs on the same paths, and reproduces McCrickerd and Pakkanen's Table 2
  within four combined standard errors on both backends (largest gap 0.05 vol points).
  The numpy and C++ versions agree to 1e-11 on identical inputs.
- Variance swap: flat smile to rounding, SVI against Fukasawa's z-space integral to
  2e-16, a Heston smile against E[int v dt] to 2.2e-7.
- Calibration: same-seed synthetic smiles give back H, eta and rho to 5e-7 on both
  backends (2.4 s numpy, 0.3 s C++). Against 400k-path smiles a 20k-path fit gave
  H = 0.1008, eta = 1.498, rho = -0.7995 for 0.1, 1.5, -0.8.
- Rough Bergomi tests pass on three other seed sets. 432 Python tests, 41 C++ tests.

Speed, best of 3, 50k paths x 256 steps: numpy 830 ms, C++ 887 ms on one thread with
a dot product per date, 332 ms after interleaving 8 paths, 44.3 ms on 16 threads. The
interleaved output equals the scalar output bit for bit (5002 antithetic paths, last
group of 5). The mixed estimator over 200k paths and 20 strikes: 348 ms numpy, 33 ms C++.

Estimator comparison (2,000 paths, 200 repeats, T = 0.25): runtime times squared vol
error falls 8.8x at rho = -0.9 and 41x at rho = 0 against plain payoffs. The paper
reports 13x and 34x.

SPY, 2026-10-27 19:08 UTC, 7 expiries from 7 to 94 days: H = 0.178, eta = 2.95,
rho = -0.647 in 6.7 s. Inside 5 to 95 delta rough Bergomi and Heston are both within
0.3 to 0.7 vol points. On the puts beyond 5 delta rough Bergomi is off by 0.7 to 2.8 and
Heston by 2.0 to 7.3. ATM skew slopes in log T: market -0.36, rough Bergomi -0.41,
Heston -0.43; both models overshoot the 7 to 17 day skew (by 12 to 21% and 21 to 24%).

Design notes and things that went wrong:

- The first benchmark never ran: a leftover `cat >` in the shell command sat waiting on
  stdin while I waited on the benchmark. Twenty minutes lost to a missing file.
- The scalar Volterra loop lost to numpy's FFT on one thread at 256 steps. The fix was
  layout, not math: [step][path] storage with 8 lanes turns the inner loop into
  independent adds across paths. Summation order per path is unchanged, so no
  `-ffast-math` and no change in output. Lane groups never cross a block of 1024 paths,
  which a static_assert pins down.
- `stderr` is a macro on MinGW and glibc, so a parameter named that breaks the build.
  It is `se` now.
- My first variance-of-Q test failed. The kernel was fine: for s = t I had used the
  scheme variance, which already contains the convolution sum, and then added the sum
  again.
- The discretized model is still conditionally lognormal because V is frozen over each
  step, so the mixed estimator is exact for the same grid the plain estimator uses. That
  is why the two can be compared path for path rather than only in the limit.
- At the deep put (k = -0.3) with rho = -0.9 the mixed estimator only cuts the standard
  error to 0.62 to 0.71 of plain payoffs depending on the seed; nearer the money it is
  0.45 to 0.56. The test asserts improvement everywhere and the stronger bound only
  from k = -0.1 up, instead of a seed that happens to pass.
- `total_variance` first multiplied the put price by e^(-k) and overflowed on the
  infinite range. It now forms N(-d2) - exp(log N(-d1) - k) directly. Heston smiles are
  a poor reference far out (COS vols turn into noise past |k| = 1 at short maturities),
  so that test truncates at |k| = 3 and fills unusable vols with 0.1%.
- The skew panel started with eSSVI as the market. eSSVI is a global fit and its short
  end is off by about a vol point, so the panel now fits a quadratic to the 25 to 75
  delta quotes and measures the models the same way at the same strikes. With eSSVI the
  models looked like they undershot the skew; measured consistently they overshoot it.
- I first credited the "too steep at a week, decays too fast" finding to the wrong paper.
  It is Abi Jaber, Illand and Li (2024).

Next: vega, vanna and volga hedging, then gamma scalping on historical data. A two-factor
Bergomi model would be the natural comparison for the skew overshoot above.

## 2026-10-29: Vega, vanna and volga hedging

Hedging with options instead of stock alone. Heston gets Greeks on whole arrays of states,
the QE simulator returns full paths, a vanna-volga module rebuilds smiles from three quotes,
and a hedging study runs six strategies for a short put under SPY-calibrated Heston.

Built:

- `Heston.cd` returns C(u, tau) and D(u, tau) separately; `cf` is exp(C + D v0) on top.
- `heston.state_greeks`: price, dP/dF and dP/dv for arrays of (F, v) at one strike and
  maturity, one COS interval for all states. The delta uses the chi coefficients alone
  (the derivative of the put payoff is -e^z on the exercise region), and dP/dv multiplies
  each term by D(u).
- `heston_mc.paths`: the whole (S, v) path. `terminal` and `paths` share one step generator,
  so the same seed gives the same paths in both.
- `vannavolga.py`: the Lagrange weights, the vanna-volga price and implied vol, Castagna and
  Mercurio's first and second order vols, and `hedge_ratios`, a batched 3 x 3 solve that
  matches vega, vanna and volga with any three options.
- `vegahedge.py`: `Option`, `book` (Heston marks and implied vols on every path and date),
  `thin` (every k-th date, so one fine book serves every rebalancing frequency) and `pnl`
  for `bs_delta`, `heston_delta`, `mv_delta`, `bs_vega`, `heston_vega` and `vanna_volga`.
- `examples/spy_vannavolga.py` and `examples/vega_hedging.py`, with charts.

Checks (all measured today):

- `state_greeks` agrees with the adaptive single-state pricer to 2e-6 at 1 day, 0.1 and 1
  year for calls and puts, on the SPY parameters and Fang and Oosterlee's, with variances
  from 0.005 to 0.35 and forwards from 70 to 140. Delta and dP/dv match central differences
  of that pricer. Parity holds to 1e-12.
- `paths` ends exactly where `terminal` does on the same seed, S stays a martingale and
  E[v_t] follows theta + (v0 - theta) e^(-kappa t) within four standard errors.
- Vanna-volga: pillars repriced to 1e-12 by the exact method and both approximations, a
  flat smile gives Black-Scholes, the closed-form weights equal the 3 x 3 solve to 1e-11,
  and on a Heston smile the second-order vol stays within 0.1 vol points of the exact one
  between the pillars while the first-order one is off by up to 4 points outside them.
- Hedging: using the target itself as the hedge gives zero P&L to 1e-9 for all three
  option strategies, every strategy has mean zero within four standard errors, and the
  Heston vega hedge error falls by 0.46 to 0.58 when rebalancing four times as often, over
  eight extra seeds. 473 Python tests.

SPY, 2026-10-29 01:31 UTC (spot 772.31): with pillars at the quotes nearest 25 delta put,
the forward and 25 delta call, vanna-volga fits the quotes between the pillars to 0.01 to
0.04 vol points on the 14, 30, 64 and 121 day expiries, and is 0.32 to 0.76 off between 10
and 90 delta, where SVI is 0.03 to 0.13 off. Beyond the put pillar it turns over.

Hedging study, short 3 month 90 put (worth 0.976), 2,000 paths, daily rebalancing: P&L sd
1.38 with the Black-Scholes delta, 1.66 with the Heston delta, 1.28 with the minimum-variance
delta, 0.55 with a 6 month ATM call on Black-Scholes vega, 0.58 adding vanna and volga
with three 6 month options, and 0.35 with Heston ratios. From 63 to 252 rebalances only the
Heston hedge keeps the 1 / sqrt(N) rate (0.349 to 0.180).

Design notes and things that went wrong:

- `state_greeks` started at N = 256 and was off by 2e-3 on paths whose variance had dropped
  near zero: with xi = 1.48 the density of a low-variance state is sharp, and the interval
  is sized for the largest variance on the date. N = 1024 with L = 10 fixed it. Marking
  costs 70 ms per 1,000 paths per option per date, so the study marks once on the finest
  grid (165 s) and `thin` slices it for the coarser ones; marking each frequency on its own
  would mark 484 dates instead of 253.
- The first vanna-volga run returned NaN. Deep in-the-money puts near expiry have time value
  below the COS accuracy, the implied vol solver returns NaN, and my fallback of sqrt(v) was
  zero on paths where QE had put v at 0, which made vanna 0 / 0. The marks now carry the
  last good implied vol forward on that path, which is what a desk does with a quote it
  cannot invert, and the Greeks there are close to intrinsic anyway.
- I wrote the minimum-variance delta from Cov(dV, dS) / Var(dS) with dS = S sqrt(v) dW1 and
  dv = xi sqrt(v) dW2: the sqrt(v) terms cancel and it is dV/dS + rho xi (dV/dv) / S.
- The first study also hedged with 3 month options. Their vega goes to zero at expiry, the
  ratios exploded and the sd came out at 5e10, so those runs are gone and the README says
  why.
- Vanna-volga hedging did not beat plain vega hedging daily. I expected it to and checked
  the 3 x 3 solve against the Greeks it is meant to match (exact to 1e-12) before believing
  the number. In a one-factor vol model the extra Black-Scholes Greeks do not carry new
  information; they help only when the rebalancing is coarse.

Next: gamma scalping on historical SPY data, then a two-factor Bergomi model against rough
Bergomi on the short end. Vanna-volga hedging under a model with its own smile dynamics
(SABR, where vanna and volga are the natural risks) would be the fairer test of that method.

## 2026-11-03: Gamma scalping on SPX since 1990

Delta hedging on real prices instead of simulated ones: a one month ATM straddle bought on
every SPX close from 1990 to 2026, hedged on the closes, with the variance risk premium,
the choice of hedge vol and the rebalancing rule measured on 9,252 straddles.

Built:

- `history.py`: CBOE's daily index history (`fetch_history`, cached for 12 hours under
  `data/cboe/history`), a parser that sorts, drops empty, zero and duplicate rows, and
  `align` for several series on their common dates. SPX goes back to 1975, VIX to 1990,
  and they share 9,273 closes. The largest gap is the 2001-09-11 closure.
- `scalp.py`: `windows` (one column of 22 closes per entry date, as a strided view),
  `straddle` (value, delta, gamma and vega with r = q = 0), `ww_band` and `scalp`, which
  hedges every column at once. It takes a constant, per-entry or per-date hedge vol, a
  calendar step, a fixed band, a Whalley-Wilmott band and a proportional cost, and returns
  the P&L, the gamma-formula P&L, premium, entry vega, cost and trade count.
- `examples/gamma_scalping.py` and `docs/img/gamma_scalping.png`.

Checks:

- With no costs `scalp` equals the existing `hedging.hedge` run on a call and a put to
  1e-10, for P&L and the gamma formula.
- On GBM: priced at the true vol the mean P&L is zero within four standard errors, priced
  0.2 under a 0.3 world it is V(0.3) - V(0.2), and over a year the realized-vol hedge has
  0.34 of the implied-vol hedge's sd (the test asks for below 0.45).
- A flat path loses exactly the premium, hedging once is the static hedge, a band of 1
  never trades, one trade costs lambda |delta| S, a free Whalley-Wilmott band is daily
  hedging, and with costs it trades less than half as often.
- On the real data the 30 day variance swap from the 2026-10-28 SPY SVI fits came out at
  16.90 against a VIX close of 16.91, which is the check that the variance swap code and
  VIX measure the same thing. 492 Python tests.

Results (all from today's run): VIX 19.43 on average against 15.33 realized, above it on
85.9% of entries. Priced at VIX the hedged straddle lost 4.17 vol points a month; priced
at the 0.788 ATM / variance swap ratio measured on SPY it is flat (0.00, break-even 0.798
VIX). Daily P&L tracks the gamma formula with correlation 0.971. At 2 bp per unit traded
the Whalley-Wilmott band tracks daily hedging 9 to 14% better than a fixed band at the
same cost, and calendar hedging every second day is 3.5 times worse than the 0.05 band.

Design notes and things that went wrong:

- I first priced everything at VIX and got a 4 vol point loss a month, which looked like a
  huge straddle premium. VIX is a variance swap rate and carries the put skew, so I measured
  ATM against the variance swap on the cached SPY surface. The 0.788 ratio is one day's
  number applied to 36 years; the README says so.
- My first test claimed hedging at the realized vol is quieter than hedging at implied over
  21 days. On GBM it is only 0.78 of the sd at 21 days, because daily rebalancing noise
  dominates a one month option; the gap opens with maturity (0.58 at 63 days, 0.34 at 252),
  so the test runs a year.
- On SPX the realized-vol hedge is noisier across entries (6.14 against 4.94), the
  opposite of GBM. It locks in V(sigma_r) - V(sigma_i), linear in the vol surprise, while
  the implied-vol hedge earns gamma-weighted variance and gamma fades on trending paths.
  The difference correlates 0.60 with the vol surprise and 0.38 with the size of the move.
- Whalley-Wilmott's gamma is absolute risk aversion, so a fixed value meant a band 2.8
  times wider in 1990 (SPX at 350) than today. The study passes g / S0 per straddle.
- The straddle value is 2C - S + K by parity (r = q = 0), one Black-Scholes call instead
  of two.

Next: two-factor Bergomi against rough Bergomi on the SPY short end, where both
overshot the 7 to 17 day ATM skew, then vanna-volga hedging under SABR.

## 2026-11-06: One-factor, two-factor and path-dependent Bergomi on SPY

Both models on the SPY short end overshot the 7 to 17 day ATM skew, so today I put three
non-rough Bergomi kernels from Abi Jaber and Li (2024) next to rough Bergomi on the same
2026-10-27 quotes, and then fit everything again out to two years.

Built:

- `bergomi.py`: kernels `OneFactor` (eta eps^(H - 1/2) e^(-(1/2 - H) t / eps)),
  `TwoFactor` (two of those on the same Brownian motion, H_l = 0.45 fixed) and
  `PathDependent` (eta (t + eps)^(H - 1/2)), eps one week by default. `grid` builds the
  joint covariance of the Brownian increments and X on the time grid and factors it;
  `terminal` and `smile` simulate and price with the mixed estimator; `atm_skew` is the
  first-order skew expansion; `calibrate` fits the kernel's free parameters and rho with
  xi held fixed, for any of the three kernels.
- `rbergomi.quotes` and `rbergomi.to_smile`, pulled out of `calibrate` and `smile` so both
  modules use them.
- `examples/spy_bergomi.py` (7 expiries, 7 to 94 days, four models) and
  `examples/spy_bergomi_term.py` (10 expiries, 7 to 780 days, three models), both taking
  an optional snapshot path so they can be rerun on the cached 2026-10-27 chain.

Checks:

- Grid covariance against closed forms: one and two exponentials to 1e-13, the
  path-dependent variance and Cov(X_t, W_t) to 1e-12. The factor reproduces the covariance
  to 1e-13 and the residual matrix has no eigenvalue below -1e-13.
- E[S_T], E[S1_T] and E[int V dt] within four standard errors on a stepped xi curve for
  all three kernels. eta = 0 gives a flat smile at the grid variance with zero standard
  error.
- The one-factor smile against an exact Ornstein-Uhlenbeck recursion written in the test
  (2 x 2 Cholesky per step, independent of the grid code): within four combined standard
  errors at four strikes. z-scores on four other seed pairs were all under 1.6.
- `atm_skew` reproduces the rough Bergomi power law to 1e-6 and the one-factor limit
  rho eta eps^(H - 1/2) / 4 to 1e-5. Simulated skews at eta / 10 match it within 0.4% on
  six seeds for all three kernels after the 1 - 1/n grid factor.
- Calibration recovers every kernel's parameters to 1e-3 on same-seed synthetic smiles.
  511 Python tests.

Results (2026-10-27 19:08 UTC SPY quotes, 40k paths):

| fit | model | parameters | time |
|---|---|---|---|
| 7 to 94 days | rough | H 0.178, eta 2.95, rho -0.647 | 8 s |
| 7 to 94 days | one-factor | eta 3.77, H 0.251, rho -0.620 | 65 s |
| 7 to 94 days | two-factor | collapses to the one-factor fit, eta_l 1.6e-9 | 196 s |
| 7 to 94 days | path-dependent | eta 0.620, H -0.261, rho -0.616 | 125 s |
| 7 to 780 days | rough | H 0.087, eta 2.40, rho -0.815 | 34 s |
| 7 to 780 days | one-factor | eta 4.49, H 0.383, rho -0.695 | 175 s |
| 7 to 780 days | two-factor | eta 0.620, H -0.091, eta_l 2.86, rho -0.685 | 335 s |

On the short end the one-factor model has the lowest 5 to 95 delta RMSE on 6 of 7
expiries and misses the 7 to 17 day skew by 3.2% on average, against 16.0% for rough
Bergomi. Out to two years the two-factor model averages 0.33 vol points against 0.50 and
0.53, and is best on 8 of 10 expiries. Rough Bergomi fits the skew past six months best
(1.4%) and the skew under a month worst (30.9%). All models overshoot the 30 to 180 day
skew.

Design notes and things that went wrong:

- I wanted one simulator for every bounded kernel, so it is the exact Gaussian one: put
  the dW block first and the covariance factors into a diagonal part, a loading B / dt
  and a residual R. With a uniform grid everything depends on lags, so one 8-node
  Gauss-Legendre matrix product per step gives every integral and the covariance is a
  cumulative sum down the diagonals. Rough Bergomi stays on the hybrid scheme because its
  kernel is singular at 0 and Gauss-Legendre would miss the spike.
- R^(1/2) is the symmetric square root. An eigenvector matrix can flip signs between two
  nearby parameter values, which on common random numbers would make the residuals jump
  and break the finite-difference Jacobian.
- My skew test first failed by 1.4 to 1.6% at small eta for every kernel. It was the grid,
  not the kernels: V is frozen at the left end of each step, so the step where the spot
  and the variance move together is lost, and with a nearly flat kernel the discrete double
  sum is T^2 / 2 (1 - 1/n). With that factor the error drops to 0.4%.
- The two-factor model collapsed to the one-factor one on 7 to 94 days. That is the
  honest answer for three months of data, and it is why the second fit goes to two years.
- On the long fit the one-factor model's mean reversion stretches to 60 days to hold up
  the long skew, and its skew below a month goes flat, the finite T -> 0 limit of an
  exponential kernel.
- The README credited the rough-versus-Markovian paper to Abi Jaber, Illand and Li. The
  authors are Eduardo Abi Jaber and Shaun Li; Illand is thanked in it. Fixed.
- A first scratch calibration priced with the numpy mixed estimator and was still running
  after half an hour while the test suite ran next to it. The examples use the C++ mixed
  estimator (11 ms against 66 ms for 30 strikes on 40k paths).

Next: free H_l in the two-factor model and look at the 30 to 180 day skew overshoot, then
vanna-volga hedging under SABR.

## 2026-11-07: Barrier and Asian options

Built:

- `barrier.price`: Reiner and Rubinstein's closed form for all eight single barriers with
  a rebate, in Haug's notation. The 16 cases (barrier type, call or put, K above or below
  H) are one table of signs on four terms instead of nested branches.
- `barrier.discrete`: Broadie, Glasserman and Kou's shift of the barrier by
  exp(+-0.5826 sigma sqrt(dt)), with the constant computed as -zeta(1/2) / sqrt(2 pi).
- `barrier.pde`: Crank-Nicolson for knock-outs, continuous (Dirichlet at the barrier) or
  discrete (reset to the rebate past the barrier on each date, Rannacher restarted after
  each reset).
- `barrier.mc`: Monte Carlo with grid monitoring or Brownian bridge crossing
  probabilities, antithetics and a vanilla control variate, on numpy or a new C++ kernel
  (`vl_barrier_paths`, ABI 3).
- `asian.py`: the geometric closed form (moved out of `mc.py`, now also continuous),
  exact first two moments of the arithmetic average, the Levy and Turnbull-Wakeman
  lognormal approximation, and Vecer's one-dimensional PDE for continuous and discrete
  averages with delta and gamma.

Checks:

- All 36 entries of Haug's barrier table (sigma 25%) and NAG's documented down-and-in put
  (7.7988, fetched from NAG's example results) to four decimals. In plus out equals the
  vanilla to 1e-12.
- Continuous PDE against the closed form within 2e-3 for four knock-outs with and
  without rebate. Discrete PDE against grid-monitored Monte Carlo within four standard
  errors. PDE delta and gamma against bumped closed-form prices.
- Bridge Monte Carlo against the closed form on 8 steps, six barrier types, both
  backends. On 4M paths at 8 and 64 steps the z-scores were -0.9, 1.0, -1.7 and 0.2. The
  C++ test compares the survival rate of 4-step paths with the first passage formula.
- Vecer against Linetsky's seven spectral-expansion prices: under 1e-6 on 1600 x 800.
  Discrete Vecer against Kemna-Vorst controlled Monte Carlo at 12 and 52 fixings, delta
  against the pathwise Monte Carlo delta, one fixing against Black-Scholes price, delta
  and gamma.
- Continuous moments against the n = 100k discrete ones, including r = q and
  r - q + sigma^2 = 0, where the closed form would divide by zero.
- 612 Python tests (101 new) and 46 C++ tests (5 new).

Benchmarks (100k paths x 252 steps, bridge on): numpy 502 ms, C++ 135 ms on one thread,
15.6 ms on 16. The C++ kernel was 217 ms before skipping exp(-a) when a > 40.

Design notes and things that went wrong:

- The discrete-monitoring PDE first converged at first order (7.470, 7.501, 7.519 on 500,
  1000, 2000 nodes, limit 7.5373) because the barrier sat on a node and the reset rule
  S <= H knocked out a whole cell around it. Moving the barrier halfway between two nodes
  fixed it (7.546, 7.539, 7.538).
- BGK is excellent when the payoff is zero at the barrier (down-and-out call with K above
  H: 3e-6 relative on 125 dates) and noticeably worse when it is in the money there
  (up-and-out call 1.3%, down-and-out put 2.0%). My first test demanded 5e-3 absolute
  everywhere and failed on the up-and-out call. The test now asks for 3% and at least a
  tenfold improvement on the continuous price.
- The bridge Monte Carlo multiplies survival probabilities instead of drawing a uniform
  per step. It is the same estimator conditioned on the path, so it has less variance,
  and it makes the C++ test "bridge never survives more than the grid" a path-by-path
  check.
- Rebates in the Monte Carlo are paid at the end of the step where the barrier is hit.
  That is exact for discrete monitoring and off by O(dt) for the bridge, so the
  unbiasedness tests use zero rebates.
- Vecer's grid width: z minus phi is roughly lognormal, so the bottom of the grid goes
  e^{n_sd sigma sqrt(T)} times the strike term below phi. n_sd = 6 put most nodes in
  empty space for sigma = 0.5, T = 2 and the 800-node price was worse than the 400-node
  one. n_sd = 4 is the default.

Next: two-factor Bergomi with H_l and eps free on the 30 to 180 day skew, vanna-volga
hedging under SABR, and double barriers (Kunitomo-Ikeda series) with a barrier
vanna-volga adjustment on SPY smiles.

## 2026-11-07: Double barriers and vanna-volga on SPY barriers

Built:

- `double_barrier.py`: Kunitomo-Ikeda image series for double knock-out and knock-in
  calls and puts, flat or exponentially curved barriers, and the double no-touch. Every
  contract is an asset leg minus K times a cash leg over a strike window inside the band.
  A second, independent solution from the sine eigenfunction expansion of the killed
  process (flat barriers). `bgk` shifts both barriers for discrete monitoring.
- `double_barrier.pde`: Crank-Nicolson between two barriers, continuous or discrete
  monitoring, Rannacher restarts after each fixing, a cubic through four nodes for price,
  delta and gamma, and a constant or local volatility sigma(S, t).
- `localvol.spot_vol`: Dupire local vol in spot terms from any w(k, T).
- `vannavolga.exposure` and `vannavolga.exotic`: bumped vega, vanna and volga of any
  pricer f(S, sigma), hedged with three vanillas, with an optional survival weight.
- `examples/spy_barriers.py` and `docs/img/spy_barriers.png`: double no-touch and up-and-out
  call on the 27-day SPY expiry under Black-Scholes, vanna-volga, survival-weighted
  vanna-volga, eSSVI local vol and one-expiry Heston.

Checks:

- MathWorks' documented double knock-out calls, 1.1073 flat and 1.4548 curved, match to
  four decimals.
- Image series against the eigenfunction series within 1e-8 on four cases from 18 days
  to two years, calls, puts and double no-touches.
- U = 1e6 gives the single down-and-out closed form to 1e-12, L = 1e-4 the up-and-out to
  1e-10. 200 random contracts: double knock-out below both singles, and the singles
  minus the double below the vanilla.
- Continuous PDE within 2e-6 relative of the series on 800 x 800 and second order (error
  ratio about 4 per doubling). PDE delta and gamma against the bumped series. Discrete
  PDE with 12 fixings within 1.2 standard errors of a 400k-path grid Monte Carlo. The
  discrete-to-continuous gap halves when fixings go up 4x (0.357, 0.191, 0.099 at 16,
  64 and 256), the sqrt(dt) law behind the BGK shift.
- Local vol PDE with far barriers reprices the SSVI test surface's puts within 5.4e-4
  relative at three strikes. A constant callable vol gives the float result to 1e-13.
- Exotic vanna-volga on a vanilla equals Castagna-Mercurio's closed form to 1e-7 (finite
  difference noise; with the exact Greeks it agrees to 1e-14). Flat smile and zero
  survival give Black-Scholes, far barriers give the vanilla adjustment.
- 659 Python tests (47 new), ruff clean.

SPY, 2026-11-07, spot 735.29, 27 days, 19 daily fixings: the 5% up-and-out ATM call is
3.31 at the ATM vol, 4.81 with vanna-volga, 8.65 under local vol and 8.83 under Heston.
At 10% vanna-volga gives 20.00, above the 17.98 vanilla. The 12% double no-touch is
0.956 under Black-Scholes and vanna-volga and 0.897 to 0.908 under the smile models.

Design notes and things that went wrong:

- The image weights (U/L)^{n mu1} overflow when sigma is small (mu1 = 81 at sigma 5%,
  b = 10%) while N(d1) - N(d2) underflows. Each term is computed as one exp of a log
  weight plus log(N(a) - N(b)), with the difference taken in whichever tail keeps
  precision.
- BGK on both barriers is 1.5% off the discrete PDE on the MathWorks call with 50
  fixings, five Monte Carlo standard errors. The payoff is large at the upper barrier,
  which is where BGK was already weak for single barriers.
- The first study run probed the local vol at t = 0 to size the grid and got NaN
  (Dupire needs w at T - dT). The grid is now sized with the vol at expiry.
- Fitting eSSVI to every expiry took 177 s. The study only needs the short end, so it
  fits expiries under six months (34 s). Neither fit gets this expiry's put wing: 1.6 vol
  points rich at the 25 delta put, even fitted on expiries under 0.2 years only. That is
  stated next to the results.
- Heston paths for 400k paths x 76 steps would hold two arrays of about 250 MB, so the study runs
  16 chunks of 25k with separate seeds and keeps running sums.
- I first suspected the Heston up-and-out price (8.8 against 3.3 at the ATM vol). The
  same paths reprice the ATM vanilla within 1.2 standard errors of the characteristic
  function, 78% of paths survive the 5% barrier, and local vol, built from a different
  surface, lands within 2%.

Next: the 30 to 180 day skew with two-factor Bergomi (H_l and eps free), vanna-volga
hedging under SABR, and a variance-reduction comparison across the Monte Carlo pricers.

## 2026-11-07: Fast American pricing and risk-neutral moments

Built:

- `alo.solve`: the Andersen-Lake-Offengenden fixed point for the put exercise boundary of a
  unit-strike put, both systems (FP-A from value matching, FP-B from smooth pasting), on
  Chebyshev nodes in sqrt(tau) with H = ln(B/X)^2 interpolated, X = min(1, r/q).
- `alo.Boundary`: the boundary as a callable of tau, plus the premium integral and the put
  value at any spot. `alo.price` prices a whole strike strip off one boundary, calls by
  put-call symmetry, European when r <= 0 (puts) or q <= 0 (calls), and refuses the
  q < r < 0 double-boundary case.
- `alo.exercise_boundary` in spot units and `alo.perpetual` (the T = infinity boundary).
- `fourier.cumulants`: cumulants of any characteristic function from Cauchy's integral of
  ln E[exp(z x)] on a circle (64 points, radius 0.25).
- `rnd`: Breeden-Litzenberger densities from a smile or from listed calls, and the first
  four moments of ln(S_T/F) from the Carr-Madan spanning formula on any strike grid.
- `examples/american_alo.py` and `docs/img/american_alo.png`: boundaries for four dividend
  yields and an error-against-cost comparison with the Leisen-Reimer tree on 394 random
  puts. `examples/spy_density.py` and `docs/img/spy_density.png`: the 27-day SPY density and
  the skewness and kurtosis term structures.

Checks:

- Andersen's published premium 0.10695270275 (S = K = 100, r = q = 5%, sigma = 0.25,
  T = 1) is matched to 11 digits with n = 32 and to 2.8e-10 at the defaults.
- Seven puts and calls on five strikes each agree with a 10,001-step Leisen-Reimer tree
  within 2.5e-4 (2.5e-5 relative on the deep in-the-money prices), and the tree is closer
  to ALO at 10,001 steps than at 2,501 on every one of the 35 prices. Hull's put gives 4.284216.
- Value matching at the boundary node to 1e-12, one-sided delta -1 within 2e-4,
  B(0) = X, boundary decreasing in tau and above the perpetual boundary, a 200-year
  boundary within 0.2% of the perpetual one, FP-A and FP-B prices within 1e-11.
- American prices above both the European price and intrinsic value, convex in strike and
  increasing in vol on a 101-strike grid, for calls and puts.
- Spanned moments of a flat smile give mean -w/2, variance w, skewness 0 and kurtosis 3
  within 2e-6. On a six-month Heston smile priced by COS they match the cumulants of the
  characteristic function (skewness -1.74 to 1e-4, kurtosis 8.35 to 1e-3).
- `rnd.density` against SVI's closed-form density within 5e-5, a flat smile against the
  Gaussian in log strike, and `rnd.from_calls` against the lognormal density.
- 697 Python tests (38 new), ruff clean.

Benchmarks, numpy on this machine, 394 random puts, RMSE against a converged ALO price:
ALO with n = 12 and 12 iterations reaches 4.9e-7 at 1.4 ms per option; the Leisen-Reimer
tree reaches 8.1e-4 at 2.8 ms (1001 steps) and 7.9e-5 at 583 ms (10,001 steps).

SPY, 2026-11-07: the quoted-strike skewness jumps between -0.81 on a weekly whose puts stop
at k = -0.07 and -4.85 on a monthly whose puts reach k = -1.36. SVI over the same quoted
range reproduces those numbers, so the sawtooth is truncation. Out to 8 ATM standard
deviations the skewness sits between -3.4 and -2.5 beyond two weeks.

Design notes and things that went wrong:

- The first boundary integrals used Gauss-Legendre after the paper's z = sqrt(tau - u)
  substitution. The price converged algebraically in the number of quadrature nodes and
  not at all in the number of Chebyshev nodes: B(u) behaves like X(1 - c sqrt(u ln u))
  at u = 0, which the substitution does not touch. Tanh-sinh on u fixed it (1e-10 at
  n = 16, h = 0.25). The pricing integral uses the same rule with h = 1/16, converged to
  1e-13.
- FP-B diverged at sigma = 5%, r = 10%, q = 0 (the boundary drifted to 0.66 when the
  perpetual boundary is 0.988). FP-A converged there, so FP-A is the default, as
  Andersen's slides recommend for drift-dominated cases. It needs more iterations (about
  45 to reach a 1e-9 step on the boundary, though the price settles to 1e-9 by 16).
- A Jacobi-Newton step with the derivative taken at frozen B(u) either stalled or made
  no difference; with the integral terms dropped from the derivative it matched the plain
  iteration. Neither earned a place in the code.
- With the defaults the boundary carries about 6e-9 of quadrature error, so the exact
  value matching test runs at h = 1/16. A and B agree on prices to 1e-11 but on B(T) only
  to 6e-9 relative at n = 32; the boundary converges more slowly than the price.
- The skew study first used one cutoff in ATM standard deviations for the "extrapolated"
  numbers and treated them as the answer. Moving the cutoff from 12 to 20 moved the 27-day
  skewness from -3.86 to -4.25, so the README says the far wing decides it.

Next: the variance-reduction comparison across the Monte Carlo pricers, vanna-volga
hedging under SABR, and Longstaff-Schwartz with Andersen-Broadie upper bounds, which can
now be checked against ALO for the American put before moving to Heston.

## 2026-11-08: Longstaff-Schwartz with dual bounds, variance reduction, vanna-volga under SABR

Built:

- `lsm`: Longstaff-Schwartz for Bermudan options under GBM (`lsm.GBM`) and Heston
  (`lsm.HestonQE`, Andersen's QE step with the martingale correction). `fit` regresses
  in-the-money cash flows on 1, m, m^2, m^3 (plus v, v^2, m v under Heston), `lower` runs
  the rule on fresh paths, `gap` is Andersen and Broadie's primal-dual estimator with nested
  simulation, and `price` returns both as `Bounds` with a 95% interval. Inner and outer
  paths drop out of the arrays as soon as they exercise.
- The stopped discounted European price as a control variate (Rasmussen 2005) in both the
  lower bound and the nested continuation estimates. Under Heston it is a per-path COS sum:
  `fourier.put_coefficients` was split out of `fourier.cos` so the payoff coefficients can
  be built for a vector of forwards, and paths are grouped into factor-of-two bands of v,
  each with its own truncation interval.
- `qmc`: a Brownian bridge for any fixing grid (`bridge_plan` bisects breadth first),
  scrambled Sobol normals, and a randomized QMC arithmetic Asian with an optional geometric
  control and the error taken from independent scrambles.
- `sabr.paths`: lognormal SABR with exact alpha and a conditional log-forward step.
  `vegahedge.sabr_book` marks options with Hagan's formula on every path, with SABR delta and
  vega by bumping. `vegahedge.pnl` lost its Heston argument: the strategies are now
  `model_delta` and `model_vega`, and the minimum-variance delta takes `rho_xi`
  (rho xi for Heston, rho nu for SABR, where it is Bartlett's delta).
- `examples/american_lsm.py`, `examples/variance_reduction.py`, `examples/sabr_hedging.py`
  and their charts in `docs/`.

Checks:

- A Bermudan binomial tree (exercise only on the 50 dates) gives 4.4778 for the
  Longstaff-Schwartz put, the 4.478 in their Table 1, and two seeds of the small LSM run
  bracket it. A one-date Bermudan is European with a zero gap, an American call without
  dividends brackets Black-Scholes, and a policy that never exercises early still gives an
  upper bound above the Bermudan price, which is the point of duality.
- Heston American puts against Ikonen and Toivanen's references (cross-checked with the
  table in Haentjens and in 't Hout, arXiv 1309.0110): six of eight 95% intervals contain
  the American price, the other two end 2e-5 and 7e-5 below it, as a 50-date Bermudan
  should.
- Per-path Heston European values against `Heston.price` to 1e-8, and the banded COS
  against 1024 terms to 1e-6 at tau = 0.005 with mixed variances.
- The bridge and the forward construction reproduce min(s, t) exactly for uniform,
  non-uniform and non-power-of-two grids. RQMC Asian prices match Vecer's PDE, and the
  reported standard error matches the spread of 60 independent runs.
- The SABR simulator keeps F a martingale and alpha's mean at alpha_0, and prices match
  Hagan within the formula's error for nu = 0.3.
- 735 Python tests (38 new), ruff clean.

Numbers: the stopped European control cuts the LSM lower-bound variance 205x and the
duality gap from 0.197 to 0.011 at 500 x 100 nested paths. With 10 inner paths the plain
gap is 0.154; with the control it is 0.0025 and flattens at 1.4e-3, the policy's real gap.
For the 64-fixing Asian, scrambled Sobol gains 26x in variance with the forward
construction, 719x with the bridge and 22,900x with the bridge and the geometric control.

Design notes and things that went wrong:

- The upper bound only needs continuation values on in-the-money dates, because with
  D_t the accumulated (continuation minus payoff) over earlier exercises, h_t - M_t
  telescopes to L_0 + h_t - L_t + D_t. Writing it that way also made it obvious that the
  per-path gap is never negative: the first exercise date (or expiry) contributes exactly 0.
- The inner control uses coefficient 1 instead of a fitted one. A fitted coefficient
  per outer path would bias each continuation estimate, and the dual bound is only valid
  when the martingale increments have mean zero.
- One COS interval for all paths, sized by the largest v, needed 256 terms for 1.3e-4
  accuracy at tau = 0.005 because low-v paths have very narrow densities. Banding v by
  factors of two fixed it at 128 terms.
- Exercise at t = 0 is not part of the Bermudan here, so the Ikonen-Toivanen S = 8 case
  (worth exactly intrinsic) is left out of the comparison.
- Hagan's formula is not the SABR price: under 400,000 simulated paths it is 0.025 rich on
  the 3 month 90 put and 0.077 rich on the 6 month 90 put. The hedged P&L means are that
  mispricing, not a bug in the hedge (vanna-volga is long the rich put and loses 0.025).
- The SABR self-hedge test with vega ratios hit 0/0 when a deep out-of-the-money mark's
  vega underflows; the test now uses the vanna-volga self-hedge, which stays well posed.

Next: local vol from per-expiry SVI slices for the barrier comparison, Longstaff-Schwartz
for Bermudan swaptions or baskets where the regression basis matters more, the joint
SPX/VIX work starting with CBOE's VIX from the strip, and a C++ kernel for the nested
simulation, which is the slow part of the dual bound.

## 2026-11-08: The VIX family from SPX quotes, VIX futures and options

Built:

- `vix.py`: Cboe's spot volatility index calculation. `term` takes one expiry's strip
  and returns the forward, K0, the selected strikes with their prices and dK, and the
  variance; `constant_maturity` mixes two terms by minutes. `Expiry` knows its
  settlement instant (9:30 New York for SPX, VIX and VIXW, 16:00 for SPXW), `strips`
  turns a Cboe delayed-quotes payload into strips keyed by root and date, and `weekly`,
  `monthly` and `quarterly` are the expiry universes. `vol_index` computes VIX9D, VIX,
  VIX3M, VIX6M or VIX1Y by name, and `total_variance` gives the curve W(T) across expiries.
- `vixopt.py`: CFE settlement prices (cached per day, never caching an empty file),
  Black-76 smiles for VIX options on the parity forward, the replicated E[VIX_T^2] from
  the VIX option strip with a bid and an ask version, the lognormal-equivalent vol of
  vol, and `forward_vix2`, which reads E[VIX_T^2] off the SPX variance curve.
- `examples/vix_term.py` and `docs/img/vix_term.png`.

Checks:

- Cboe's worked example, from the full quote table in Appendix 4 of the methodology:
  minutes, both forwards, K0, the strike ranges, single contributions, both contribution
  sums, both variances and the final 13.927842 all match to the printed digits.
- A flat Black-Scholes strip gives sigma to 2e-4 relative for 12%, 25% and 60% vol, and
  a lognormal VIX strip gives E[X^2] = F^2 exp(sigma^2 T) to 1e-4 and its vol back to 2e-3.
- Strike selection edge cases: an isolated zero bid is skipped, two in a row stop the
  walk, ties in |C - P| take the lowest strike, and a side with nothing left raises.
- The trimmed 6 November SPX strips give VIX = 25.64 with a flat 3.95% rate. VIX option
  parity forwards are within 0.1 of the VX settlements.
- 764 Python tests (29 new), ruff clean.

Numbers on the 6 November 2026 close: VIX9D 27.175 (Cboe 27.18), VIX 25.643 (25.64),
VIX3M 24.604 (24.60), VIX6M 24.705 (24.70), VIX1Y 24.302 (24.30). Parity-implied VIX
futures are within 0.07 of all nine monthly settlements. The VIX option strip prices
sqrt E[VIX_T^2] at 25.1 to 27.5 and the SPX strip at 23.1 to 27.6; through June the
VIX options are higher even at their bids, by 0.3 to 3 points.

Design notes and things that went wrong:

- Subtracting two aware datetimes that share a tzinfo object is wall-clock arithmetic in
  Python, not elapsed time. The first version of `Expiry.minutes` was an hour short
  across the 1 November DST change; a test caught it and the subtraction now goes
  through UTC.
- The first universe for VIX6M and VIX1Y was the VIX one, and both came out about 0.7
  low. The cause was end-of-month SPXW expiries, listed on 3,200 to 9,800 strikes when
  the monthly SPX goes from 800 to 12,000, so the truncated strip loses about a vol point
  of variance. Monthly SPX only reproduces VIX6M and the March quarterly cycle reproduces
  VIX1Y. The VIX6M rule is inferred from the match, not from a Cboe document.
- The same thin strips made W(T) non-monotone, so `forward_vix2` uses the monthly SPX
  curve. It still has noisy long-dated forwards: the July window comes out at 27.58
  because the July and August strips disagree.
- Rates come from the Treasury bill curve already in `rates.py`, not Cboe's bounded cubic
  spline on CMT yields. On this day the difference does not show at two decimals.
- CFE's settlement CSV repeats the monthly price on every weekly VX row, so only the
  monthly contracts are parsed.
- `second_moment_band` swaps bids or asks into the strip chosen from mids. It is a
  bound on the replication cost, not a re-run of strike selection on the other side.

Next: the joint SPX/VIX fit starting from these moments (where Heston, rough Bergomi and
two-factor Bergomi put E[VIX_T^2] and the VIX smile against this day's quotes), the
quintic OU model, Cboe's bounded CMT spline for the rates, and a VIX history rebuilt
from saved SPX snapshots.

## 2026-11-08: VIX under the models, and the quintic OU fitted to SPX and VIX

Built:

- `vixmodel.py`: the law of VIX_T under each model, as nodes and weights (`Law`), with
  futures, calls, puts and Black implied vols. `heston` bins the noncentral chi-square
  v_T into equal-probability cells at their conditional means. `volterra` handles any
  Bergomi kernel through the covariance of the Gaussian forward variance curve on
  Gauss-Legendre nodes across the window, `gaussian` samples it by Gauss-Hermite when the
  rank is one or two and by scrambled Sobol with antithetics otherwise, and `quintic` does
  the polynomial-in-X_T VIX of the quintic OU. `law` dispatches on the model type.
- `quintic.py`: the quintic OU model (Abi Jaber, Illand and Li 2022), its normalizer
  E[p(X_t)^2] by an exact eight-node Gauss-Hermite rule, and SPX Monte Carlo on one time
  grid for all maturities: exact OU steps drawn jointly with dW, antithetic pairs, and the
  mixed estimator from the rough Bergomi module (C++ or numpy).
- `joint.py`: `fit_quintic` fits rho, H, a0, a3, a5 and a factor on each forward
  variance knot under the VIX windows to SPX smiles, VIX smiles and VIX futures at once,
  both smile blocks weighted by their bid-ask spreads. `vix_fit` prices any model's VIX
  future and smile on market strikes.
- `ForwardVariance.scaled`, `examples/spx_vix_joint.py` and `docs/img/spx_vix_joint.png`.

Checks:

- Heston: E[VIX^2] exact to 1e-12, futures and three calls against direct integration
  over the noncentral chi-square density to 2e-6 and 3e-6. Its VIX smile slopes down.
- Volterra covariances against the exponential closed forms (1e-10) and the rough
  diagonal eta^2((a+T)^{2H} - a^{2H}) (1e-8). The one-factor law against 400,000 exact
  OU draws with the window integrated on 4,001 points. With a 1e-9 window and H = 0.4
  the rough VIX smile is flat at the lognormal value 0.5 eta T^H / sqrt(T).
- E[VIX^2] equals the forward variance over the window for one-factor, two-factor and
  quintic to 1e-10 and rough Bergomi to 1e-3, with the stepped curve jumping inside it.
- The quintic VIX^2 against the paper's binomial-moment expansion to 1e-10.
- Quintic SPX: the variance formula against the squared kernel integral, the normalizer
  against quadrature, a constant polynomial is Black-Scholes, spot and quadratic variation
  are unbiased, the mixed and base estimators agree and the mixed one has smaller errors.
- Joint fit: on common random numbers it recovers rho, H and the a's to 1e-3, and the
  curve factors with a second SPX and VIX slice.
- 798 Python tests (34 new), ruff clean.

Results on the 6 November close are in the README table. Short version: Heston, rough
Bergomi and two-factor Bergomi fitted to SPX alone are within 0.5 vol points on SPX past
two weeks, then miss VIX smiles by 22 to 91 points and VIX futures by 0.6 to 4.1. The
quintic fitted to both gets VIX smiles to 4 to 8 points and futures to 0.6, and misses
SPX by about 2.7 points, mostly a level shift at the money. It took 79 seconds.

Design notes and things that went wrong:

- The first quintic simulator stored `qv.ravel()` in each maturity's result, which is a
  view, so every earlier maturity silently ended up with the last one's quadratic
  variation. The joint fits it produced were 3 to 17 points off on SPX. A test that every
  maturity keeps its own paths now pins it, and the array is copied.
- numpy's `hermegauss(400)` overflows its weights; scipy's `roots_hermitenorm` does not.
- A 64 x 64 Gauss-Hermite grid put visible wiggles in the two-factor VIX smile, because
  a call payoff has a kink and the error falls like 1/n with the node spacing near it.
  256 per dimension cuts the second difference of the smile from 5e-3 to 1.5e-3.
- My first lognormal-limit test used H = 0.1 and failed by 3%. It was the test: a^{2H}
  at a = 1e-7 is still 0.04 when H = 0.1.
- The first VIX residuals were raw vol differences, and since VIX vols are near 100% to
  250% that block dominated; rho went to -0.999. Spread weights for both markets fixed it.
- Freeing eps next to the a's is not identifiable. Scaling X by c is the same as scaling
  a_k by c^{-k}, so only (1/2 - H)/eps matters; a synthetic fit hit zero cost with the
  wrong eps. The option was dropped and a test shows the two parameterizations agree.
- The first free curve included a knot that only the last half-day of the 105-day SPX
  slice touched, and its factor ran to the bound e. Only knots under VIX windows move now.

Next: SPX pricing for the quintic by Fourier (the polynomial-Volterra Riccati route), the
quintic simulator in the C++ core, a smooth spline forward variance curve, and the same
joint fit on several dates to see whether the SPX level miss persists.

## 2026-11-08: Jump models, rough Heston and lifted Heston on the SPY short end

Built:

- `fourier.cos_price`: COS with the interval taken from cumulants read off a contour FFT of
  ln E[e^(zX)], so any characteristic function prices without hand-written cumulants.
  `cos_converged` is the doubling loop that `Heston.price` had inline.
- `calib.py`: `model_vols` (moved out of `heston.py`) and `fit`, the spread-weighted
  least squares between two deltas, which now serves Heston, Bates, Kou and rough Heston.
- `levy.py`: Merton, Kou, variance gamma and CGMY written as Levy exponents with one shared
  martingale correction, and Bates as Heston times the Merton jump factor.
- `rough_heston.py`: the fractional Riccati equation by Adams weights with an implicit
  corrector solved as a quadratic, Mittag-Leffler means, Abi Jaber's lifted Heston (ETD2RK
  for the stiff factors) and its implicit Euler simulator.
- `examples/spy_jumps.py` and `docs/img/spy_jumps.png`: Heston, Bates, Kou and rough Heston
  fitted to eight SPY expiries from 9 to 104 days, plus the ATM skew term structure.

Checks:

- CGMY at Y = 0.5, 1.5, 1.98 and variance gamma at T = 0.1 and 1 against Fang and
  Oosterlee's published prices to 1e-8. Merton against the Poisson series to 1e-10, Kou
  against 400,000 exact paths, Merton and Kou cumulants against closed forms, Bates against
  Heston and Merton in the two limits, Lewis against COS for every model.
- Rough Heston at H = 1/2 against Heston with order-two convergence (error ratios 4.0),
  the mean integrated variance against the Mittag-Leffler formula, convergence in steps,
  parity, and the short-maturity skew against rho nu / (2 sqrt v0) T^(H-1/2) / Gamma(H+5/2)
  (ratio 0.994 at T = 1e-6). The explicit Adams predictor returns NaN from u = 150 on
  with 200 steps; a test pins that the implicit step stays finite there.
- Lifted Heston: one factor at speed zero is Heston, the kernel error falls with n, prices
  approach rough Heston as n grows, and the simulator approaches the Fourier price as the
  step shrinks.
- 844 Python tests (46 new), ruff clean.

SPY results (6 November close) are in the README. Bates fits best on seven of eight
expiries and matches the market's ATM skew at 9 days (1.535 against 1.542) with rare big
jumps, 0.21 a year at a mean log size of -0.26. Heston and rough Heston are 0.3 too steep
through 20 days; rough Heston picked H = 0.32 and barely beats Heston, because with a flat
theta it spends itself on the ATM term structure. Kou cannot carry the ATM term structure
at all.

Design notes and things that went wrong:

- The first rough Heston solver was the textbook explicit predictor-corrector. At
  H = 1/2 it matched Heston, so it looked fine, but the prices moved by 1e-3 between 160
  and 320 COS terms and went NaN at 640. The explicit step is unstable once
  dt^alpha nu |u| is order one, and dt^alpha shrinks slowly for alpha = 0.6. Making only
  the corrector implicit turns each step into a quadratic with a closed-form root and
  removes the problem; the predictor is not needed at all.
- The quadratic has two roots. The stable form 2 a0 / (q - a1) gives the one near the
  history term while the step is small, but the code keeps whichever root is closer to
  the previous h, so the branch never jumps.
- I first tested H = 1/2 convergence with each model's own COS interval, and the ratio
  came out 3.7 instead of 4: the COS error of the two intervals was in the difference. A
  fixed shared interval gives 4.00.
- The lifted simulator has an Euler bias of 0.15 at 50 steps and 0.03 at 400 on an ATM
  call worth 3.3; my first test compared 200 steps against the Fourier price at 4 standard
  errors and failed. The test now checks that the gap shrinks with the step.
- Bates from one start landed on 20 jumps a year of size 1%: a diffusion in disguise
  and a worse fit. Three starts, keep the cheapest.
- The 20-factor lift with the paper's partition is 0.35 to 0.55 vol points off rough
  Heston on this parameter set, more than I expected; the kernel itself is 7% to 15% low
  between 0.01 and 1 year. The table is in the README.
- The Mittag-Leffler series loses everything to cancellation past |z| of about 10. It is
  only used for means at moderate lam T^alpha.

Next: rough Heston with a forward variance curve in place of flat theta (the
El Euch-Rosenbaum theta(t) form) so it can fit the ATM term structure and spend its
parameters on the skew, a least-squares kernel fit for the lift (Bayer and Breneis) to
see how few factors really suffice, Merton and Kou jumps added to rough Heston, and the
same short-end fit across several dates.

## 2026-11-08: Rough Heston on a forward variance curve, and an L2-optimal lift

Built:

- `levy.Jumps`, an independent Merton jump factor on any model with a `cf`, and
  `levy.jump_variance`, the jump part of the log contract, 2 lam (e^(mu + delta^2/2) - 1 - mu).
- `varswap.ForwardVariance.minus`, a constant rate taken off every level.
- `rough_heston.RoughHestonXi`: the El Euch-Rosenbaum characteristic function
  exp(int chi(u, T - s) xi(s) ds) with chi = F(h) + lam h, so the Adams solver is reused as
  is. The integral is a cumulative trapezoid read off at the curve's knots.
- `rough_heston.calibrate_xi`: (lam, nu, rho, H) plus one xi level per expiry, optionally
  with Merton jumps started from the jump-free fit.
- `rough_heston.kernel_error` and `kernel_fit`: the closed-form L2 distance between the
  fractional kernel and a sum of exponentials, and its minimizer (Bayer and Breneis 2023).
  `LiftedHeston.from_rough(m, n, T=...)` uses it.
- `examples/lift_kernel.py`, `examples/spy_rough_xi.py`, `examples/spy_rough_dates.py` and
  two charts.

Checks:

- With xi equal to the flat-theta mean curve the new model matches `RoughHeston` to 8e-6
  at 800 steps (errors fall about 3x per halving, order 1 + alpha). At H = 1/2, lam = 0 and
  a flat curve it is Heston without mean reversion with order-two convergence. Its first
  cumulant equals -int xi / 2 to 1e-9, inside and past the last knot. Parity holds to 1e-9.
  A fit to synthetic smiles recovers nu, rho and H to 2e-3.
- `kernel_error` against adaptive quadrature to 1e-9; the fit is the best of eight random
  starts at three nodes, beats the partition at every n, and its error falls monotonically.
- `Jumps` on Heston equals Bates to 1e-13; `jump_variance` equals -2 kappa_1 / T of the
  Merton process to 1e-10.
- 856 Python tests (12 new), ruff clean.

Results are in the README. Four L2-optimal factors get within 0.12 vol points of rough
Heston at every expiry, where the geometric partition needs 160. On the 6 November SPY
short end, rough Heston on a fitted curve with Merton jumps beats Bates on all eight
expiries (0.05 to 0.39 vol points against 0.11 to 0.79), with H = 0.34 and jumps that are
almost Bates' own.

Over the seven cached SPY sessions (19 October to 6 November) the same ranking holds every
time: mean RMSE 0.09 to 0.16 with jumps, 0.23 to 0.36 for Bates, 0.36 to 0.41 for rough
Heston without jumps. The parameters wander (H from 0.14 to 0.47 with jumps, the mean log
jump at its -0.6 bound on two sessions with 0.04 jumps a year, the jump spread at its 0.01
floor on another), so the surface
identifies the mix of roughness, mean reversion and jumps, not each piece.

Design notes and things that went wrong:

- I first wrote the forward-variance integrand as F(h) against xi, copying the flat-theta
  form. Linearizing at u = 0 showed that gives E[X_T] = -1/2 int E_alpha(-lam r^alpha)
  xi(T - r) dr, which is wrong for lam > 0. The correct integrand is F(h) + lam h, whose
  linear part is exactly -iu/2; the paper's chi agrees.
- Model-free xi from the variance swap strip was the obvious input and the worst result.
  The strip prices the far wings, so a diffusion handed that much variance has to bend
  the smile to bring ATM down, and H ran to its bound of 0.01. Fitting xi per expiry
  fixed it; the fitted curves sit between ATM and the strip.
- The kernel fit's first warm start appended a faster node to the previous optimum and
  stalled at 8 and 10 nodes, where the error did not move. Trying the new node in every
  gap, plus the old nodes re-spread over n points, makes the error fall at every n.
- Relative kernel error depends only on n and H (the kernel is self-similar), so one
  table covers every horizon.
- BFGS on log weights overflows in a few line search steps; the inf is rejected by the
  line search and the warnings are silenced inside the fit only.

Next: a parametric xi so the fit has 7 parameters instead of 12, the Gatheral-Radoicic
rational approximation of h for speed, an L1-optimal kernel against the L2 one, and the
fitted three-factor lift as the pricer inside the calibration.

## 2026-11-09: Adjoint Greeks for the Heston QE simulator

Built:

- `cpp/include/vl/aad.hpp`: a reverse-mode tape. Nodes hold two parent indices and two
  local partials; node 0 is a sink that constants point at, so constant subexpressions
  record nothing. One tape per thread, rewound to a mark after every path.
- `cpp/include/vl/dual.hpp`: forward mode with N tangents.
- `cpp/include/vl/qe.hpp`: the QE step as a template on the number type, with theta passed
  per step and the variance update split from the log-price step. `mc.cpp` uses it; the
  paths are bit-identical to before (checked on all four martingale and antithetic
  combinations).
- `cpp/src/greeks.cpp`: call prices and the gradient in F, v0, kappa, xi, rho and every
  theta bucket, by tape, by duals (8 tangents a sweep) or by central bumps on common random
  numbers, with either the plain pathwise payoff or the conditional (mixed) one. Partial
  sums are kept per 1024-path block and added in order, so results do not depend on the
  thread count. C ABI version 4.
- `heston.HestonTerm`: Heston with piecewise-constant theta, priced by COS through
  C = kappa sum theta_j (J(T - t_j) - J(T - t_(j+1))).
- `heston_mc.greeks`, `examples/aad_greeks.py` and `docs/img/aad_greeks.png`.

Checks:

- Tape gradients of a test function against the analytic gradient to 1e-13; a reused
  variable accumulates; rewinding replays the same gradient; constants leave no nodes.
- One QE step: tape and duals agree to 1e-12, and both match central differences to 1e-6,
  in both branches, with and without the martingale correction.
- Engine: price mode reproduces `heston_qe` payoffs to 1e-12; tape equals duals to 1e-11;
  tape equals bumps where no path switches branch (xi = 0.25); with K = 0, E[S_T] = F gives
  Greeks of 1 and 0 within 4 standard errors; four equal buckets sum to the flat Greek to
  1e-10; one thread and eight threads give identical bits.
- `HestonTerm` against a direct Riccati ODE solve to 1e-9, and against `Heston` for flat
  theta to 1e-12.
- Every Greek of an ATM call with four buckets within 1.5 standard errors of central
  differences of the COS price at a million paths (mixed); the pathwise estimator within
  2.2.
- 64 C++ tests (18 new), 866 Python tests (10 new), ruff clean.

Results (README has the tables and chart): the tape costs about 8 pricings for 6 to 69
inputs, forward mode is cheaper up to about 13 inputs, and bumps reach 102 pricings at 69.
The pathwise QE Greek has infinite variance (the v0 standard error at a million paths was
4.3, larger than at 200,000), and conditioning on the variance path cuts the standard
errors by 1.7 to 24 times.

Design notes and things that went wrong:

- The first version's AD types computed x / y as x * (1 / y), which differs from the double
  code by an ulp, so the tape's value of S_T was not the simulator's. Division now divides.
- The first bump test failed by 1.2 to 10 on means of 0 to 3. I suspected the tape, but the
  martingale test passed for the tape and not for the bumps: with h = 1e-5 a handful of
  paths switch QE branch and each adds jump / 2h. The bump test now runs where no path
  switches, and the effect is the right panel of the chart.
- The pathwise estimator's standard errors moved by 30x across seeds. Tracing it: after the
  exponential branch sets v = 0, the next step's sqrt(K3 (v + v')) has derivative
  ~ 1 / sqrt(v'), and v' is linear in the uniform near the atom, so the second moment
  diverges like the log. Conditioning on the variance path removes the square root from
  every step; the mixed estimator's errors still move by 4x across seeds, so something
  heavy-tailed remains, probably the product of step Jacobians.
- Moving the TLS out of the hot path did nothing (MinGW emulates thread_local, which I
  suspected first). Recording is 4.6 pricings and the sweep 3.4.
- CI on Linux gcc found the double, tape and dual values of one QE step differing by 2
  ulps (equal on MinGW), probably compile-time folding of exp and log on the test's
  constants. Cross-type value checks now allow a few ulps.
- The Python Greeks need the C++ core; there is no numpy fallback, and the tests skip
  without it like the other core-only functions.

Next: expression templates for the tape (Savine) to bring the 8x down, a local
preaccumulation of each QE step into a single node, and differential machine learning on
these pathwise labels: a network fitted to payoffs and their tape gradients (Huge and
Savine 2020). After that the deep hedging comparison against Leland and Whalley-Wilmott.

## 2026-11-09: Realized vol estimators, HAR forecasts and the variance risk premium

Daily SPX bars from 1990 instead of closes only: five realized vol estimators, HAR
forecasts of next-month variance run out of sample against VIX, the error of the variance
swap strip in closed form, and the variance risk premium as a trade and as a return
predictor.

Built:

- `realized.py`: `fetch_bars` and `parse_yahoo` for Yahoo's chart API (nulls dropped, high
  and low widened to cover open and close, the bar of a session still open dropped),
  `stale_opens`, close to close, overnight, Parkinson, Garman-Klass, Rogers-Satchell and
  Yang-Zhang over rolling windows (NaN until the window is full, aligned to its last day),
  and `simulate`, which samples the exact Brownian bridge maximum and minimum inside each
  5-minute step.
- `har.py`: HAR design matrices, OLS with Newey-West errors, an expanding or rolling
  out-of-sample `forecast` (levels or logs, extra regressors), MSE and QLIKE,
  Diebold-Mariano, Mincer-Zarnowitz.
- `varswap.strip`, `varswap.otm_strip` and `varswap.log_variance`; `vix.Term.variance` now
  goes through `strip`.
- `examples/spx_har.py`, `examples/spx_vrp.py`, `docs/img/spx_har.png`, `docs/img/spx_vrp.png`.

Checks:

- Simulator: E[(ln H/L)^2] = 4 ln 2 sigma^2 to 0.1%, E[(ln H/L)^4] = 9 zeta(3) sigma^4 to
  0.2%, E[ln H/O] = sigma sqrt(2/pi) to 0.1%. Parkinson's efficiency 4.95 against 4.91 in
  closed form, Garman-Klass 7.53 against their 7.4.
- Every estimator unbiased without drift; with 20% overnight variance and a drift of half a
  daily sd, Yang-Zhang stays at 1.00, Rogers-Satchell at the session's 0.80, and close to
  close picks up the drift squared (1.25).
- HAR: OLS equals lstsq and White's errors with no lags; the Bartlett long-run variance of
  an AR(1) is 1 / (1 - phi)^2 within 5%; the batched forecast equals a direct refit at three
  origins to 1e-9 (levels, logs, rolling); no forecast up to T moves when data after T
  changes; the fit recovers a simulated HAR within 4 standard errors.
- Strip: Heston strip error equals dK^2 / (6 T F^2) to 0.2% at three spacings and to 3%
  with an off-grid forward; under Merton the strip minus that bias is the log-contract
  closed form to 1e-8, and below the quadratic variation.
- 893 Python tests (27 new), ruff clean.

Results (README has the tables): VIX^2 ties HAR on next-month SPX variance, HAR with VIX
is best by a margin no Diebold-Mariano test calls significant, and only the random walk
loses clearly. The short variance swap made 2.68 vol points a month on vega notional with
a skew of -5.4. Bollerslev, Tauchen and Zhou's return predictability is there from 1990 to
2007 (t 3.60 at 63 days) and gone from 2008 to 2026 (t 0.28).

Design notes and things that went wrong:

- Yahoo's SPX open equals the previous close on 84% of days before 2006 and 20% from 2011
  to 2013. Overnight and Yang-Zhang numbers are only reported from 2014, and the range
  proxy in the HAR falls back to the squared return on those days.
- The range estimators read 11% lower vol than close to close on real SPX even with the
  overnight term added (12.87 against 14.48 from 2014). That makes them win on squared
  error and lose on QLIKE as forecasts, and the range-based HAR does no better than the
  one on squared returns. I have not pinned down the cause; asynchronous trading inside
  the index smoothing the intraday path is my guess.
- My first drift test expected E[r^2] = v (1 + 0.25 * 0.8^2); the drift is applied in the
  session only, so the extra term is the full 0.25 v.
- The first chart put bias and efficiency / 10 on one axis, and estimators that missed the
  overnight variance looked the most efficient. They are now separate panels. The t-stat
  panel also showed the full sample under the 1990-2007 label, because both runs were
  keyed by their start year.
- Overriding `__len__` on the `Bars` NamedTuple broke `_replace`, which checks the field
  count through `len`. Dropped.
- Stooq answers with a JavaScript proof-of-work page now, so the bars come from Yahoo.

Next: differential machine learning on the tape's pathwise labels (Huge and Savine 2020),
then a HARQ model (Bollerslev, Patton and Quaedvlieg) once intraday data is in, and the
deep hedging comparison against Leland and Whalley-Wilmott.

## 2026-11-09 (evening): Three networks: differential ML, deep hedging, neural calibration

A small numpy network module with hand-written backward passes, used three ways: Huge and
Savine's differential machine learning with pathwise and likelihood-ratio labels, a deep
hedger with a no-transaction band under proportional costs, and a surrogate for the rough
Bergomi smile that calibrates a surface in milliseconds. Generating labels for the last
one found a bug in the mixed estimator.

Built:

- `nn.py`: softplus MLP, forward pass that keeps activations, a vector-Jacobian product,
  Adam.
- `dml.py`: the twin network (value and input gradient from one set of weights), the
  combined value and derivative loss with its gradient written out, one-cycle schedule,
  `fit` and `predict`. `dmldata.py`: calls, a call surface in (S, sigma, tau), digitals,
  a once-monitored down-and-out call with pathwise, likelihood-ratio and mixed labels, a
  Bachelier basket, and exact references for each.
- `deephedge.py`: GBM market with proportional costs, entropic risk, Black-Scholes, Leland
  and Whalley-Wilmott baselines, the band network (position = last position clamped into
  a band around delta) and a direct network, with the adjoint of the clamp run backwards
  in time.
- `neuralcal.py`: `reduce` (the scaling to unit maturity), Sobol `sample`, `labels` with
  random strikes, `fit`, `vols`, `vols_jac`, and `calibrate` with a flat xi or one per
  expiry.
- `rbergomi.mixed_otm` and `vl::mixed_otm` drop the control variate for a strike when its
  sample mean is more than 5 standard errors from its exact mean.
- `examples/dml.py`, `examples/deep_hedging.py`, `examples/neural_calibration.py` and
  their charts.

Checks:

- Every backward pass against central differences: the twin loss to 1e-8 (both with and
  without derivative labels), the hedging loss to 1e-7 for both policies, the calibration
  Jacobian in (xi, eta, rho, H) to 1e-8.
- Labels: likelihood-ratio and mixed barrier labels average to the quadrature delta, and
  pathwise labels miss it by exactly the boundary term C(B) phi(z_B) / (S vol).
- Hedging: delta hedging without costs replicates the Black-Scholes price and its P&L sd
  halves when the rebalances go from 16 to 64; Whalley-Wilmott tends to delta as lambda
  grows; entropic risk of a Gaussian is -mu + lambda sigma^2 / 2.
- Scaling: `rbergomi.smile` at T = 0.05, 0.4 and 1.7 equals the unit-maturity smile with
  variance xi T and vol of vol eta T^H to 1e-10 on the same seed.
- Surrogate: 0.08% median and 0.41% 95th percentile error in the vol on 32,745 points
  from 2,048 unseen parameter sets at 400,000 paths. 256 synthetic calibrations recover H
  to 0.0014 and rho to 0.0015 at the median, in 6.3 ms each against 2.8 s for least
  squares on Monte Carlo, which ends at the same parameters.
- Both examples from the afternoon were rerun from scratch and print the same tables.
- The control variate regression tests fail on the old code in both backends.
  936 Python tests, 65 C++ tests.

Notes:

- The mixed estimator's control is a Black-Scholes price at variance
  rho^2 (max QV - QV). For a far strike at small |rho| it is about 1e-70 on nearly every
  path and its mean lives on paths the sample does not contain, so the regression
  coefficient multiplies a mean that is wrong by many standard errors. Prices came back
  at 1e21. The control's correction is -corr z se(X) with z its own z-score, which gives
  the test for when to trust it. None of the earlier results used strikes that far out
  at low |rho|.
- A pointwise network (strike as an input) with random strikes per parameter set replaced
  the paper's fixed grid: quotes do not sit on a grid, and the strike derivative is needed
  anyway for the xi column of the Jacobian.
- With one xi per expiry the scaling is an approximation. On SPY it is off by 0.04 to
  0.23 vol points against Monte Carlo on the implied curve, below the fit error. An exact
  treatment needs the curve as an input.
- The network's error is below the noise of its own labels (0.19% each), so more paths
  per label would be wasted; more parameter sets would not.
- A direct-position hedger cannot see what it holds and pays nearly the full delta-hedging
  cost. The band is what makes not trading learnable.
- Softplus through numpy costs 13 ms per layer on a 7,000-row batch, which is most of the
  5 minute training time.

Next: the forward variance curve as a network input (two or three principal components of
the curve) so the term structure is exact, differential labels for the surrogate from the
AAD tape, and the quintic model in the same reduced form if its scaling allows it.

## 2026-11-10: Local-stochastic vol by the particle method, and what the mixing fraction does to barriers

Built:

- `lsv.py`: Guyon and Henry-Labordere's particle calibration of a Heston-based LSV model.
  `conditional_mean` is a quartic-kernel Nadaraya-Watson regression on sorted particles,
  `leverage_slice` builds L(t, x) from it, `step` moves (X, V) with QE for V and the
  central scheme for X, `calibrate` runs the particles over any time grid starting at 0,
  and `paths` reprices on fresh paths with the stored leverage, keeping every n-th step.
- `Heston.local_variance`: E[V_T | x_T = k] from two Fourier integrals, using
  E[V e^{iux}] = -2 d_T phi / (u^2 + iu) and the Riccati equation for d_T D.
- `localvol.price_local_variance`: Dupire from any call price function in log strike,
  2 C_T / (C_kk - C_k).
- `examples/lsv_mixing.py`: five mixing fractions on one Heston surface, four 1-year
  barriers with daily fixings and the 6m-to-1y forward smile.
- `examples/spy_lsv.py`: the same on the 83-day SPY expiry from the 7 November close, on
  the eSSVI surface with a Heston base fitted to the same expiries.

Checks:

- Kernel against its own bias formula, h^2 (1 - 2x^2) / 7 for x^2 on a normal: within 2e-3
  where the raw error reaches 8e-3.
- `Heston.local_variance` against Dupire on COS prices (1e-3 at 6m and 2y), against the
  mean variance as the vol of vol goes to 0, and v0 at T = 1e-4.
- LSV on an SSVI surface reprices 6m strikes from -0.3 to 0.2 in log moneyness within 0.25
  vol points at mixing 0, 0.5 and 1, and E[F_t] = F_0 within 4 standard errors.
- On a Heston target the leverage stays within 3% of 1 inside 1.5 sd, and a daily
  up-and-out call matches pure Heston QE Monte Carlo; with no vol of vol the same barrier
  matches the local vol PDE.
- Synthetic study: mixing 0 lands on the PDE and mixing 1 on Heston for all four barriers,
  within two standard errors. SPY: mixing 0 matches the PDE on the double no-touch (0.621
  both) and within 1.7 se on the other two.
- 27 LSV tests, 3 new Heston and 2 new local vol tests.

Notes:

- On the SPY short end the barrier needed 32 time steps a day. A direct local vol Monte
  Carlo moved from 12.09 (1 step a day) to 12.18 (8) to 12.27 (32) against a converged PDE
  of 12.23, while vanillas had converged at 8 steps. The barrier PDE itself was off by 0.4
  at its default grid (400 points, 4 steps per fixing); 1,600 points and 16 steps per
  fixing settle it.
- Storing L only on the 81-point kernel grid put the SPY up-and-out 0.10 low. E[V | X] is
  smooth and can live on a coarse grid; the short-dated SPY local vol is not (66% at 10%
  below the money against 14% at the money on day one), so it now goes on 401 points.
- Vanilla checks use the terminal forward as a control variate. Without it the puts and
  calls disagreed by 0.1 vol points at the switch strike, which is just the sample mean of
  F_T being off by 2e-4.
- The scheme has a small bias at mixing above 0, about 0.05 to 0.1 vol points at the money
  at daily steps, that shrinks with more steps and particles. Kernel width barely matters
  (0.75 to 3 times the default moved prices by less than the noise).
- On SPY, mixing 0 to 1 takes the 83-day up-and-out call from 12.20 to 15.22 and the
  down-and-out put from 2.33 to 1.94 on the same vanillas. On the synthetic surface the
  6m-to-1y forward skew (90 minus 110) goes from 4.24 vol points under local vol to 5.79,
  and forward ATM vol from 16.57% to 14.20%.

Next: local vol from per-expiry SVI slices so the barrier comparison prices the market
smile exactly, a calibration of the mixing fraction to one-touch prices,
and the leverage regression in the C++ core so 32 steps a day stops costing a minute per
calibration.

## 2026-11-11: Discrete dividends, and implied borrow and dividends from American quotes

Built:

- `dividends.py`: a dividend schedule type, forwards, the escrowed and Bos-Vandermark
  shortcuts, an exact European price in the spot model (Gauss-Hermite recursion over the
  ex-dates, the Haug, Haug and Lewis integral), exact terminal sampling, and `price`, a
  trinomial lattice for European, American and Bermudan options with cash dividends.
- The lattice: a fixed log grid with spacing sigma sqrt(3T/n), its own time step on every
  stretch between events so ex-dates and exercise dates sit exactly on steps, and branch
  probabilities solved so each step matches e^{(r-q)dt} and the log variance exactly. After
  a dividend the values go on a cubic spline in S, with the S = 0 value as a knot, and
  are read off at S - D (stock floored at zero). The step before each ex-date is an exact
  one-period lognormal expectation of max(spline(S - D), exercise) on 161 points.
- `implied_vol` (vectorized Illinois regula falsi through the lattice), `implied_borrow`
  and `implied_dividend` (a common scale on the dividends before expiry), both solving for
  equal call and put vols on the strikes near the forward with inverse-spread weights.
- `lsm.DividendGBM`: Longstaff-Schwartz and the Andersen-Broadie bound under discrete
  dividends, with the dividend paid after a cum exercise date and the exact European as
  the control.
- `history.fetch_dividends` and `project_dividends` (Yahoo's chart API; next year's ex-dates
  are last year's plus 52 weeks at the latest amount).
- `examples/implied_dividends.py` on XOM and KO, `docs/img/dividends.png`.

Checks:

- Exact European: BS without dividends to 1e-13, parity to 1e-10 with dividends and a
  borrow, 400,000 exact MC paths within 4 se, a dividend larger than the stock gives the
  zero-stock put exactly.
- Lattice: European within 1e-5 of the integral at 400 steps with ex-dates off any round
  grid, the CRR American put without dividends within 2e-3, the Cosma et al. (2020)
  benchmark (7.180, 18.526, 34.033) within 1.5e-3, and the 50-date Bermudan inside the LSM
  95% interval for a call (11.880 in 11.832 to 11.905) and a put (12.229 in 12.217 to
  12.235) with a 5.00 dividend.
- Implied carry: borrow back within 2e-5 and dividend scale within 5e-4 on a chain priced
  at 1,600 steps and inverted at 200, a 25% dividend raise recovered, one bad quote ignored
  once down-weighted.
- 29 dividend tests, 5 new history tests.

Notes:

- First version was a CRR tree with Vellekoop-Nieuwenhuis linear interpolation at the
  ex-dates. Two errors: h^2 gamma / 8 per dividend from the interpolation (2e-3 at 3,200
  steps on the benchmark), fixed by cubic splines; and ex-dates rounded to the uniform
  grid, which made the American error swing between -0.001 and +0.010 from 200 to 260
  steps. Rescaling the moved dividend to keep the forward did not help, so the cause is the
  exercise date moving, not the forward. Aligning the dates made it smooth. The event-aligned
  trinomial is the clean way to get that for any set of dates.
- Richardson on the new lattice helps puts and hurts calls, so it is gone. The pre-ex
  smoothing step is worth about 10x on calls (2.4e-3 to 2e-4 at 100 to 160 steps); puts
  keep the usual first-order American bias (9e-4 at 400 steps on a 165 stock).
- The paper's American call is never exercised early (2 < 100 (1 - e^-0.05)), so it equals
  the European, 18.5272 by quadrature. Their 18.526 is 1.2e-3 low.
- Escrowed with the same vol is 24 cents cheap on that 3y call; scaling the vol by
  S / (S - PV) is 22 cents rich; Bos-Vandermark is within 1.3 cents.
- Real data, 11 Nov 2026 around 12:15 New York: the median-gap projection put KO's ex-date
  on 17 Dec, and the 4 and 11 Dec expiries implied 830 to 940 bp of borrow (the 0.53
  dividend before them). The calendar projection fixed it. One wide put (0.5 spread) moved
  the KO forward by 0.1 until strikes were weighted by spread^-2.
- Past two months XOM's borrow is -43 to -1 bp with dividends at 0.87 to 1.00 of 1.03; KO's
  is 9 to 66 bp with dividends 1.04 to 1.30 of 0.53. Under a month the spread error bars
  reach 110 bp. Tens of bp is also the T-bill vs option financing basis, which this data
  cannot separate from borrow.
- The sequential bootstrap (one implied amount per ex-date, carried forward) compounded the
  short-end noise into a negative KO dividend at 310 days, so the per-expiry common scale
  replaced it.

Next: local vol from per-expiry SVI slices for the barrier comparison, the leverage
regression of the LSV calibration in the C++ core, and a joint fit of borrow, dividends
and a rate basis across all expiries of a single stock.

## 2026-11-12: Heston-Hull-White, simple variance swaps and the premium by horizon

Built:

- `hhw.py`: Hull-White rates on top of Heston with all three correlations. `HullWhite`
  carries B(tau), the variance of the integrated state and a Vasicek curve; any callable
  P(0, t) works as the curve. `HHW.cf` is Grzelak and Oosterlee's H1-HW characteristic
  function of the log forward under the T-forward measure: Heston times a Gaussian whose
  variance integrates eta^2 B^2 + 2 rho_xr eta B E sqrt(v) by 128-point Gauss-Legendre,
  with E sqrt(v) exact through Kummer's function. A nonzero variance-rate correlation adds
  (iu - 1) rho_vr xi eta times the integral of D(u, tau) B(tau) E sqrt(v(T - tau)), from
  the measure change in the variance drift plus the extra stock-variance covariance.
  `price` is COS with the number of terms picked where |cf| falls below 1e-15.
- `HHW.simulate` / `mc_price`: the full model under the bank account. QE variance driven
  by a normal through ndtr, the Hull-White state and its integral drawn exactly as a
  correlated pair sharing the rate shock, alpha(t) fitted so the simulated discount factor
  reprices the curve, and the log stock built from the variance increment as in Andersen's
  scheme. Discounted stock is the control.
- `svix.py`: Martin's simple variance swap strike from a strip (Cboe selection, K0
  correction), from a characteristic function (cf(-2i) - 1), the log contract from a
  characteristic function, the equity premium lower bound, and realized simple and log
  variance on paths.
- `examples/hhw.py` with `docs/img/hhw.png`, `examples/svix_term.py` with `docs/img/svix_term.png`.

Checks:

- HHW: eta = 0 is Heston to 1e-9; constant variance is Black-Scholes-Hull-White to 2e-5 in
  vol; zero cross correlations (exact case) match 100,000 MC paths within 3 se at five
  strikes; the H1-HW column of Grzelak and Oosterlee's Table 1 reproduced to 0.006 vol
  points at all ten points; our MC within 3 combined se of their MC column; the simulated
  discount factor reprices a Vasicek curve and the discounted stock is a martingale.
- SVIX: Black-Scholes and Merton strips equal the closed form to 1e-8 and 1e-7 after the
  dK^2 / (6 T F^2) bias, the log contract by characteristic function matches the VIX
  strip to 1e-7, the simple variance swap on 12-date Merton paths averages its strike
  within 3 se, and the squared-log swap averages k2 + k1^2 T / n, more than 10 se above the
  log contract.
- 18 + 8 new tests, full suite and ruff clean.

Notes:

- H1-HW is rich by 0.6 to 0.8 vol points from the money up at rho_xr = 0.6 (T = 10), the
  same bias the paper shows. Freezing sqrt(v) at its mean drops the correlation between the
  cross term and the stock through v. Monte Carlo was flat in dt from 50 to 800 steps, so
  the gap is the approximation.
- First version of the rho_vr term only had the variance drift change and got the sign of
  the effect right but half the size. The missing piece was the iu C rho_vr xi eta B sqrt(v)
  term from the stock-variance covariance under the T-forward measure. With it, on a Heston
  that meets Feller the vol change from rho_vr = 0.5 matches MC to 0.03 points; with Feller
  badly violated it is up to 0.6 points off, because sqrt(v) is then far from its mean.
- Negative rho_xr makes the Gaussian factor's variance negative from a few months to 21
  years on a 20% vol stock with eta = 1%. The cf then grows again after decaying, and from
  0.5 to 14 years it never gets below 1e-15 first, so `price` raises there. COS with a
  doubling N had silently failed to converge on it. MC says rho_xr = -0.3 takes 0.45 vol
  points off the 5 and 10 year ATM vols.
- The quadrature converges algebraically (1e-9 at 64 nodes, 1e-12 at 128) rather than
  geometrically; E sqrt(v(t)) is not analytic at t = 0.
- Live SPX at 14:18 New York: Martin's bound is 2.7% a year at one month, 3.5% at a year,
  4.3% at five years. VIX^2 - SVIX^2 grows from 18 var pts at 8 days to 157 at 309 days,
  the third cumulant at work. SVIX is the steadier number on LEAPS where strikes are
  sparse.
- Premium by horizon since 2011: 76 var pts at 9 days to 237 at a year, realized flat at
  17.2%, short-swap Sharpe from 1.6 down to 0.5.

Next: HARQ and realized semivariances once there is an intraday source, H2-HW (the
stochastic approximation of the sqrt(v) term) to remove the high-correlation bias, and a
long-dated calibration where HHW and Heston are fitted to the same SPX LEAPS.

## 2026-11-13: Earnings jumps from the term structure, and implied correlation

Built:

- `nyse.py`: NYSE holidays by rule (Easter computus for Good Friday, Saturday holidays
  observed on Friday except New Year's Day, Juneteenth from 2022), session counts and
  `sessions_to`, which counts the rest of today's session plus the full sessions to an
  expiry day.
- `vix.atm_vol` and `vix.atm_term`: ATM implied vol per expiry from a Cboe strip. Call and
  put vols at the strikes either side of the parity forward are averaged, then interpolated
  to the forward. It raises when neither option at a strike has a solvable vol.
- `earnings.py`: the Dubinsky-Johannes-Kaeck-Seeger term structure estimator in closed form
  (`two_expiry`) and as a nonnegative least squares fit of sigma^2 + J^2 / tau over every
  expiry (`jump_fit`), `locate` to find the event from the options alone (best split that
  leaves two expiries after it), the normal-equivalent expected move, and the realized side:
  8-K item 2.02 acceptance times from SEC submissions, the reaction session for each, the
  reaction-day log return, and a 52-week projection of the next date.
- `correlation.py`: implied correlation with an optional jump term that only enters the
  denominator, realized equicorrelation against an index, the weighted average pairwise
  correlation, a rolling version that drops names with gaps and renormalizes, constant
  maturity variance, and a small xlsx reader for State Street's SPY holdings file.
- `examples/earnings_moves.py` with `docs/img/earnings_term.png`, `examples/dispersion.py` with
  `docs/img/dispersion.png`.

Checks:

- Holidays for 2022, 2026 and 2027 match the published NYSE calendars (including Juneteenth
  and Christmas 2027 observed on Friday, and no holiday for the Saturday New Year of 2022);
  Easter matches known dates from 1818 to 2285.
- ATM vol is exact on a flat Black-Scholes strip and on a linear skew (it reads the vol at
  the forward). `atm_term` drops other roots, same-day and too-long expiries.
- With ATM prices built from a diffusion plus a normal jump, `two_expiry` and `jump_fit`
  recover sigma and J to 1e-8 and `locate` finds the event before the first expiry, in the
  middle and two from the end.
- Binary jump of +-m under diffusion: the fitted normal move is always below m and the
  jump sd always above (grid in the README); normal move reads m within 1.5% when the jump
  dominates, jump sd reads m within 1% when diffusion dominates.
- Implied correlation inverts an equicorrelated covariance exactly, with idiosyncratic jumps
  it recovers rho only through the `jump` argument, and the realized equicorrelation of a
  basket against its own index return equals the vol-weighted average pairwise correlation
  to 1e-10.
- 58 new tests, full suite and ruff clean.

Notes:

- Rebuilt 3-month implied correlation at 14:13 New York: 12.46. COR3M closed at 11.88 the
  day before. SPX 3-month ATM 15.07%, weighted single-name 36.54%.
- Ex-earnings implied correlation is 12.86 with the 12 located events and 13.37 with every
  fitted jump inside the horizon. Idiosyncratic jumps cancel in the numerator, so ignoring
  them only shrinks implied correlation through the denominator.
- SPX realized 13.71% over the last year against 16.11% for the top 50 basket. Solved
  against SPX the realized equicorrelation is 10.46, against the basket 16.35. Cboe's
  construction sits well below the basket's own correlation, so only SPX equicorrelation
  is comparable with COR3M.
- COR3M minus the next 63 sessions of realized: 9.41 points since 2021 (NW se 1.77), positive
  87% of the time, 3.26 since 2024. Earlier periods show 18 to 32 points, mostly survivorship:
  today's top 50 at today's weights makes the past basket too volatile.
- Term structure location: NVDA before the 18 November weekly; WMT, HD, PANW, AMAT, LRCX,
  INTC and GEV before the first expiry (20 November, the snapshot was on a Friday); COST,
  ORCL and the banks in December and January. JNJ, XOM and GS fits put an event in
  December with R^2 under 0.8, which is why the cut exists.
- First version allowed one expiry after the event. GOOG then got an 8% move from the last
  expiry alone, which is just that point's residual. Two expiries after the event are now
  required.
- The Nasdaq earnings calendar refuses scripted clients, and SEC wants a contact in the
  User-Agent. The SEC path reads `SEC_USER_AGENT`; with it unset the realized move
  comparison is skipped, so this run has no table for it yet.

Next: run the realized-move comparison with `SEC_USER_AGENT` set and keep daily snapshots
through the November reports so implied moves can be scored against what happened; a
dispersion trade (short index straddle, long the 50 single-name straddles, vega-weighted)
on the cached chains; the options backtester on real bid/ask.

## 2026-11-14: Path-dependent volatility on SPX and VIX

Built:

- `pdv.py`: Guyon and Lekeufack's path-dependent volatility. Time-shifted power-law and
  two-exponential kernels as normalized daily weights over 1,000 lags, the trend and
  activity features by convolution, and `fit`, which regresses VIX on
  (1, R1, sqrt(R2)) by variable projection: OLS for the betas inside a bounded
  least-squares search over the kernel parameters only.
- The four-factor Markovian model (`Model`, `factors`, `vol`, `evolve`, `simulate`) with
  the optional beta12 R1^2 1{R1 > 0} term of Gazzani and Guyon, sigma clipped to [0, 1.5],
  an exponential integrator in trading time, antithetic normals, and the starting state
  read straight off the SPX return history.
- VIX by regression (`vix_squared`, `vix_law`): one inner path per outer path, regressed
  on a quadratic in the factors, powers of sigma and the integrated variance along the
  noise-free factor path (`frozen_variance`). The result is a `vixmodel.Law`, so VIX
  futures and smiles reuse the existing code.
- `calibrate`: least squares on SPX implied vols over any subset of the betas with common
  random numbers.
- `examples/spx_pdv.py` with `docs/img/spx_pdv_fit.png` and `docs/img/spx_pdv.png`.

Checks:

- Kernels sum to one; the exponential weights are the continuous kernel averaged over a
  day, and the convolution features equal an EWMA recursion to 1e-10.
- `fit` recovers TSPL parameters to 5% and two-exponential kernels up to relabeling from
  synthetic VIX-like series, and ignores everything outside the training mask.
- Constant vol gives a flat smile and an exact VIX; with beta2 = 1 and equal R2 factors the
  vol stays constant to 1e-12, a fixed point of the R2 dynamics.
- One-factor trend model (sigma = beta0 + beta1 R1): E[sigma_T] and E[sigma_T^2] match the
  closed-form moment ODEs, and the regression VIX matches the exact conditional
  E[int sigma^2], which is a closed form in sigma_T.
- On the published four-factor parameters the regression VIX is within 6% of nested Monte
  Carlo at every sampled state. A wider study over 40 states: 0.61 vol points RMS, worst
  2.7 at VIX 54. A plain quadratic basis gave 2.8 RMS with cubic terms; adding sigma took
  it to 0.74, the noise-free path to 0.61.
- The simulated forward is a martingale within Monte Carlo error, and `calibrate`
  recovers betas exactly under common random numbers.
- 22 new tests, full suite and ruff clean.

Notes:

- TSPL fit on 2000 to 2018: train R^2 0.947, test (2019 to May 2022) 0.863, after the
  paper (to 13 November 2026) 0.735. Paper: train above 0.87, test above 0.80.
  alpha = (1.13, 1.58), delta = (0.022, 0.050), betas (0.052, -0.090, 0.868).
- Two exponentials fitted directly to VIX do as well (0.948, 0.870, 0.727). Started from
  two different points, the fit lands on the same kernels.
- The four-factor parameters quoted from Guyon and Lekeufack's Table 8 in Gazzani and
  Guyon give a negative R^2 against VIX history. They were calibrated to option smiles,
  not to VIX, so this is expected and not a convention problem: refitting only the betas
  on those kernels gives R^2 0.86.
- P model on 13 November: sigma 20.68 vs VIX 19.30, SPX ATM about 6 points too high on
  every expiry, VIX futures 1.9 to 2.5 points rich. Q betas (0.113, -0.379, 0.230,
  beta12 0.693) fit four SPX expiries to 0.15 to 0.19 vol points in 10 s, VIX futures then
  0.5 to 0.7 cheap, VIX smile 16 and 10 points off on December and January.

Next: free the kernels in the Q calibration and add VIX futures and options to the
objective (the joint fit Gazzani and Guyon do), the realized-vol target from the paper next
to VIX, and the outer simulation in the C++ core.

## 2026-11-16: Rough Heston by rational approximation, and local vol from SVI slices

Built:

- `rough_pade.py`: Gatheral and Radoicic's rational approximation of the rough Heston
  Riccati solution, in the lam > 0 form of their 2023 note. `expansions` gives the short-time
  coefficients b_k (powers t^(k alpha)) and the long-time ones g_k (powers t^(-k alpha)) by
  their recursions, `pade` solves for P/Q in y = nu t^alpha from n_s short and n_l long terms
  (one batched linear solve over all a), and `RoughHestonPade` prices on any forward variance
  curve: a `ForwardVariance` step curve or a callable. The cf integral is Gauss-Legendre per
  knot segment with t = t_1 s^3 on the first one. `calibrate` fits step, exponential or hump
  curves.
- `xicurve.py`: the exponential curve xi_inf + (xi_0 - xi_inf) e^(-kappa t) and Baschetti,
  Bormetti and Rossi's generalized Nelson-Siegel curve, each with its total variance W(T).
- `examples/spy_rough_pade.py` and `docs/img/spy_rough_pade.png`: speed against accuracy for
  Adams and the rational forms, and four SPY calibrations.
- `svi.fit(..., below=...)`: caps a slice by another on |k| <= 3 with a penalty fit
  (least squares plus hinges on the cap and on g, weight raised from 1e-4 to 1e6 times the
  largest quote weight).
- `slices.py`: per-expiry SVI slices fitted from the longest expiry down, Gatheral-Jacquier
  interpolation of call prices between them, and Dupire's local variance in closed form
  (slice price differences over the mixture of SVI densities), with an erfcx OTM Black price.
- `examples/spy_slice_barriers.py` and `docs/img/spy_slice_barriers.png`: slices against eSSVI on
  20 SPY expiries, the 27-day vanillas through the local vol PDE, and a 5% double no-touch
  and a 95% down one-touch on six expiries.

Checks:

- Short series equals the Taylor series of Heston's D(t) at alpha = 1 to 1e-12; the long
  limit is a root of the Riccati right-hand side and h(1e6) reaches it to 1e-3.
- Heston limit: (10,10) prices within 2e-5 vol points of the closed form out to two years.
- Gatheral-Radoicic case (H = 0.05, nu = 0.4, rho = -0.65, lam = 1, a = 3 - i/2):
  D^alpha h within 9e-5 of a 2,000-step Adams run on [0.5, 8]; their (3,3) is off by 6e-3.
- Prices on a step curve within 0.003 vol points of 800-step Adams at 11 days, 2.4 and 8.4
  months; phi(0) = phi(-i) = 1; first cumulant -W(T)/2 to 1e-9; quadrature at 24 nodes
  within 1e-9 of 96; a 7-parameter fit recovers its own parameters to 0.2%.
- Local variance in closed form against Dupire by differences: 5e-4 relative. The local vol
  PDE reprices the interpolated surface to 1e-3 at three strikes out to a year (once the
  knock-out barriers were moved from 20 and 500 to 5 and 2000: local vol at one year reaches
  60 to 70% on the put side, and the barrier at 20 had been eating 0.9% of an ATM put).
- Flat smiles give exactly their forward variance outside the slices; a cap leaves ordered
  fits untouched and fixes a crossing without moving the fit by more than 0.2 vol points.
- 39 new tests, full suite and ruff clean.

Numbers:

- Worst vol error over 7 to 120 days at the SPY fit (nu = 1.21): Gatheral-Radoicic (3,3)
  0.185 points in 0.72 ms per 256-point cf, (10,10) with three long terms 0.0003 in 3.07 ms,
  Adams 200 steps 0.0003 in 26.3 ms. Over 40 random sets, (10,10) worst 0.0026.
- SPY, 8 expiries 9 to 104 days: step curve 30.2 s by Adams, 16.1 s by the rational form,
  same fit; exponential curve (7 parameters) 6.8 s, RMSE 0.54 against 0.43, all of the gap at
  9 and 13 days where the step fit has a 27% forward vol spike.
- Slices fit 0.07 to 0.79 vol points RMSE against eSSVI's 0.79 to 2.29. 27-day vanillas
  through the local vol PDE: 10 delta put 33.34 against 33.00 market (eSSVI 35.57), 25 delta
  put 25.03 against 25.48 (27.19). 5% DNT 4 to 6 cents lower than eSSVI from 20 to 47 days.

Things that went wrong:

- The first rational pricer was 3 vol points off and NaN at 11 days. The coefficients grow
  like powers of |a| and the 2n x 2n system is singular in double precision for u ~ 1000.
  Rescaling y by |g_0 / b_1| and dividing by |g_0| fixed the NaN. The remaining error was
  the approximant: D^alpha h is a near-cancellation at the stable root, and the diagonal
  matching that the papers use stalls after n = 4 because the long series is asymptotic.
  Scanning the split showed three long terms and the rest short is the fix.
- Fitting slices forward with a floor spread the 10-day slice's arbitrary wings (quotes
  only within 7% of the forward) into every later expiry. SLSQP with 1,601 cap constraints
  stalled at its start, and the first penalty schedule started too stiff (cost 4,496
  against 7.2 when started soft).
- Finite-difference Dupire on interpolated prices is 0/0 in the wings the PDE reaches, which
  is where the NaN in the first PDE run came from.

Next: the L1-optimal kernel of Bayer and Breneis against the L2 one, the fitted three-factor
lift as a pricer inside calibration, Bossens' calibrated vanna-volga weights against the
slice local vol on the same barriers, and the rational pricer inside the joint rough Heston
fit with jumps.

## 2026-11-16: Calibrated vanna-volga weights, and an interactive surface

Built:

- `firstexit.py`: survival probability for one or two barriers under GBM with any drift
  (closed form for one barrier, the image series for two), the expected first exit time
  E[min(tau, T)] / T by 48-node Gauss-Legendre over the survival curve, and `gamma`, both
  averaged over the money-market and share measures.
- `vannavolga.py`: `omega` (market price per unit of vega, vanna and volga from the three
  pillars), `parts` (the exotic's Black-Scholes value and the three smile terms), Bossens'
  `Weights` with p_vanna = a gamma and p_volga = b + c gamma, the two market conventions,
  `attenuated`, and `fit_weights` (free or a = c, b = 0) by least squares.
- `examples/spy_vv_weights.py` and `docs/img/spy_vv_weights.png`: 144 contracts on six SPY
  expiries through the slice local vol PDE, weights fitted to 18 one-touches, scored on other
  barriers, other expiries, double no-touches, up-and-out calls and three earlier dates.
- `viewer.py` and `examples/spy_surface_page.py`: a self-contained plotly page,
  `docs/img/spy_surface.html`, with the implied and local vol surfaces in 3D and a smile slider.
- `slices.SliceSurface.local_variance` returns 0 where the slice density is exactly 0.

Design notes:

- Omega is basis-free: pillars or ATM/RR/BF span the same three Greeks, so the bank's choice
  of hedge instruments doesn't change the per-Greek prices. With the vega term kept and p = 1
  the parts add up to the old hedge-ratio price (tested to 1e-9).
- Survival in the share measure is the drift shift r - q + sigma^2, checked against the
  asset-or-nothing double knock-out from the image series.
- Far barriers for the single-barrier PDE are now 8 ATM standard deviations out instead of
  S/3 and 3S. The wide grid reached the region where a rho = -1 slice has no density.

Checks:

- Single barrier closed form equal to the image series with a far second barrier to 1e-12,
  reflection principle to 1e-14, driftless double-barrier exit time
  ln(U/S) ln(S/L) / sigma^2 to 1e-6, ln(S/L) / |nu| towards one barrier to 1e-5, Brownian
  bridge Monte Carlo inside four standard errors, exit fraction >= survival on 20 random
  cases.
- Omega reprices each pillar's smile cost, vanishes on a flat smile; fit_weights recovers
  known weights to 1e-12.
- The slice fix has a test that fails without it.
- Viewer grid equals the slice surface, data round-trips through the page, NaN becomes null.
  Page checked in a browser: both 3D views, slider, no console errors.

Numbers (RMSE against local vol, cents per 1):

- Fitted on exit time, free: a = 0.70, b = -2.54, c = 3.63; train 1.50, other barriers 1.55,
  other expiries 2.14, double no-touch 7.58. Tied a = c = 0.68: 1.90, 1.93, 2.64, 2.48.
  Survival shortcut: 2.22, 2.30, 2.69, 2.78. Market exit-time weights: 3.01, 2.97, 3.93,
  3.19. Black-Scholes: 5.32, 5.88, 6.01, 2.04.
- Tied weights on earlier dates (30-day touches): 1.71, 1.55, 2.04 against 2.23, 1.88,
  2.30 for the survival shortcut.
- Up-and-out calls: every attenuated version is $1.3 to $2.0 per share off local vol, full
  vanna-volga $1.27, Black-Scholes $3.92.

Things that went wrong:

- The first run trained on 12 contracts, not 18: the "30 day" expiry is 27 days and the
  filter matched the rounded actual day count. Expiries are now tagged by their target.
- The free three-parameter fit looked best in sample and was the worst on double no-touches:
  p_volga is negative below gamma = 0.70 and the DNTs live there.
- 2026-10-22 crashed the PDE with NaN: SVI slices fitted with rho = -1 have a vanishing call
  wing, the density underflows to 0 and Dupire was 0/0.
- The first surface page showed 10,740% local vol in the 9-day call wing, past the last
  quote. The grid is now masked to the quoted delta range.

Next: the Bayer-Breneis L1 kernel against the L2 one, publishing the surface page with a
date picker over all cached snapshots, the up-and-out call with a separate weight family
(the vanilla part shouldn't be attenuated), and the options backtester on the cached chains.

## 2026-11-17: An options backtester on real quotes, and a session picker for the surface page

Built:

- `backtest.py`: an event loop over Cboe chain snapshots merged with daily closes. Options
  fill at the bid or ask (or `fill` of the way in from mid), shares rebalance to the
  Black-Scholes delta at every event with a cost in bp of notional, cash earns the bill
  rate, legs settle at the close on expiry and whatever is open at the last snapshot is
  closed at the touch. `Market` wraps a snapshot: quotes by (expiry, call, strike), carry
  per expiry from put-call parity, implied vol per leg, and the pickers (nearest expiry,
  ATM strike nearest the forward, strike nearest a delta). Strategies are plain functions;
  `once` opens one trade, `every` sells at every quoted session into one netted book;
  `straddle`, `strangle` and `put` pick the legs.
- Every step's equity change is split into delta, gamma, theta, vega, residual, financing
  and cost, and the parts add to the equity curve exactly.
- `Chain` keeps the OCC root (Cboe mixes 224 adjusted `B1SPY` rows into the SPY chain) and
  the payload's session close. `session_close` is public, and `session_day` maps a snapshot
  to its trading session (after the close counts as that day, before the open or on a
  weekend rolls back).
- `examples/spy_backtest.py` and `docs/img/spy_backtest.png`: four short strategies from seven
  SPY sessions between 19 Oct and 6 Nov, plus two rolling books.
- `viewer.py`: the page takes a list of session snapshots, adds an eSSVI layer to the grid
  and the smiles, and the template has a session picker and buttons for slices, eSSVI and
  local vol. `docs/img/spy_surface.html` now covers the eight cached SPY sessions.

Design notes:

- Each leg keeps the vol and carry of its last quote. Between snapshots it is marked at
  Black-Scholes with them, so the vega line only moves on quoted sessions and the model
  marks in between are the only assumption in the equity curve.
- Carry comes from parity on the leg's own expiry, which puts SPY's December dividend in
  the forward. SPY is American; for the near-the-money short-dated legs here the early
  exercise premium is small, and early exercise of short puts deep in the money is not
  modelled yet.
- Gains per trade are Bakshi and Kapadia's delta-hedged gain, here with real fills;
  divided by spot they are in bp of the underlying.

Checks:

- Attribution sums to equity to 1e-9 on a path with moving vols, rates, spreads and stock
  costs. A round trip costs exactly the spread; settlement at intrinsic; financing equals
  premium times expm1(r dt); parity carry recovers r - q to 1e-10.
- The every-session book with zero stock cost equals the sum of the single trades to 1e-8
  (the hedge is linear, so netting it only saves costs).
- Simulated Black-Scholes chains, 600 paths, 32 rebalances over 30 days: hedging error sd
  0.351 against Derman-Kamal's sqrt(pi/4) vega sigma / sqrt(N) = 0.358; with realized 25%
  against implied 20% the mean gain is 0.5716 per share against 0.5716 from the closed form
  (sigma_r^2 - sigma_i^2) / 2 times the integral of E[Gamma S^2], which is a Gaussian
  integral under lognormal S; at 15% realized -0.5741 against -0.5717 (se 0.014).
- Surface page in a browser: session picker, the three surface buttons, the eSSVI line in
  the smile panel, the slider keeping its tenor across sessions, no console errors, no
  horizontal scroll at 375 px.

Numbers (SPY, short one contract set per entry, hedged at every close):

- ATM 7-day straddle: mean +$53, 3 of 7 win. ATM 30-day: -$1,876, 0 of 7, sold at 13.4 to
  15.5% implied against 22.5 to 26.5% realized; gamma -$2,840 to -$3,470 per straddle
  against $660 to $1,450 of theta. 25 delta strangle -$1,187, 25 delta put -$719.
- Unhedged, the 30-day straddle loses $1,032 on average: the hedge was short shares after
  the 5 Nov drop and lost on the rebound. At mid instead of the touch: -$1,817.
- Rolling books: 7-day +$372 (gamma -3,897, theta +4,105), 30-day -$13,133.
- Slices against eSSVI inside the quotes: largest gap 2.5 to 2.8 vol points in October,
  4.4 on 6 November, 3.2 on 17 November.

Things that went wrong:

- The 17 Nov snapshot was taken at 20:04 New York time and `current_price` was 737.42, an
  after-hours quote; the options were priced off the 732.44 close. Parity gave a -85%
  annual carry on the 3-day expiry and the last step of the 30-day book had a $2,858
  residual. After-close snapshots now use the payload's close, and the residual is $36.
- The first single-event tests stopped trading once the last event became the liquidation
  event; they now pass `liquidate=False`.
- The 17 Nov page build died on an expiry with four two-sided quotes; expiries need eight
  now.

Next: a daily snapshot job for SPY and SPX so the backtest sample grows past seven trades,
early exercise of short American puts at settlement, vega-hedged and calendar books, and
the dispersion trade on the same engine.

## 2026-11-19: H2-HW, Heston-CIR, and Hull-White on SPX LEAPS

Built:

- `affine.py`: a general Riccati solver for affine diffusions with time-dependent
  coefficients. The model gives drift K0(t) + K1(t) X, covariance H0(t) + sum_k X_k H1_k(t)
  and a discount loading; `riccati` integrates A and B by RK4 from tau = 0 to T, vectorized
  over the frequencies, with the coefficients evaluated once on the half-step grid.
  `transform` and `cf` wrap it.
- `hhw.py`: `sqrt_cir` returns E sqrt(X_t), its time derivative and the derivative of
  Var sqrt(X_t) for any CIR process, all closed form (Kummer functions, with
  d/dz 1F1(a; b; z) = (a / b) 1F1(a + 1; b + 1; z)) and the Ito limits at t = 0.
  `HHW.affine` builds the H2-HW system on (x, v, y, nu), where nu is a Gaussian state with
  the exact mean and variance of sqrt(v) driven by the variance's Brownian motion, or the H1
  system on (x, v, y). `cf(..., approx="h2")` and `price(..., approx="h2")` use it. The
  Hull-White curve drops out: the forward cf is exp((iu - 1) V / 2) times the transform of
  the zero-mean OU part.
- `hcir.py`: Heston with a CIR short rate. `CIR.bond` in closed form; `HCIR.affine` with
  H1-CIR (sqrt(v r) frozen at E sqrt(v) E sqrt(r)) and H2-CIR, six states (x, v, r, nu, R,
  z = nu R) with the product's Ito dynamics; a QE Monte Carlo for both variance and rate
  with the correlation structure shared with HHW (`shocks`, `check_correlations`).
- `fourier.cos_terms`, the "scan until |cf| < 1e-15" step that HHW had inline.
- `examples/hybrid_h2.py` with `docs/img/hybrid_h2.png`, `examples/spx_leaps.py` with
  `docs/img/spx_leaps.png`.

Checks:

- Solver: Heston cf and the CIR bond to 1e-9, and the error ratio between 40 and 80 steps
  is 17.5, so fourth order.
- The H1 covariance through the generic solver reproduces the closed-form H1-HW cf to 1e-8
  with rho_xr = 0.3 and rho_vr = 0.4. The rho_vr terms in the closed form came from a
  measure-change argument and here they come from the covariance matrix, so this checks
  both.
- With the cross correlations at zero H2 equals H1 (both exact). For HCIR the exact cf
  factors into the Heston cf times the CIR Laplace transform E exp(-(1 - iu) integral r);
  the six-state solver matches it to 1e-11 at 2000 steps and 1e-7 at the default count.
- sqrt_cir derivatives match central differences to 1e-6 and the t = 0 limits.
- Both forward cfs equal 1 at u = -i to 1e-12; the discounted stock is a martingale in the
  CIR Monte Carlo and the mean discount factor matches the CIR bond.
- 6 solver tests, 8 new HHW tests and 13 HCIR tests; full suite and ruff clean.

Numbers (T = 10, Grzelak-Oosterlee variance parameters, worst vol error over seven
strikes against 400,000 paths, MC 2 se about 0.09):

| rho_xr | HHW H1 | HHW H2 | HCIR H1 | HCIR H2 |
|---|---|---|---|---|
| -0.5 | no cf | 0.25 | no cf | 0.15 |
| -0.3 | no cf | 0.08 | no cf | 0.10 |
| -0.1 | 0.16 | 0.02 | no cf | 0.10 |
| +0.1 | 0.17 | 0.06 | 0.21 | 0.07 |
| +0.3 | 0.40 | 0.10 | 0.43 | 0.12 |
| +0.5 | 0.65 | 0.22 | 0.73 | 0.18 |
| +0.7 | 0.95 | 0.33 | 0.89 | 0.43 |

SPX LEAPS (17 Nov close, nine expiries from 0.9 to 5.1 years): Heston and H2-HW with
eta = 1%, lambda = 0.05 fit within 0.05 vol points of each other per expiry. rho_xr = +0.3
moves theta from 0.0654 to 0.0619 and xi from 0.63 to 0.58 and is best from 1 to 3 years
(0.09 against 0.11 to 0.13); rho_xr = -0.3 goes the other way. Box rates 5.06% to 5.26%
against a 4.47% 52-week bill.

Notes:

- The paper approximates mu and s by Taylor-expanding Fisher's square-root normal
  approximation. Exact derivatives of E sqrt(v) and Var sqrt(v) cost the same, so I used
  those. With Feller violated as hard as in their example (d = 0.17) sqrt(v) piles up near
  zero and is far from Gaussian, which is where the remaining H2 error at |rho_xr| = 0.7
  comes from.
- H2 also fixes H1's blow-up at negative rho_xr. In H1 the frozen cross term makes the
  Gaussian factor's variance negative; in H2 it multiplies a state, so it shows up in the
  Riccati equations instead of as a negative constant, and the cf decays.
- RK4 on the Riccati system is only conditionally stable: the variance equation has an
  eigenvalue around xi u, and at u = 100 with 100 steps over ten years the cf comes back
  NaN. Steps now scale as 50 + T (kappa + lambda + xi u_max).
- First version of the solver used einsum for the quadratic forms and spent 75% of a
  5.3 s price in it; a reshape and matmul brought it to 2 s, and sizing the steps at
  h xi u_max = 1 instead of 0.5 to 1 s at T = 10.
- A near-deterministic CIR test (eta = 1e-4) never finished: scipy's hyp1f1 takes 40 ms
  per element when 4 kappa theta / eta^2 is in the millions. Replaced by the exact
  factorization test.
- The first LEAPS run started H2-HW from the generic x0 and the first fit was still going
  after 20 minutes; started from the Heston solution each fit takes 4 to 5 minutes.

Next: rate vol from something that actually prices it (SOFR caps or swaptions if a free
source exists, otherwise the Treasury curve's own history), H2-HW inside the joint fit with
rho_xr free once eta is pinned, and the Heston-CIR Riccati system in the C++ core.

## 2026-11-20: A faster tape, and second-order Greeks for the QE simulator

Built:

- `aad.hpp` rewritten around expression templates. `Binary<Op, L, R>` and `Unary<Op, E>`
  hold their operands (a `Number` by reference, sub-expressions by value) and their value;
  assignment to a `Number` walks the tree once and writes a single node. The tape stores
  nodes as offsets into flat arrays of parent indices and partials, so a node has any
  number of edges, and constant leaves write none. `backward<N>` sweeps N outputs in one
  pass with an array of N adjoints per node.
- `aad::Local<N>`: an expression leaf that carries a value and its precomputed partials
  against N tape variables. It is how a preaccumulated Jacobian goes back on the tape.
- `StepPath` in `greeks.cpp` (`method="preacc"`, now the default in `heston_mc.greeks`): each
  QE step runs in forward mode with five tangents (v, theta, kappa, xi, rho) and lands on the
  tape as one node per output. kappa, xi and rho are seeded once per path in the step
  constants, v and theta at every step.
- The F row of the Hessian for the mixed estimator, in every AD mode: the payoff code now
  returns c_a, c_b, c_aa, c_ab, c_bb and c_FF of BS(F e^(a + b/2), K, b), and since a and b
  do not depend on F, the row only needs the gradient of a and b.
- `fwd::Dual<N, T>` templated on its scalar, and `Dual<1, aad::Number>` for any other
  Hessian row: the tangent along the chosen input is recorded on the tape, and one sweep
  with four lanes (a, b, a', b') gives the gradient and the row together. `GreeksSpec.row`,
  `GreeksOut.hess`, C ABI version 6, `heston_mc.greeks(..., second="v0")`.
- `[[gnu::flatten]]` on both path functions, after the dual change cost the tape 15%.
- `examples/aad_greeks.py` prints the F row against COS, the v0 row at three xi and three
  path counts, and the new cost table; `docs/img/aad_greeks.png` redrawn.

Checks:

- Tape: one statement is one node with the right edge count; constant leaves are dropped;
  two lanes equal two single sweeps exactly; a `Local` Jacobian chains like the full
  expression to 1e-14; a dual over the tape gives the analytic Hessian row of
  exp(xy) + x^2 / y to 1e-12.
- Preaccumulated gradients equal the full tape to 1e-11 on ten theta buckets, pathwise and
  mixed.
- Hessian rows: gamma against differences of the AD delta in F to 1e-6; every F-row entry and
  every row in v0, kappa, xi, rho and theta against differences of the AD gradient on common
  random numbers to 1e-5 (xi = 0.25, no branch switches); tape, preaccumulated and forward
  F rows agree to 1e-11; rows symmetric to 1e-9 over seven inputs; Black-Scholes limit
  (xi = 0.001) gives gamma, vanna, the theta cross term and volga in v0 in closed form to
  0.02 to 0.3%; with K = 0 the F row is zero within 4 standard errors and gamma exactly 0.
- Python: the F row on three strikes, and the rho row (xi = 0.9) and v0 row (xi = 0.3)
  against nested differences of COS, within 4 standard errors at 200,000 paths.
- 82 C++ tests (17 new), the full Python suite, ruff clean.

Results:

- Cost relative to pricing, 20,000 paths of 64 steps, single thread. Before today: tape 7.2
  to 7.4, mixed 9.3 to 9.6. Expression templates and the two-lane sweep: 4.8 and 5.2.
  Preaccumulation: 3.6 and 4.5. After `flatten`: 4.7 and 5.3 for the tape, 2.6 and 3.3
  preaccumulated, flat out to 69 inputs, where bumps cost 103.
- A QE step records 43 nodes on the old tape, 14 nodes and 42 edges with expression
  templates, 2 nodes and 11 edges preaccumulated.
- ATM gamma 0.02846 against 0.02846 from COS at a million paths; the cross-gammas all within
  1.3 standard errors.
- d2P/dv0^2 converges on COS at xi = 0.3 (-299.07 against -299.10 at 3.2 million paths),
  converges to the wrong value at xi = 0.5 (-192.5 against -249.4, se 0.74) and has an
  error that grows with the path count at xi = 0.9.

Notes:

- The first preaccumulated run gave gradients off by three orders of magnitude. The tape
  mark was taken before the path object was built, and the path records the QE step
  constants in its constructor, so every rewind erased them and later nodes reused their
  indices. The mark now comes after construction.
- Gamma and vanna were planned as forward-over-reverse. They turned out not to need it:
  F enters the mixed payoff only through G = F e^(a + b/2), so the F row is first-order
  information. Reverse over forward is only needed for rows in the model inputs.
- The v0 row's bias at xi = 0.5 is the QE map's kink at the atom: v' = 0 for u <= p and
  log((1 - p)/(1 - u)) / beta above, continuous with a jump in slope, so its true second
  derivative has a Dirac part that pathwise AD drops. The rho row is safe because rho never
  enters the variance path. Differences of the AD gradient on common random numbers do see
  the kink (a path that crosses it moves the gradient by a finite amount), which is the
  obvious next comparison.
- Templating `Dual` on its scalar and dropping `noexcept` made the tape 10% slower without
  touching the tape code, and instantiating the dual over the tape in the same file took
  another 5%. Both were inlining: GCC stopped inlining the expression templates into the
  path loop once the translation unit grew. Restoring `noexcept` and adding `flatten` fixed
  it, and forward mode got 1.8x faster at six inputs as a side effect.
- The Hessian row by reverse over forward costs 36 mixed pricings at 9 inputs, because each
  dual operation converts to `Number` and records its own node. An expression-template
  aware dual, or preaccumulating the step's second-order Jacobian, would cut that.

Next: the kink in the QE second derivative (a likelihood-ratio term at the atom, or
differences of the AD gradient compared against the row on the same paths), the dual over
the tape fused with the expression templates so a Hessian row costs a few pricings, and
the same preaccumulation for the rough Bergomi engine.

## 2026-11-21: The QE kink, the half-Feller line, and v0 Greeks by likelihood ratio

Built:

- `QEStep::law` returns the branch and its parameters (m, a, b^2 or p, beta) so the
  simulator, the kink term and the density all read the same numbers. `QEStep::pinned` runs a
  step with v' given instead of drawn, and `QEStep::log_density` is the step's transition
  law: an atom log p plus log((1 - p) beta) - beta v' in the exponential branch, the scaled
  noncentral chi-square with one degree of freedom in the quadratic one.
- The kink term for Hessian rows (`GreeksSpec::kink`, `heston_mc.greeks(..., kink=True)`, on
  by default). Each path draws one step k from a splitmix hash of the seed and path index, so
  the random stream and the prices are unchanged. If step k is in the exponential branch the
  path records p_k and m_k, a `Tail` reruns steps k..n in forward mode from v'_k = 0 with one
  tangent on v'_k (that gives lambda_k per strike), and a fifth adjoint lane in the same
  backward sweep gives grad p_k. The row gets n * lambda_k * m_k / (1 - p_k)^2 * p_q * grad p_k.
- `heston_qe_v0` (C ABI `vl_heston_qe_v0`, `heston_mc.v0_greeks`): dP/dv0, d2P/dv0^2 and
  d2P/dv0 dF by the likelihood ratio of the first QE step. The score and its derivative come
  from `log_density` evaluated on a dual of duals; the drift and variance of the first step
  are differentiated with v1 held fixed (those derivatives do not depend on v1, so they are
  computed once). Control: the same path rerun with v1 pinned at its conditional mean.
- `StepRow`: preaccumulated Hessian rows (`method="preacc"` with `second=`). Each QE step runs
  in `Dual<1, Dual<5>>`, inner gradient in the five local inputs, outer tangent along the row,
  and writes per output one value node (5 edges) and one tangent node (6 edges: the inputs with
  weights H x', and the incoming v' with weight J_v). The kink probe reads p from the same jet.
- `validate` and `moments` pulled out of `heston_qe_greeks` for the second entry point. C ABI
  version 7.
- `examples/v0_volga.py` and `docs/img/v0_volga.png`; the old v0 table left `aad_greeks.py`.

Checks:

- One QE step is a one-dimensional integral in u, so Simpson quadrature plus second
  differences gives the exact Hessian of the discretized model. The kink-corrected v0 row
  matches it in every entry (v0, kappa, xi, rho, theta, F) at three strikes within 4 standard
  errors at 400,000 paths, and the uncorrected one misses the v0 entry by more than 20 standard
  errors. The likelihood-ratio dP/dv0, d2P/dv0^2 and d2P/dv0 dF match quadrature in both
  branches (exponential at xi = 0.9, quadratic at xi = 0.3) at 4 million one-step paths.
- The kink term is exactly zero when no step reaches the exponential branch (xi = 0.1), leaves
  prices and gradients bit-for-bit alone, and keeps rows symmetric to 1e-9 across seven inputs.
- Likelihood-ratio prices are bit-for-bit the price mode's (same draws, same order), and its
  three outputs agree with the pathwise ones at xi = 0.3 within 4 combined standard errors.
- Python: the kink-corrected v0 row at xi = 0.5 against nested COS differences, the plain row
  more than 8 standard errors off, and `v0_greeks` against COS at xi = 0.9.
- Preaccumulated rows equal the tape rows to 1e-10 in every entry for all six model rows, with
  and without the kink term.
- 91 C++ tests (9 new), the full Python suite, ruff clean.

Results:

- One step, xi = 0.9, v0 = 0.02, T = 0.25: ATM d2P/dv0^2 is -920.02 by quadrature, -919.61
  (0.54) with the kink term, -659.01 without. At K = 90 the plain row has the wrong sign (+518
  against -57).
- 64 steps, flat theta = 0.04, ATM, 800,000 paths, COS / pathwise / kink / likelihood ratio:
  xi = 0.3: -311.60 / -311.44 (0.41) / same / -322.22 (45.48). xi = 0.5: -264.89 / -234.87
  (0.95) / -263.68 (1.42) / -267.99 (12.51). xi = 0.9: -190.09 / 99,588 (87,921) / 93,191
  (87,955) / -189.88 (2.52).
- Over a sweep of xi at 200,000 paths the plain row is 16 to 24 standard errors off between
  xi = 0.5 and 0.6 and the kink row within 1.6; the pathwise standard error explodes past 0.6
  and crosses the likelihood-ratio one at about 0.6.
- Cost: the kink term adds about 5% to a row (37 to 43 mixed pricings either way, run to run
  noise is that large). The likelihood ratio is two pricings: 0.07 s for 200,000 paths
  against 1.55 s for the tape row.
- Row cost relative to a mixed pricing, 20,000 paths of 64 steps, single thread: tape 37.2 to
  45.9, preaccumulated 7.5 to 9.8 from 6 to 69 inputs, 8.2 to 10.3 with the kink term. The
  preaccumulated gradient is 3.3 to 4.1.

Notes:

- The DEVLOG of 2026-11-20 blamed xi = 0.9 on the kink as well. It is not the kink. Printing
  the tangent along the worst paths showed dv_k/dv0 in the thousands, flipping sign each time v
  passed near zero. For X = sqrt(v) the tangent obeys dX'/X' = (-(4 kappa theta - xi^2) /
  (8 X^2) - kappa/2) dt: it can only shrink when xi^2 < 4 kappa theta, and below that line it is
  multiplied up on every visit to zero. QE copies the continuous model here. With kappa = 1.5
  and theta = 0.04 the line is xi = 0.49, which is where the chart's pathwise curve turns up.
- The first finite-difference reference for the F entry used a step of 1.0 in F, which made a
  correct estimator look wrong at two strikes.
- The likelihood ratio only works for v0 because v0 touches nothing but the first step. kappa,
  xi and theta enter every step, so their rows keep the tangent problem below the half-Feller
  line.

Next: the kappa, xi and theta rows below the half-Feller line by a per-step likelihood ratio
of the QE transition (the first-step one does not reach them, and its variance cost needs
measuring), preaccumulation for the rough Bergomi engine, and the kink term checked against
Daluiso's distributional second-order pathwise method.

## 2026-11-24: Every Heston row by likelihood ratio, and an adjoint for rough Bergomi

Built:

- `method="lr"` in `heston_mc.greeks` (C++ `Sens::lr`, C ABI 9): gradient and any Hessian row
  of the mixed QE price by the per-step likelihood ratio. The variance path is simulated in
  doubles, then each step is rerun in `Dual<1, Dual<5>>` pinned at the simulated v', and the
  new `QEStep::scored` returns dx, w and log q(v' | v) from one evaluation of the step's law
  (`density` and `advance` split out of `log_density` and `step`). Only the first step seeds
  v, so nothing is differentiated along the path. Per path the five local entries scatter into
  the gradient and the row of a, b and S = sum log q, and the row is
  c_iq + c_i S_q + c_q S_i + c (S_iq + S_i S_q).
- Baselines for the score terms from an independent pilot of n/16 paths (E[c] and E[c_i] per
  strike), unbiased because E[S] = 0 and the pilot uses its own seed.
- `vl::rbergomi_greeks`, `vl_rbergomi_greeks`, `rbergomi.greeks`: price, dP/dH, dP/deta,
  dP/drho and dP/dxi for every step of the forward variance curve, hand-written pathwise on
  the mixed estimator. H runs through a `Dual<1>` version of the hybrid kernel, the near-field
  covariance and its Cholesky factor, and the scheme variance (`kernel_of`, `variance_of`,
  `pair_cov` are now templates; the double versions give the same numbers as before), and
  each path carries dY/dH by a second convolution. `fwd::Dual` gained `pow`.
- `examples/qe_lr.py` with `docs/img/qe_lr.png`, `examples/rbergomi_greeks.py` with
  `docs/img/rbergomi_xi_profile.png`.

Checks:

- One QE step, both branches: the likelihood-ratio gradient and the kappa, xi and theta rows
  match second differences of Simpson quadrature in all six inputs at three strikes, within 4
  standard errors at 4 million paths.
- Above the half-Feller line (xi = 0.3) the LR gradient and rows agree with the tape rows
  within 4 combined standard errors at 200,000 paths. Prices are bit-for-bit the price mode's,
  every row gives the same gradient, rows are symmetric to 1e-9, buckets sum to flat theta.
- Python: kappa and xi rows at xi = 0.9 against COS differences.
- rough Bergomi: CRN central differences agree with the pathwise gradient to 1e-6 relative in
  eta, H, rho and xi buckets; the numpy hybrid scheme bumped in H, eta and rho agrees within
  4 combined standard errors; eta = rho = 0 gives Black-Scholes and xi gradients equal to
  vega times dt to 1e-13; buckets sum to a parallel shift to 1e-6; thread count changes
  nothing.
- 103 C++ tests (12 new), the full Python suite, ruff clean.

Results:

- ATM, 64 steps, 400,000 paths, COS / pathwise + kink / LR. xi = 0.9: d2P/dtheta^2 -369.96 /
  24,087 (23,583) / -358.61 (17.87), d2P/dxi^2 1.50 / 2,534 (2,538) / 1.10 (0.81),
  d2P/dkappa^2 -0.35 / 10.67 (11.92) / -0.34 (0.01). xi = 0.3: pathwise has 37 to 210x smaller standard errors.
- Standard errors cross at xi = 0.55 to 0.6 for all three rows, just past the half-Feller
  line at 0.49. An LR row costs the same as a preaccumulated row, 0.30 s at 200,000 paths.
- The pilot baseline cuts LR errors 1.8x at xi = 0.3 and 3.2x at xi = 0.9.
- LR noise grows with steps: at xi = 0.9 gradient errors like n^0.35 to n^0.5, Hessian errors
  like n^0.85 to n^0.93 (16 to 256 steps).
- rough Bergomi gradient in 259 inputs (256 steps) for 2.91 single-thread pricings, against
  518 for bumping; 1.12 pricings at 32 steps.
- At H = 0.07, eta = 1.9, rho = -0.9, T = 1, the ATM option is 1.49 times as sensitive to the
  first forward variance bucket as to the average one, the 10% OTM call 1.79, the 30% OTM put
  0.85. rho = 0 keeps most of it (1.49, 1.33, 0.80), eta = 0.3 removes it.

Notes:

- kappa and theta were expected to behave like drift parameters under the likelihood ratio.
  They do not under QE: for v near zero psi tends to xi^2 / (2 kappa theta) whatever dt is,
  so the exponential branch carries an O(1) dependence on kappa and theta on every step spent
  near zero, and their scores add up like a volatility parameter's.
- Both LR and pathwise drop the derivative of the branch switch at psi = psi_c. On one step
  from a fixed v0 it is absent, and over 64 steps it stays inside the noise against COS.
- The rough Bergomi gradient engine runs per path, not across eight lanes like the pricer,
  and does the O(n^2) convolution twice. Lanes and a shared FFT would bring 256 steps closer
  to 1.5 pricings.

Next: an LR estimator whose noise does not grow with the step count (a score on blocks of
steps, or Daluiso's distributional second-order pathwise method as the cross-check the kink
term still lacks), lane-vectorizing the rough Bergomi gradient, and using it as the Jacobian
in `rbergomi.calibrate` with the forward variance curve free per expiry.

## 2026-11-25: A lane FFT for rough Bergomi, and the forward variance curve fitted with the exact Jacobian

Built:

- The rough Bergomi gradient engine runs eight paths per block with the lane index innermost,
  like the pricer. Same draws in the same order, so the output is bit-identical to the
  per-path version; 256 steps went from 1.45 s to 1.05 s (100,000 antithetic paths, one
  thread).
- `vl::Fft` (iterative radix-2) and `vl::LaneConvolution<L>`: a causal convolution of L
  interleaved real sequences with one or two fixed kernels. The kernels are packed into one
  complex spectrum G0 + i G1, so a forward transform of the lanes, a pointwise product and
  one inverse give both convolutions (real and imaginary parts). Butterflies run across the
  lanes. A `Volterra<K>` wrapper in `rbergomi.cpp` picks the direct lane sum or the FFT and is
  shared by the pricer (K = 1, Y) and the gradient (K = 2, Y and dY/dH).
- `rbergomi.calibrate_curve`: H, eta, rho and one flat forward variance per expiry interval
  (`rbergomi.stepped` builds the `ForwardVariance`), started from the ATM total variance
  bootstrap (`atm_forward_variance`). `curve_residuals` returns weighted implied vol residuals
  from the pricer and, on request, the Jacobian from `rbergomi.greeks`: per-step xi gradients
  summed into curve pieces, then divided by Black vega. `jac="fd"` runs the same objective
  through scipy's differences and works with the numpy backend.
- `examples/spy_rbergomi_curve.py` with `docs/img/spy_rbergomi_curve.png`; `rbergomi_greeks.py`
  times 512 and 1024 steps too.

Checks:

- FFT against the DFT definition (1e-12) and inverse(forward(x)) = x; the lane convolution
  against the direct sum on every lane for one and two kernels at n = 1, 2, 37, 64, 300.
- Pricer at 640 steps (FFT) keeps E[S] = 1 and E[QV] equal to the integrated curve within 4
  standard errors; gradient prices equal the mixed estimator without control at 24, 256 and
  600 steps to 1e-12; CRN bumps match the gradient at 16 (direct) and 256 (FFT) steps to 1e-6.
  FFT and direct agree to 2.7e-14 relative on a saved snapshot.
- Curve Jacobian against central differences of the residuals on common random numbers:
  1e-8 relative. On synthetic smiles from a stepped curve the fit recovers H, eta, rho to 1e-4
  and the three xi knots to 1e-4 relative (pathwise), 1e-3 by differences on numpy.
- 114 C++ tests, the full Python suite, ruff clean.

Results:

- Single thread, 25,000 antithetic paths at 1024 steps: pricer 1.00 s direct vs 0.55 s FFT,
  gradient 1.70 s vs 0.81 s. A scalar FFT per pair of paths lost to the direct lane sum at
  every size up to 1024 (17 cycles a butterfly through std::complex). Crossover of the lane
  FFT is near n K = 256; it switches on at n K >= 512. Gradient over pricing at 100,000 paths:
  1.07 at 32 steps, 1.55 at 128, 1.36 at 1024 (was 2.91 at 256).
- Eight SPY sessions, seven expiries from about 8 to 94 days, 128 steps, 40,000 paths: mean
  weighted RMSE on 200,000 fresh paths 0.44 to 0.82 vol pts with xi at the variance swap strip,
  0.19 to 0.30 with xi fitted. Free curve: H 0.16 to 0.24, eta 2.9 to 3.1, rho -0.63 to -0.81.
  Strip curve: H 0.11 to 0.21, rho -0.61 to -0.90.
- 17 Nov, ten parameters: 9.4 s with the pathwise Jacobian, 66.0 s by finite differences, same
  parameters to 1.5e-5, 7 evaluations each.

Notes:

- The residuals come from the pricer and the Jacobian from the gradient engine. That is only
  sound because the two produce the same conditional estimator from the same draws (1e-15),
  so least squares sees one function and its derivative. The control variate of the mixed
  estimator is left out of the objective because its coefficient is estimated from the
  sample and would add a non-smooth term.
- The strip's forward variance on 17 Nov jumps from 17.2% to 31.1% vol across 44 days while
  ATM vols fall smoothly from 23.0% to 18.8%; differencing noisy total variances over short
  intervals does that. With the strip held fixed, H and rho move to absorb it.
- The free curve has seven more parameters than the strip fit, so the RMSE gap says little on
  its own. The steadier H and eta across sessions are the more useful result.

Next: a smoothness penalty or a few-knot curve shared across sessions to see whether the fitted
xi is still identified from the smile alone at 8 days, the joint fit with VIX futures pinning
the curve, and the remaining QE work (block-score likelihood ratio, Daluiso's cross-check).

## 2026-11-26: VX futures in the rough Bergomi curve fit, and H, eta, rho shared across sessions

Built:

- `vixmodel.rough_future`: the VX future under rough Bergomi on a stepped forward variance
  curve, with its gradient in H, eta and every knot. Gauss-Legendre nodes on [T, T + 30d]
  split at the knots, Cholesky of the covariance of the Volterra process over the nodes, and
  2^13 scrambled Sobol points plus their mirror images. dF/deta and dF/dxi_j are closed form
  per point; dF/dH is a central difference on the same points.
- `rbcurve`: sessions (smiles, futures, optional knots), a joint residual vector with smile
  rows, one row per future and optional smoothness rows lam diff(sqrt(xi)), and its Jacobian
  assembled per session from the pathwise smile Jacobian, the futures gradient and the
  penalty's derivative. `rbcurve.calibrate` fits shared H, eta, rho with one curve per session.
- `examples/spy_rbergomi_joint.py`: eight SPY sessions fitted on smiles only, smiles plus same-day
  VX settlements, the same with smooth = 0.25, and all eight jointly.

Checks:

- Futures price against the eigen-truncated Gaussian law at 16 nodes and 2^16 points: 5e-5
  relative at 0.01, 0.06 and 0.15 years. Gradient against bumps: 1e-7 (eta, knots), 1e-5 (H,
  a difference against a difference). Only knots under the window load, and with eta near zero
  the price is the square root of the window average to 1e-12.
- Joint Jacobian with two sessions, futures and the penalty against central differences on
  common random numbers: 1e-5 of the column scale, with the off-session blocks exactly zero.
- One session and no extras gives `rbergomi.calibrate_curve` to 1e-12. Two synthetic sessions
  sharing H, eta, rho: all three and both curves back to 1e-4. A knot past the last expiry is
  recovered to 0.2% from three futures and stays at its starting value without them.

Results (fresh 200,000-path scoring, mean over sessions):

- Smiles only: smile RMSE 0.223, VX futures 0.3 to 3.9 points too low, mean 2.38, larger with
  expiry on every session.
- With futures: 0.501 and 0.43. Smoothed: 0.585 and 0.47. Joint (59 parameters, 150 s,
  12 Jacobians): H 0.124, eta 2.64, rho -0.775, 0.668 and 0.59.
- Per-session fits with futures lean on the bounds: rho -0.999 and H 0.05 to 0.06 on 19 and 20
  Oct, and on 27 and 28 Oct as well once smoothed.

Notes:

- The futures gradient uses Cholesky, not the eigendecomposition `vixmodel.gaussian` uses,
  because the residuals have to be a smooth function of H on fixed points. Eigenvector signs
  and the truncation rank can flip between neighbouring H; the lower-triangular factor of a
  positive definite matrix cannot. A 1e-10 relative jitter on the diagonal keeps the nearly
  singular covariance factorable, and the price moves by less than the QMC error.
- The futures stay underpriced after the fit is free to raise the curve under their windows.
  E[VIX_T] = E[sqrt(VIX_T^2)] falls below the forward by the dispersion of VIX_T, and the eta
  the SPY skew needs makes that dispersion too large. That is the single-factor rough Bergomi
  limit Jacquier, Muguruza and Pannier describe for SPX and VIX, seen through futures only.
- VX settles on SPX and these smiles are SPY; the futures were taken at the 4 pm settlement
  and the smiles from the last snapshot of the session, up to a few hours later.

Next: the second factor of a two-factor rough Bergomi so the VIX dispersion and the SPX skew
stop sharing one eta, VIX options next to the futures in the same least squares, and the
remaining QE work (block-score likelihood ratio, Daluiso's cross-check).

## 2026-11-27: Two-factor rough Bergomi on SPX and VIX, and VIX options in the curve fit

Built:

- `rbergomi2.RoughTwoFactor`: the two-factor rough Bergomi of Jacquier, Muguruza and Pannier
  (2021, eq. 11) on a forward variance curve. Variance is xi_0(t) times a chi mixture of two
  Wick exponentials, one on W^1 with nu and one on rho W^1 + sqrt(1 - rho^2) W^2 with eta, both
  Volterra processes sharing H. The spot loads rho1 on W^1, rho2 on W^2 and the rest on an
  independent W^3. SPX by the hybrid scheme twice plus the mixed estimator with
  rho = sqrt(rho1^2 + rho2^2); `smooth_iv` prices without the control variate for calibration.
- `vixmodel.rough_two_factor`: the VIX law with one Cholesky factor of the window covariance
  shared by both independent Gaussian vectors, and a `law()` dispatch so `joint.vix_fit` works.
- `joint.fit_rough2`: SPX smiles, VIX smiles and VIX futures in one least squares, with any
  subset of (H, nu, eta, rho, chi, rho1, b) held. rho2 = b sqrt(1 - rho1^2) keeps the spot
  loadings inside the unit disc with box bounds. `vix_quotes` and `vix_residuals` now serve
  both this and `fit_quintic`.
- `vixmodel.rough_calls` and `rough_smile`: VIX calls on the Cholesky QMC points with pathwise
  gradients in eta and every knot (H by a central difference on the same points), and Black
  implied vols with their Jacobian. `rough_future` is the call struck at zero.
- `rbcurve.Session(vix=...)`: VIX smile rows with that Jacobian in the block-sparse fit, and
  `SessionsFit.vix_err`.
- `chains.close_pairs`: SPX and VIX snapshots matched by closing session. `spx_vix_joint.py`
  and `spx_pdv.py` had been pairing the newest SPX file (17 Nov) with the newest VIX file
  (13 Nov); they now take a matched pair (6 Nov and 13 Nov, the dates their README results
  came from).
- `examples/spx_vix_rough2.py` and `examples/spy_rbergomi_vix.py` with their charts.

Checks:

- chi = 1 reproduces `rbergomi.terminal` path by path (1e-16), rho = 1 with nu = eta collapses
  for any chi, and noise on W^2 does not move the smile when chi = 1. E[v_t] = xi_0(t) on
  100,000 paths. Mixed against plain MC within 4 sigma at under 0.6x the error bars.
- VIX law: E[VIX^2] to 1e-3 at 2^16 points (2^14 left 6e-4 at T = 0.25, which converged with
  more points, so QMC error and not bias), chi = 1 against the eigen-truncated one-factor law
  to 2e-4, and the Proposition 4.5 short-time ATM vol to 0.5% at T = 1e-6 with 64 nodes. The
  mixture slopes the VIX smile up by 0.41 between 0.9F and 1.6F, while the one-factor smile
  moves by 0.015.
- `rough_smile` against the Gaussian law to 2e-3 in vol and its Jacobian against 1e-7 bumps.
  The `rbcurve` VIX rows match common-random-number differences at h = 1e-7 to 1e-4 of the
  column scale.
- Synthetic recovery: four free two-factor parameters to 2e-3 at zero cost, and the nested
  one-factor fit the same. VIX options alone pin a knot past the last SPY expiry to 0.2%.

Results:

- SPX + VIX on 6 Nov: one-factor SPX 4.18, VIX 40.9 / 26.2 / 21.0; two-factor SPX 2.96,
  VIX 3.5 / 3.3 / 2.5, futures within 0.31. On 13 Nov: 2.27 and 67.2 / 32.2 / 25.6 against
  1.62 and 9.7 / 4.5 / 6.9. Fits took 2 to 7 minutes (one-factor) and 10 to 16 minutes
  (two-factor) with finite-difference Jacobians in numpy.
- The eta factor's spot correlation comes out at -0.99 and -1.00, and the nu factor's at +0.47
  and +0.86, with nu at its upper bound of 6 on both days and rho1^2 + rho2^2 at 0.999.
- SPY with VIX options on 6 Nov: VIX 65.8 / 86.2 -> 36.3 / 25.7, SPY 0.40 -> 3.67, H 0.218 ->
  0.021, rho -> -0.999, and the curve turns into a sawtooth with two knots at the floor.

Notes:

- The first calibration of the synthetic two-factor test stalled at cost 1e-6. Two causes,
  found in order: the VIX QMC seed in the market and in the fit differed, and the mixed
  estimator's control variate switches on and off with the parameters, which makes the
  objective non-smooth. `rbcurve` had already avoided the second by pricing without the
  control variate, and the fit now does the same. A third false lead was the test itself:
  holding b fixed while moving rho1 makes the truth unreachable from a start with a
  different rho2, so the start is now built from the true b.
- Bumps of 1e-5 in a knot moved some QMC points across a VIX strike, and the bumped call price
  disagreed with the pathwise derivative by 2%. At 1e-7 they agree. The pathwise derivative is
  the derivative of the smoothed price, which is what least squares should see.
- Gauss-Legendre on the window misses the (u - s)^{H - 1/2} singularity as T -> 0. It only
  matters below about a day; Gauss-Jacobi nodes would fix it if a test ever needs short T.

Next: raise the nu bound and floor rho3, a pathwise Jacobian for the two-factor fit so it
stops taking a quarter of an hour, a second H for the second factor, and the curve fit on
SPX smiles with the same-day VX futures and VIX options.

## 2026-12-01: A pathwise Jacobian for the two-factor rough Bergomi fit, and a second H

Built:

- `rbergomi2.smooth_grad`: price and gradient of the conditional SPX estimator in H, H2, nu,
  eta, rho, chi, rho1, rho2 and the forward variance on every step, from one simulation. The
  price is an average of Black(x, k, w) with x the conditional log forward and w the leftover
  variance, so each parameter goes through dx and dw: dv/dtheta along the path, then
  int dv dM / (2 sqrt v) and int dv. The curve enters as v_t proportional to xi_0(t), so a
  step's log-curve sensitivity is v_t itself.
- dW/dH in the hybrid scheme: the Volterra path is sqrt(2H) times a linear map of the normals
  whose coefficients (2x2 near-field Cholesky, far-field kernel, scheme variance) are analytic
  in H. `_hybrid_coeffs` evaluates them at H + 1e-30 i and the imaginary part is the exact
  derivative (complex step). One extra FFT convolution per factor gives dY/dH.
- `vixmodel.two_factor_smile`: VIX future and smile with their Jacobian on the same Sobol
  points as `rough_two_factor`. Window Cholesky factors are differentiated in H by a central
  difference of the matrices, so no QMC point crosses a strike between bumps. `rough_smile`
  and this share `_smile_grad`, and `SmileGrad` now carries dF.
- `RoughTwoFactor(H2=...)`: the second Volterra process gets its own H, with the eta factor's
  Wick term rho^2 Var(W^1) + (1 - rho^2) Var(W^2). Unset means tied, path for path the old model.
- `joint.fit_rough2(jac="pathwise")` is the default: residuals and Jacobian from one pass,
  memoized on x so least squares does not simulate twice. `rough2_chain` maps the raw
  gradient to the fit's coordinates (tied H gets both H columns, b and rho1 through
  rho2 = b sqrt(1 - rho3_min^2 - rho1^2)). `rho3_min` keeps the spot's own noise above a
  floor with box bounds only. nu and eta bounds went from 6 to 10, rho to +-0.999.
- `rbergomi._vega` is public as `vega`.
- `examples/spx_vix_rough2.py` adds a third fit (H2 free, rho3 >= 0.1).

Checks:

- SPX gradient against CRN central differences at h = 1e-6, all eight parameters and each
  curve piece, to 1e-5 relative (1e-7 to 2e-7 in a scratch run). Gradient prices equal
  `smooth_iv` to 3e-16. Black-Scholes limit: curve sensitivities sum to sigma / 2.
- VIX future and smile Jacobians against bumps to 1e-5, curve columns too; tied H2 leaves the
  law unchanged to 1e-14.
- Split-H variance is still a martingale on 100,000 paths.
- Synthetic: all eight parameters plus two knots from a far start, H2 = 0.3 against H = 0.12,
  to 1e-6 (1e-9 in practice) in 6 s; the same fit by differences took 28 s to reach 1e-6.
- Full suite, ruff clean.

Results:

- 6 Nov two-factor fit, same machine, same code: 75 s and 33 evaluations pathwise against
  328 s and 36 by differences; cost 0.0024689243 both ways, parameters within 1e-4.
- With nu free to 10 it settles at 6.87 (6 Nov) and 6.35 (13 Nov). SPX RMSE 2.96 -> 2.82 and
  1.62 -> 1.53; VIX on 6 Nov 3.5 / 3.3 / 2.5 -> 2.2 / 3.2 / 2.8, 13 Nov 9.7 / 4.5 / 6.9 ->
  9.2 / 4.7 / 7.0.
- rho3 comes out at 0.05 and about 0. With a floor of 0.1 and H2 free: SPX 2.83 and 1.63.
- Free H2: 0.050 vs H 0.052 on 6 Nov, 0.029 vs 0.054 on 13 Nov. No gain in fit.

Notes:

- The first idea for dY/dH was hand derivatives of b*(k, H - 1/2) and the Cholesky entries.
  The complex step needs none of that and gives machine-precision coefficients, as long as
  the 2x2 Cholesky is written out by hand (scipy's complex Cholesky is Hermitian, not
  analytic).
- At rho = +-1 the derivative of sqrt(1 - rho^2) is infinite, which is why rho's box is now
  +-0.999. The nested one-factor fit holds rho = 1, and the rho column is zeroed there.
- Pathwise derivatives degrade as rho3 -> 0: w goes to zero and Black(x, k, w) turns into a
  kinked payoff on each path. The fits did not hit that, but the floor is there for it.
- Romer (2022) found classical two-factor models largely solve the joint problem. Here a free
  H2 makes the second factor rougher, not smoother, but this model's eta factor shares W^1;
  a test of that finding needs a Markovian second factor with its own driver.

Next: the two-factor curve fit in `rbcurve` with same-day VX futures and VIX options, a
non-rough second factor with independent drivers, and the gradient in the C++ core.

## 2026-12-02: Classical two-factor Bergomi on SPX and VIX, with VIX by exact quadrature

Built:

- `bergomi2f.py`: Bergomi's two-factor model (2008) on a forward variance curve, two OU
  factors with their own Brownian motions (correlation rho12), spot correlations rho1 and rho2,
  positive semi-definiteness checked. Exact simulation: the per-step vector (dW, OU innovation
  at k1, OU innovation at k2) has covariance (1 - e^{-(a + b) dt}) / (a + b), one symmetric
  square root per Brownian motion, and `lfilter` runs the AR(1) recursion.
- SPX smiles with the mixed and conditional estimators of the rough models, and
  `smooth_grad`: pathwise gradient in omega, theta, rho12, rho1, the W^perp spot loading and the
  curve on every step.
- `vix_law`: VIX futures and options by a 2D quadrature that splits at the kink. VIX is
  monotone in the inner normal, so for each outer Gauss-Hermite node the strike crossing is
  found by bisection and the inner integral is Gauss-Legendre from there. Axes are rotated onto
  the mean loading so theta = 0 and theta = 1 work too.
- `atm_skew`: the first-order ATM skew in closed form.
- `joint.fit_markov`: joint SPX + VIX + futures fit with the curve knots under the VIX
  windows, any parameter held, rho3 floor like `fit_rough2`. Jacobian: pathwise for SPX, one-sided
  differences on the same seed for k1 and k2, differences of the deterministic quadrature for VIX.
- `rbergomi2.black_otm_sens` made public for reuse.
- `examples/spx_vix_markov.py`: one-factor, two-factor and two-factor rough Bergomi on the
  6 and 13 Nov closes, plus an out-of-sample ATM skew term structure from 7 to 378 days.

Checks:

- E[VIX^2] from the coefficients equals the window average of the curve to 1e-13.
- Quadrature against 2^18 Sobol points: 1e-6. Convergence: 48 nodes against 128 to 1e-12 at
  theta = 0, 0.3 and 1. Before the axis rotation, theta = 0 was off by 1e-4 and the smile wavy.
- rho12 = 1 reduces to the summed-exponential kernel of `bergomi.TwoFactor`: VIX future equal
  to `vixmodel.volterra` to 1e-12, smile within 0.3 vol points (that law has a kinked payoff on
  a Gauss-Hermite grid), SPX smile within Monte Carlo error of `bergomi.smile`.
- First-order skew against Monte Carlo within 5% at omega = 0.2. Pathwise gradient against
  central differences to 1e-6 relative. Synthetic joint fit recovers the parameters to 1e-3,
  and the pathwise and difference fits agree to 1e-4.

Benchmarks (15 VIX calls, error relative to the future):

- Quadrature 16 / 32 / 48 nodes: 1.2e-7 / 1.8e-12 / 4e-16 in 2.5 / 6.2 / 11.8 ms.
- Sobol 2^16 / 2^20: 4.7e-6 / 3.3e-7 in 15 / 252 ms.

Results:

- SPX RMSE, 6 Nov: one-factor 1.25, two-factor 1.65, two-factor rough 2.82. 13 Nov: 1.71,
  3.42, 1.53.
- VIX RMSE, 6 Nov: 39.4 / 21.5 / 20.2, 36.4 / 20.9 / 19.2, rough 2.2 / 3.2 / 2.8. 13 Nov:
  63.1 / 27.5 / 33.4, 53.2 / 31.8 / 25.8, rough 9.2 / 4.7 / 7.0.
- The two-factor classical fit sits at omega = 10, k2 = 0.99 and rho12 = -1 on both days, with
  spot correlations -0.93 / +0.91 and -0.99 / +0.99.
- ATM skew: one-factor within 10% from 42 to 112 days on 6 Nov, rough 30 to 40% too flat from
  14 days on. Classical front end 13 to 36% too steep in the first three weeks.
- Fit times with the pathwise Jacobian: 35 to 42 s one-factor, 107 to 132 s two-factor.

Notes:

- A single exponential of a Gaussian makes log VIX close to Gaussian, so the VIX smile stays
  flat whatever the factors do. The rough model gets its VIX smile from mixing two
  lognormals, not from roughness. The classical fit uses the same split of jobs between the
  factors (one negative, one positive spot correlation) and still cannot bend the smile.
- The first version of the skew test failed by 30%. Common random numbers put the same sample
  skewness into every run, which shows up as a fixed skew offset; subtracting the omega = 0
  run on the same seed cancels it.
- Romer's classical model may well be the mixture form with OU kernels. The thesis PDF is too
  large to fetch, so that is unverified and the README says so.
- k1 and k2 change the step covariance square root, which has no cheap analytic derivative,
  hence differences for those two columns.

Next: the mixture model of `rbergomi2` with OU kernels (the classical counterpart Romer
compared), same two closes; then that model's VIX law by the same split quadrature, which needs
the monotone direction worked out for a sum of two exponentials.

## 2026-12-03: Mixtures of lognormals on OU factors, and a VIX cut that handles both kinks

Built:

- `bergomi2f.MixedBergomi`: Bergomi's mixed model (2008; the two-factor form of Kyakutwika,
  Alfeus and Schlogl 2025), (1 - gamma) E(omega x) + gamma E(omega2 x) on the same OU state x.
- `bergomi2f.OUMixture`: `rbergomi2`'s chi E(nu X1) + (1 - chi) E(eta (rho X1 + rhobar X2))
  with OU kernels and independent drivers, simulated by the same exact OU step.
- `TwoFactorBergomi` split into unit loadings and unit variance, and three model hooks
  (`variance`, `vix_terms`, `grad_terms`), so `terminal`, `smile`, `smooth_iv`, `smooth_grad`,
  `vix_law` and `atm_skew` take any of the three models.
- Pathwise SPX gradients for both mixtures (omega, omega2, gamma, theta, rho12 for the mixed
  model; nu, eta, rho, chi for the OU one; spot loadings and curve for both).
- `VixLaw`: a two-sided cut. VIX^2 is a positive sum of exponentials of linear functions of
  (z1, z2), so it is convex along any line and {VIX > K} is the line minus one interval: find the
  minimum by bisection on the (increasing) derivative, then a root on each side. The inner axis
  is the mean loading if it is monotone, else the bisector of the smallest arc holding all
  loading directions, else the top eigenvector of sum A b b^T.
- `atm_skew` from each model's first-order loadings.
- `joint.fit_markov` takes the two mixtures (names and bounds per model).
- `examples/spx_vix_markov.py` fits all five models on 6 and 13 Nov.

Checks:

- gamma = 0 and gamma = 1 reduce the mixed model to `TwoFactorBergomi` (VIX to 1e-14, SPX
  smile to 1e-13 on the same seed), as do equal vols of vol; chi = 1 and (chi = 0, rho = 1) reduce
  the OU mixture to a one-factor `TwoFactorBergomi`.
- Two-sided cut against adaptive quadrature with the kinks as breakpoints on
  a e^{cz} + b e^{-cz}: 1e-12, including strikes under the VIX floor, where puts are worth 0.
- Both models: E[v_t] = xi(t), E[VIX^2] = window mean of the curve to 1e-13, quadrature against
  2^18 Sobol to 1e-6, VIX future against simulated factors within 3 standard errors. Mixed model:
  tower property E[v_u 1{X1_T > 0}] = E[xi_T(u) 1{X1_T > 0}] to 2%.
- First-order skew against Monte Carlo within 5%, pathwise gradients against central
  differences to 1e-6, synthetic fits recover parameters to 1e-3.
- Old against new cut on `TwoFactorBergomi` where the loadings are monotone: identical to 1e-17,
  same time (26.6 against 27.5 ms for 15 calls at 48 nodes, both measured while a fit was running).

Results:

- 6 Nov: SPX RMSE mixed 2.40, OU mixture 2.92, rough 2.82; VIX 13.1 / 4.3 / 5.2,
  7.0 / 5.5 / 3.9, 2.2 / 3.2 / 2.8 (one exponential: 36 / 21 / 19).
- 13 Nov: SPX 2.49, 2.88, 1.53; VIX 30.0 / 5.3 / 9.4, 21.3 / 4.7 / 7.4, 9.2 / 4.7 / 7.0.
- ATM skew at a week: 1.04 and 0.88 against the market's 1.59 on 6 Nov, 0.76 and 0.54 against
  1.53 on 13 Nov. The OU mixture's skew is under 0.02 from 126 days on, 13 Nov.
- The mixed fit runs k1 and k2 to their lower bounds (1 and 0.01) and rho12 to -1 on both days.

Notes:

- Mixing two lognormals is what bends the VIX smile; the classical mixtures get within a few
  points of the rough model past the first VIX expiry. Roughness still wins the first expiry
  and the SPX skew.
- The two-sided cut fixed an error in yesterday's two-factor numbers. At rho12 = -1 the
  loadings have both signs, and the old one-sided cut was off by 7e-5 (2 VIX vol points) at the
  5-day expiry on 13 Nov. Refit: SPX 3.42 to 3.45, VIX 53.2 / 31.8 to 53.1 / 31.7.
- Near rho = -1 the OU mixture's cone of loading directions closes to a half-plane and
  convergence turns algebraic (rho = -0.99: 1.4e-5, 1.4e-6, 9e-8 at 48, 96, 200 nodes);
  rho = -0.9 is 9e-9 at 48 nodes.
- The OU mixture's synthetic fit has a second basin with the components' roles swapped (cost
  9e-5 against 1e-20); pathwise and difference Jacobians agree there, so it is the objective.
- The Cboe delayed-quotes endpoint now answers with a Cloudflare challenge page (403), so no
  new closes were added; the fits use the cached 6 and 13 Nov sessions.

Next: the mixtures need their SPX skew back. Spot correlation per component (each exponential
with its own spot loading through rho12 < 1), a three-factor OU model with a fast skew factor
plus the mixture, and the mixed fit with k1 and k2 held at a fast and slow pair to see how much
of the skew comes back. Then a data source for new SPX and VIX closes.

## 2026-12-04: A fast skew factor on the OU mixture, and an analytic VIX gradient

Built:

- `nfactor.OUBergomi`: N independent OU factors (rates k, spot correlations rho in the unit
  ball) and a mixture of lognormal terms with weights w and loading rows B. Exact OU
  simulation per factor, `terminal`, `smile`, `smooth_iv` and the first-order `atm_skew`.
- `nfactor.FastMixture`: the OU mixture times E(nu0 X0), a third factor with k0 = 50. Loading
  rows (nu0, nu, 0) and (nu0, eta rho, eta rhobar), weights (chi, 1 - chi).
- VIX law in N factors: rotate to the mean loading (else the top eigenvector of
  sum A b b^T), tensor Gauss-Hermite on the other N - 1 axes folded into the weights, and the
  two-sided convex cut along the inner axis found by Newton from both ends.
- Pathwise SPX gradient through each term's weight and loading row, plus one column per spot
  correlation.
- `vix_grad`: futures and VIX implied vols differentiated under the cut,
  dC = E[1{VIX > K} dVIX^2 / (2 VIX)], with the rotation held fixed, and
  d sigma = (dC - N(d1) dF) / vega. Covers the loading parameters and the curve pieces.
- `joint.fit_fast`: rates held, spot correlations through (rho0, c1, c2) so box bounds stay in
  the unit ball, SPX and VIX Jacobians both exact.
- `examples/spx_vix_fast.py`: OU mixture with rates free, with rates held at 8 and 0.35, and
  the fast mixture, on 6 and 13 Nov.

Checks:

- nu0 = 0 against `OUMixture`: variance on the same factor values to 1e-14 relative, VIX calls
  to 1e-14, first-order skew to 1e-13, MC smiles within 4 standard errors. The fast factor alone
  against the one-factor `TwoFactorBergomi`: VIX to 1e-13, skew to 1e-13.
- E[v_t] = xi(t) on 100,000 paths, E[VIX^2] = window mean of the curve to 1e-13, VIX calls
  against 400,000 exact factor draws within 4 standard errors, 24-node outer grid against
  48 x 48 with 96 inner nodes to 1e-12, calls under the floor equal F - K.
- First-order skew against MC with small vols of vol within 5% (zero-parameter run on the same
  seed subtracted), and the T -> 0 limit sum l_i rho_i / 4.
- Pathwise SPX gradient against central differences on common random numbers: every
  parameter to 1e-9, curve to 1e-7. VIX gradient: futures to 1e-11, vols to 3e-9, curve
  pieces included, and the edge chi = 0 against a one-sided difference.
- Synthetic fits recover nu, eta, nu0 and all three spot correlations to 1e-3 (cost below
  1e-10) and the curve with every loading fixed.

Speed (synthetic fit from the tests, nothing else running except one other session's example):

- VIX law, 3 factors, 12 strikes: 0.50 s with 64-step bisection, 0.30 s with Newton.
- One VIX gradient pass, 8 strikes: 0.53 s, against 3.3 s for the nine bumped laws.
- Fit with rho and chi fixed: 20.7 s with bumps, 6.7 s analytic, 6 evaluations each. Every
  parameter and the curve free: 99.7 s against 15.8 s, 13 evaluations each, same cost.

Results (four SPX and three VIX expiries, rho3 >= 0.1):

- 6 Nov: SPX RMSE 2.92 rates free (yesterday's number reproduced), 2.41 held, 1.54 fast. VIX
  7.0 / 5.5 / 3.9, 14.4 / 4.0 / 2.0, 13.5 / 3.3 / 2.1. ATM skew at 7 / 31 days 0.88 / 0.49,
  1.10 / 0.54, 1.94 / 0.95 against the market's 1.59 / 1.14. Fast fit: nu0 10.2, rho0 -0.70.
- 13 Nov: SPX 2.88, 3.10, 2.91; VIX 21.3 / 4.7 / 7.4, 28.3 / 5.2 / 7.3, 26.7 / 4.5 / 6.3; skew at a
  week 0.54, 0.59, 0.83 against 1.53. Fast fit: nu0 5.9, rho0 -0.32, and the same point when
  started from the 6 Nov parameters.

Notes:

- On 6 Nov the fast factor gives the best SPX fit of any model here that also gets the 40 and
  70 day VIX smiles within a few points. The 5-day VIX smile still misses by 13.5 points.
- On 13 Nov the 5-day VIX expiry (21 to 28 points off under every classical fit) fights the
  fast factor, and the fit settles for a weak one. nu sits on its bound of 10 and rho on -1 in
  the fast fits, so the loading parameterization is too tight.
- Folding the outer nodes into the weights makes the inner problem one-dimensional per node,
  so the cut, the price and the gradient share one loop over strikes.
- Cboe's delayed-quotes endpoint still answers 403 with a Cloudflare page. No free, keyless
  source of SPX and VIX option closes turned up (DataShop and the EOD vendors are paid), so the
  fits stay on the two cached sessions.

Next: profile k0 over a grid (20 to 250) and free it, widen the loading bounds, put the same
fast factor on the two-factor rough model as a control, and port the two-factor models onto
`nfactor` so every Markov model shares one simulator and one VIX law.

## 2026-12-04: Joint carry fit, SPX box rates and the year-end turn

Built:

- `carry.box_rate`: weighted regression of C - P on K for European chains, giving the
  box-spread discount factor, the forward and an error bar scaled by the residual variance.
- `carry.fit_nelson_siegel` (decay picked on a grid) and `carry.fit_forward_curve`,
  piecewise-constant forwards fitted by linear least squares on r T, so a bucket can hold
  the year-end turn.
- `carry.forwards` / `forward_jacobian` / `fit_forwards`: the forward of every expiry as
  S e^{C(T)} minus the dividends grown from their ex-dates, with C the rate integral minus a
  piecewise-constant borrow. Unknowns are the per-ex-date dividends, the borrow per bucket
  and optionally the spot, each with a Gaussian prior; Levenberg-Marquardt with the
  analytic Jacobian, covariance from the Gauss-Newton Hessian.
- `carry.fit_chain`: per-expiry lattice forwards (`implied_forward`), then the joint fit,
  then the fitted dividends and spot go back into the lattice until both stop moving.
  `chain_slices` picks the strikes nearest the forward per expiry.
- `dividends.european_equivalent` (lattice American minus lattice European at the implied
  vol) and `implied_carry`; `surface.smile` and `american_forward` take a `divs` schedule.
- `dividends._root` pulls a bracket end back in when no strike inverts there, which used
  to abort KO's 434-day expiry.
- `examples/carry_term.py`, `docs/img/carry.png`.

Checks:

- Box rate exact on Black-Scholes quotes (1e-12); on 400 noisy chains the z-scores have
  sd 0.85 to 1.15 and mean under 0.15.
- Jacobian against central differences to 1e-7. Noiseless forwards return dividends and
  borrow to 1e-5; a 0.7% stale spot comes back to 1e-5 when the spot is free and pushes the
  first borrow bucket up by more than 500 bp when it is not. On 300 noisy sets every
  parameter's z-score has sd 0.8 to 1.2 and the mean chi-square is N - p.
- End to end on American quotes from the lattice (dividends 0.9 and 1.1, borrow 60 bp,
  starting from a prior of 1.0 each): 1e-5 on the dividends, 3e-7 on the borrow, the error
  falling about tenfold a pass.
- `american_forward` with the schedule recovers a discrete-dividend lattice forward to 1e-8,
  where the flat-yield version is 0.15 off.

Results:

- SPXW 13 Nov: box over bills by 41 to 65 bp. Expiries to 22 Dec price near 4.3%, from
  24 Dec near 4.8%. Forwards 4.43% / 6.88% across 23 to 31 Dec / 4.67 to 5.22%; chi-square
  330 against 701 for Nelson-Siegel.
- SPY 17 Nov close (snapshot spot is an after-hours 737.42): implied spot 732.256 +- 0.014
  against the 732.44 close. Borrow on box rates +0.2 / -43 / -7 bp over 0-3m / 3-6m / 6m+,
  on bills -55 / -72 / -85. The flat yield jumps from 24 to 196 bp at the 18 Dec expiry,
  and flat-yield forwards are off by 0.9 to 1.6 at the seven expiries that fall on ex-dates.
- Eight payers on 13 Nov: borrow past six months -22 to +39 bp on box rates, -20 to -80 bp
  on bills. KO's 30 Nov dividend implied at 0.715 +- 0.032 (paid 0.53 on 1 Dec), MRK's Dec
  1.05 +- 0.12 against 0.85, JNJ's 24 Nov 1.46 +- 0.13 (paid 1.34). XOM: implied spot 0.6%
  under the quote with +136 bp front borrow.
- The example takes 41 minutes; nearly all of it is lattice inversion inside the passes.

Notes:

- The forward from parity hardly depends on how carry is split, so the expensive lattice
  step only has to produce one number per expiry; the split happens in a cheap linear-ish
  fit, and the lattice is only re-run because the early-exercise premium moves with the
  dividend dates.
- Dividend and borrow are separable only across expiries: an expiry with no ex-date in
  between pins the borrow, each ex-date between two expiries pins one dividend. With one
  expiry they are the same number, which is why the per-expiry table could not tell KO's
  December dividend from borrow.
- The spot and the front borrow trade off like 1/T, so the spot needs the shortest expiry;
  a week out is enough on these chains (sd 1 to 30 cents).

Next: the turn in the rate curve belongs in every SPY fit (the SVI and rough Bergomi
surfaces still discount at bills), a speedup of the lattice inversion (it is the whole
runtime), and the per-name schedules from declared dividends where they are announced.

## 2026-12-04: The dividend lattice in C++, warm-started inversion, SPY at box rates

Built:

- `cpp/src/spline.cpp`: not-a-knot cubic spline with the same boundary rows as scipy's
  `CubicSpline`, solved by one tridiagonal sweep.
- `cpp/src/divlattice.cpp`: `DividendLattice`, a port of `dividends.price` (event-aligned
  grid, exact-martingale trinomial step, spline at each ex-date, 161-point lognormal
  expectation across the dividend, American, European and Bermudan). The spline is read at
  increasing points per node, so the interval lookup walks forward instead of searching.
  Strikes run on `parallel_for`; inputs are checked before the threads start so a bad vol
  throws on the calling thread.
- `vl_dividend_lattice` in the C ABI (ABI 10), `core.dividend_lattice`, and
  `backend`/`threads` on `dividends.price`. `core` imports `Heston` only for typing now,
  which broke an import cycle once `dividends` needed `core`.
- `implied_vol(guess=...)`: one run at the guess, one 1.2 Newton steps past it with a
  Black-Scholes vega on the escrowed spot, the full range only for strikes that fail to
  bracket, then Illinois. `implied_borrow` and `implied_dividend` keep the last vols as the
  next guess; `_root` caches g so brentq does not price the bracket ends again.
- `implied_borrow(q0, width)`, `fit_chain(backend)`: passes after the first start within
  50 bp of the previous borrow. `backend` also goes through `surface.smile`,
  `american_forward` and `de_americanize`.
- `carry.box_rates(chain)`, moved out of the carry example.
- `examples/lattice_speed.py`, `examples/spy_discount.py`, `docs/img/spy_discount.png`.

Checks:

- C++ against numpy: 1.5e-15 relative at worst over calls and puts, American, European
  and Bermudan, 19 strikes; the dividend-bigger-than-the-stock case agrees too.
- GoogleTest: the spline reproduces a cubic on uneven knots to 1e-12 and its error falls
  by 13 to 19 when the knots double; the lattice converges to Black-Scholes without
  dividends (2e-4 at 1,600 steps), satisfies parity with dividends to 2e-3 at 800, gives
  Cosma et al.'s 7.180 / 18.526 / 34.033 to 1.5e-3, the call without dividends is never
  exercised (1e-10), the Bermudan put sits between European and American, and the
  Bermudan call equals the American one when its dates include the ex-date (the only time
  a call is exercised; gcc and the local build first disagreed on which way the last bit
  fell, so the test now says equal to 1e-9).
- Warm starts land on the cold answer to 1e-7 from guesses of 0.05, 0.3, 2.5 and 9.0; a
  guess 0.2 vol points off halves the lattice runs. The borrow from a narrow start 230 bp
  away matches the default to 1e-7. `fit_chain` on cpp matches numpy to 1e-9 in F and
  takes the same passes.

Results:

- Borrow solve on a six-strike chain: 130 lattice runs and 1,710 ms before, 60 runs and
  785 ms on numpy, about 100 ms on one C++ thread, 46 ms on sixteen.
- `examples/carry_term.py`: 41 minutes before, 77 seconds now, every printed number the
  same (KO 0.715 +- 0.032, MRK 1.049 +- 0.122, SPY spot 732.256 +- 0.014, SPY borrow +0.2 /
  -43.1 / -7.0 bp).
- SPY 17 Nov close, smiles three ways. Box rates instead of bills raise ATM vol by 0.001
  vol points at 8 days, 0.06 at 300 and 0.16 at 794 (a higher rate undiscounts the same
  premium into more forward value, about dr T of it). Discrete dividends instead of a
  yield change nothing before the 18 Dec ex-date, take 0.41 off the 18 Dec ATM vol, 0.12 to
  0.15 off 60 to 100 days, and agree within 0.08 past 120. Forwards move 0.9 to 1.6 on the
  seven expiries that fall on an ex-date. SVI RMSE is the same for all three (0.544 to
  0.559 median).

Notes:

- The lattice port was checked against numpy rather than against a second derivation,
  which only works because the numpy lattice already had its own checks (Cosma, LSM
  interval, Gauss-Hermite European). Agreement to 1e-15 needs the same spline, boundary
  rows included; a natural spline would differ by its interpolation error.
- Most of the speedup is the C++ (8x on one thread). The warm start and the cache are
  about 1.4x each, and the threads 2 to 3x for six to eight strikes; pricing calls and puts in
  one call, or expiries in parallel, would be the next factor.
- The 161-point expectation is the inner loop now (three dividends cost five times the
  plain tree). Dropping the points past 6 sd would change prices around 1e-9, so it stays.

Next: carry the box curve and the fitted dividends into the SPY SVI, eSSVI and rough
Bergomi fits themselves (this run only compared smiles), warm starts inside
`american_forward`, and declared dividends as tight priors where they are announced.

## 2026-12-04: Skew-stickiness ratio, exact and first order, and a profile of the fast rate

Built:

- `ssr.first_order(kernel, T)`: Bergomi's order-one SSR for a flat curve,
  T int K / int (T - u) K, for any kernel.
- `nfactor.ssr_first_order`: the same with the model's own forward variance curve. Inner
  integrals int_t^T xi(u) e^(-k (u - t)) du exact on each linear segment of the curve, swept
  backwards with `lfilter`, so a rate of 250 costs nothing extra.
- `nfactor.Shocked` and `nfactor.shock`: the model started from a factor state h, which adds
  h_i e^(-k_i t) to each factor path.
- `nfactor.ssr`: the model's own SSR. beta is the derivative of the ATM implied vol along a
  shock h = e rho (Cov(dX_i, d ln S) / Var(d ln S) = rho_i / sqrt(v0)), the skew a central
  difference in log strike, both on common random numbers through the conditional estimator.
  Two control variates on the same paths: the flat model (skew exactly 0) and the model with
  loadings scaled by 1e-3, whose Monte Carlo first-order part is swapped for the analytic one.
- `ssr.beta`: OLS of daily index changes on SPX log returns over a date window, with its
  standard error. `ssr.smile_skew` and `ssr.skew_at` for the market skew at the index
  maturities.
- `examples/spx_ssr.py` (market SSR from VIX9D to VIX1Y against the SPX skew, both models
  fitted on 6 and 13 Nov, 8 seeds each) and `examples/spx_vix_k0.py` (k0 at 20, 50, 100, 250).

Checks:

- Power law u^(H - 1/2): first-order SSR = H + 3/2 at every maturity to 1e-7 (H = 0.05 to
  0.5). Exponential kernel: 2 at T -> 0, kT (1 - e^(-kT)) / (kT - 1 + e^(-kT)) at T = 100.
- `ssr_first_order` against the kernel formula for the fast mixture and for Bergomi's
  one-factor kernel to 1e-6; its skew against `atm_skew` on a flat curve to 1e-6; on a
  rising curve, beta and skew against `dblquad` to 1e-6.
- A shock on a single-term model equals the unshocked model on the curve
  xi(u) exp(b . h e^(-k u)), same seed, to 1e-12. Zero shock changes nothing.
- Exact SSR against first order at small vol of vol (scale 0.1 and 1 of a moderate
  two-factor model) to 5e-3. Fast mixture: two seeds within 5%, first order within 6%.
- `ssr.beta` recovers an exact linear relation to 1e-10 and a noisy one within 4 se on a
  window of every other day.

Findings on the estimator:

- Without control variates, the skew from two seeds of 40,000 paths differs by 12% on the
  moderate model, and the offset scales with the vol of vol (the sample skewness effect from
  2 Dec). The first try at the fast mixture showed SSR 2.29 against 1.77 first order at a
  week; that was this noise. With both control variates: 0.3% seed spread, under 3% on the
  fast mixture. The first-order swap also removes the left-point bias of the first-order
  term (2.5% on beta at 64 steps).
- At the fitted nu = 10 the variance is so heavy-tailed that one seed of 25,000 to 200,000
  paths still moves the 60-day skew by 30%, at any step count from 128 to 2048. beta is stable
  to 2%. Hence 8 seeds of 50,000 paths and error bars in the example.

Results:

- Market SSR (beta / mean skew of 6, 13 and 17 Nov) at 9 / 30 / 93 / 184 / 365 days: 1.72 /
  1.63 / 1.58 / 1.53 / 1.27 over one year, 1.76 / 1.68 / 1.74 / 1.70 / 1.60 over two, 1.23 /
  1.24 / 1.39 / 1.39 / 1.32 over five; standard errors 0.03 to 0.08.
- 6 Nov fast mixture, exact: 1.67 / 1.54 / 1.55 / 1.54 / 1.49 (first order 1.78 / 1.58 / 1.36 /
  1.23 / 1.16). Two factors without the fast one: 1.96 / 2.05 / 2.11 / 1.85 / 1.56.
- 13 Nov: 1.88 and 2.13 at 9 days; past 60 days the fitted skews are about 0, so no ratio.
- k0 profile, cost at 20 / 50 / 100 / 250: 0.0093 / 0.0084 / 0.0083 / 0.0101 on 6 Nov and
  0.0266 / 0.0263 / 0.0269 / 0.0287 on 13 Nov. SPX RMSE 2.14 / 1.54 / 1.72 / 2.12 and
  3.10 / 2.91 / 2.67 / 3.53. nu0 reaches its bound of 20 at k0 = 100 on 6 Nov and at 250 on
  both days.

Notes:

- The fast factor is what brings the model's SSR down from 2 to the market's 1.5 to 1.7 on
  6 Nov; it was added for the short skew, so this is a second, independent check passing.
- First order is fine to a month and then 0.2 to 0.65 too low at these vols of vol.
- The market number depends on the window more than on the noise (1.6 to 1.75 for two years,
  1.2 to 1.4 for five), and the indices are variance-swap vols, equal to ATM vol only at order
  one. A daily ATM vol series would settle it; the cached chains are three closes.
- k0 = 50 stays: the cost is flat from 50 to 100, worse at both ends, and the bound on nu0
  binds above 100.

Next: SSR for the rough and two-factor rough models (Friz and Gatheral's affine formula for
the rough Heston check), a daily ATM vol series from the snapshot job so the market SSR uses
ATM vols, and a lower-variance skew estimator for nu near 10 (conditional on the integrated
variance, or QMC on the factor draws).

## 2026-12-05: Exact SSR for affine models, rough Bergomi by Monte Carlo

Built:

- `exponents(u, T)` on `Heston`, `RoughHeston`, `RoughHestonXi` and `LiftedHeston`: the log
  characteristic function and its derivative along the forward variance shock, D psi. For
  Heston that is nu D; for the rough and lifted models it is nu h(T), the Riccati solution the
  Adams and lifted schemes already compute, because h = kappa * g / nu with kappa the
  Mittag-Leffler resolvent kernel. `cf` is now exp of the first part.
- `ssr.affine`: Friz and Gatheral's characteristic-function SSR, returning ratio, beta, skew
  and ATM vol. Gauss-Legendre on 32 geometric panels in u, cutoff by doubling until |phi| is
  below 1e-13, and a hard stop if |phi(u - i/2)| exceeds 1.
- `rbergomi.ssr_parts` and `ssr_first_order`: analytic first-order beta and skew of rough
  Bergomi on any curve, the singular inner integral exact cell by cell.
- `rbergomi.shock` and `rbergomi.ssr`: the exact Monte Carlo SSR. A move in W at time 0
  multiplies xi(u) by exp(e eta sqrt(2H) u^(H - 1/2)); the cell average of the kernel stands in
  for its value on the left-point grid. Same two control variates as `nfactor.ssr`.
- `examples/spx_ssr_rough.py` and `docs/img/spx_ssr_rough.png`.

Checks:

- Heston beta against rho nu d sigma / d v0 from bumped COS prices, skew against strike bumps,
  both to 1e-5. Rough Heston at H = 1/2 equals Heston to 2e-6.
- Resolvent identity (kappa * g)(T) = nu h(T) by quadrature with the Mittag-Leffler kernel,
  1e-5 at lambda = 2. Rough skew against strike bumps to 1e-4.
- Short end of rough Heston: gap to H + 3/2 of 0.018 at T = 1e-5 down to 0.0017 at 1e-10,
  shrinking like T^(2H). nu -> 0 gives `ssr.first_order` of the resolvent kernel within 2e-4.
  Lifted Heston converges to it (0.093, 0.017, 0.004 at 10, 40, 160 factors).
- Rough Bergomi first order: H + 3/2 flat, closed-form skew to 1e-5, a rising curve against
  nested quadrature to 1e-5, shock cells integrate the kernel to 1e-12, Monte Carlo at
  eta = 0.03 equals first order to 2e-3, two seeds at eta = 1 within 5%.

Found along the way:

- Uniform Gauss-Legendre panels on [0, cutoff] resolve the skew and beta integrals but not the
  ATM price: its integrand is a Lorentzian of width 1/2 at u = 0, and the ATM vol at T = 0.01
  came out 0.065 instead of 0.200 while the ratio was right (the prefactor cancels). Geometric
  panels fixed it.
- A lifted model with too few steps produces a Riccati solution that is enormous but finite,
  with a hugely negative real part, so the cutoff test passed on garbage. |phi(u - i/2)| <= 1
  holds for any martingale, so that is now the check.
- The rough Heston short end converges to H + 3/2 slowly: 1.63 at T = 1e-4 for H = 0.1.

Results (6 / 13 / 17 Nov, maturities 9 / 30 / 93 / 184 / 365 days):

- Rough Heston: 1.82 / 1.83 / 1.80 / 1.71 / 1.57, 1.87 / 2.09 / 2.02 / 1.90 / 1.69,
  1.73 / 1.81 / 1.85 / 1.79 / 1.70, with fitted H 0.32, 0.45 and 0.25. The fit does not pin H.
- Rough Bergomi (H 0.105 to 0.129, 0.30 to 0.39 vol points): 1.70 / 1.72 / 1.76 / 1.78 / 1.83,
  1.71 / 1.74 / 1.87 / 1.99 / 2.17, 1.69 / 1.67 / 1.65 / 1.64 / 1.68, standard errors 0.02 to
  0.11. On 17 Nov it is within 0.1 of the 2-year market ratio everywhere.
- Exact rough Bergomi sits 0.06 to 0.17 above its first order on 17 Nov.
- Same 17 Nov rough Heston parameters on other curves: flat 1.83 at 30 to 60 days, rising
  (0.6 to 1.4 times the level over a year) 1.95, falling 1.77. The fitted stepped curve makes
  the ratio wiggle between 1.72 and 1.85.

Notes:

- The ratio formula only needs the two integrals int Re[D psi phi] / (u^2 + 1/4) and
  int u Im phi / (u^2 + 1/4); the e^(w/8) and sqrt(2 / (pi T)) cancel. Beta and skew are kept
  separately anyway, since the tests check each against bumps.
- The rough Bergomi skew is still the noisy part: 6% to 8% between seeds at eta = 1.5 and
  20,000 paths.

Next: the SSR of the two-factor rough model (not Markov in the curve, so the shock has to go
into both Volterra drivers), a lower-variance skew estimator (QMC on the Brownian draws or
conditioning on integrated variance), and the market SSR from daily ATM vols once the snapshot
job has enough closes.

## 2026-12-05: LSV particle calibration in the C++ core, and Muguruza's kernel-free estimator

Built:

- `cpp/src/lsv.cpp`: the Guyon and Henry-Labordere particle calibration of Heston-based LSV.
  One `std::barrier` cycle per time step: threads regress V on X over their chunks of 4,096
  particles, the completion function sums the chunk accumulators and builds the leverage
  row on 401 points, then threads move their particles (QE variance, central scheme for X)
  and gather chunk statistics and tail candidates for the next step. `lsv_paths` reprices
  with a stored leverage and keeps every n-th step. `conditional_mean` exposes the
  regression on its own.
- Two regressions behind one scatter loop: the quartic kernel, and the conditional Gaussian
  estimator of Muguruza (2019) with an optional width floor sqrt(s^2 + h0^2).
- `cpp/bench/bench_lsv.cpp`: ns per particle step on a synthetic SPY-like case.
- C API `vl_conditional_mean`, `vl_lsv_calibrate`, `vl_lsv_paths` (ABI 11) and the ctypes
  wrappers in `core.py`.
- `lsv.py`: `estimator="kernel" | "conditional"` and `smooth` on `calibrate`, the numpy
  `gaussian_mean`, `move` returning the conditional mean and width of each particle, and
  `backend="cpp"` on `calibrate` and `paths`. The cpp path tabulates the local variance at
  every step midpoint on 801 strikes and fills cells where it is not finite (Heston's
  Fourier local variance underflows far out) from the nearest finite strikes.
- `examples/spy_lsv_fast.py` and `docs/img/spy_lsv_fast.png`. `examples/spy_lsv.py` now loads the
  7 November snapshot by name: the newest cached snapshot (18 November) has an expiry with
  fewer than five usable strikes and the SVI fit raised.

Checks:

- C++: both regressions against brute force to 1e-13, NaN where no particle is in reach,
  clamped grid lookups, leverage exact (1e-12) when the variance is deterministic, Black-
  Scholes marginals from a flat local vol under a vol-of-vol 0.8 base for both estimators,
  identical bits for 1 and 5 threads, an exact Gaussian for constant leverage, and input
  validation. 15 new tests.
- Python: C++ regressions equal numpy to 1e-12; the conditional estimator against the
  generalized inverse Gaussian posterior (V ~ Gamma(3, 75), X | V ~ N(0, V), mean
  sqrt(b / a) K_{p+1}(sqrt(ab)) / K_p(sqrt(ab))) to 0.5% at five strikes; numpy and C++
  calibrations both reprice the SSVI smile within 0.25 vol points with a martingale forward;
  a Heston target gives leverage within 0.03 of 1 for both estimators; C++ and numpy paths
  price the same up-and-out within 4 standard errors. 20 new tests.
- Tail quantiles: a debug build compared every step's grid bounds with a full sort; lower
  bounds matched exactly, upper ones to 1e-15 (rounding of the mirrored position), and the
  exact fallback ran only on the first steps.

Found along the way:

- Muguruza's estimator is unbiased in numerator and denominator, but the weights are 1/s with
  s proportional to sqrt(vbar). With a vol of vol of 0.8 (Feller ratio 0.22) a flat 20% local
  vol came back 1.26 vol points low at the money; at vol of vol 0.3 (Feller satisfied) it was
  within 0.01. Particles near zero variance have spikes so narrow that a typical sample
  misses them, so E[V | X] comes out high and the leverage low. A floor of 0.1 h on the width
  (h the kernel bandwidth) removes it: 0.04 at the money at 100 steps over six months against
  0.02 for the kernel, with the same wing errors for both (+0.27 at the 85% put, -0.15 at the
  115% call). The floor is a Gaussian kernel applied to the conditional density, the
  Rao-Blackwellized version of a Gaussian kernel regression.
- The first C++ version ran at 57.3 ns per particle step on one thread (kernel) and 103
  (conditional). Ziggurat normals in the QE draw instead of `ndtri`: 55.1. `nth_element`
  instead of `partial_sort_copy` for the chunk tails: 51.6. Then filtering tail candidates
  against the previous step's 0.2% quantiles, a stored reciprocal in the grid lookups, two
  fewer divisions in the QE step and `sqrt` instead of `std::hypot`: 34.1 and 65.9. On 16
  threads the SPY-like case went from 3.0 s to 1.8 s in the benchmark.
- A first timing at one thread split the remaining work as 28% regression, 22% tail
  selection and 50% particle moves.

Results (SPY 83-day expiry, 7 November snapshot, 32 steps a day, 1,888 steps, 200,000
particles, Heston base v0 0.060, kappa 8.6, theta 0.050, xi 2.20, rho -0.76, Feller 0.18):

- Calibration: numpy 65.0 s; C++ kernel 12.7 s on one thread, 2.7 s on 16; conditional 21.5 s
  and 3.9 s. A rerun while the test suite used the CPU: 78.2, 15.8, 3.0, 27.3 and 4.5 s.
- Vanillas at 90/95/100/104% strikes, mean of six calibrations: kernel -0.002 / +0.003 /
  -0.009 / -0.060 vol points, conditional -0.033 / -0.028 / -0.035 / -0.052, conditional
  without the floor -0.849 / -0.919 / -1.019 / -1.147.
- Up-and-out call K = S, U = 1.08 S, daily fixings, mean (sd) over six calibrations at 25k,
  50k, 100k, 200k, 400k particles: kernel 15.360 (0.117), 15.324 (0.074), 15.278 (0.049),
  15.217 (0.044), 15.194 (0.033); conditional 15.116 (0.130), 15.126 (0.077), 15.125
  (0.055), 15.097 (0.045), 15.106 (0.036); no floor 16.173 at 200k.

Notes:

- The kernel's barrier price still moves at 400,000 particles, consistent with an O(h^2)
  bias and h proportional to n^(-1/5). The conditional price is flat from 25,000. The
  seed-to-seed spread is the same for both, so the gain is in bias.
- Results do not depend on the thread count because each chunk owns its stream and its
  accumulators, and the completion function reduces them in chunk order.
- The QE draw in C++ uses a ziggurat normal for the quadratic branch and a uniform only for
  the exponential branch. Same law as numpy's inverse-CDF draw, different numbers, so C++ and
  numpy agree in distribution, not path by path.

Next: LSV on a rough Bergomi base (the conditional estimator only needs the one-step
Gaussian, so it carries over), the mixing fraction fitted to one-touch prices, and a
bandwidth for the floor chosen from the conditional widths at each step instead of a fixed
tenth of the kernel's.

## 2026-12-05: LSV on a rough Bergomi base, hybrid and lifted, in numpy and C++

Built:

- `rlsv.py`: particle calibration and path simulation for LSV with rough Bergomi as the
  stochastic part. Two variance sources behind one iterator of (V, dW) per step: the hybrid
  scheme (`drivers`, the full variance matrix by FFT per chunk of 20,000 paths, float32) and a
  Markov lift (`lift`, `lifted`) with n exponential factors from `rough_heston.kernel_fit`,
  rescaled from the fractional kernel to sqrt(2H) t^(H - 1/2). Kernel and conditional
  estimators both reuse `lsv.leverage_slice`.
- The lifted step is exact: dW and the n Ornstein-Uhlenbeck increments are drawn jointly from
  their (n + 1)-square covariance, square-rooted once by `eigh` (Cholesky fails: the slow
  nodes give columns that are almost equal to dt over a short step), and V(t) uses the closed
  form Var Y(t) = c' G(t) c, so E[V(t)] = xi(t) exactly.
- C++: `lsv_calibrate` and `lsv_paths` became templates over a model policy (`factors()`,
  `v0()`, `rho()`, `stepper(i, dt)`), with Heston QE and the lifted step as the two policies.
  The particle state grows by n doubles per particle. New `rlsv_calibrate` / `rlsv_paths`,
  C API `vl_rlsv_calibrate` / `vl_rlsv_paths` (ABI 12), `core.rlsv_*`, and
  `rlsv.calibrate(..., lf=..., backend="cpp")`. Python passes drift, weights, decays and the
  covariance root; C++ only marches particles. `lsv.lv_table`, `from_uniform` and
  `to_uniform` came out of the Heston path so both modules share them.
- `examples/spy_rough_lsv.py` and `docs/img/spy_rough_lsv.png`; `bench_lsv` times the lifted
  model at 4 and 8 factors next to Heston.

Checks:

- Gyongy test: E[V | X] from 200,000 independent `rbergomi.simulate` paths as the target
  local variance gives leverage with |mean - 1| < 0.01 and RMS < 0.03 at four slices for both
  estimators (measured RMS 0.006 to 0.023 over two seeds), and the up-and-out call prices
  like plain rough Bergomi within 4 standard errors.
- eta = 0 lands on the local-vol PDE barrier; the rough base without leverage is 1.1 to 3.2
  vol points under the SSVI target at five strikes, and with it the smile is repriced within
  0.3 vol points (kernel, conditional, lifted and C++).
- Lifted drivers: E[V] = xi, E[V^2] = xi^2 exp(eta^2 Var Y) within 1% at 400,000 paths, and the
  cross moment E[V(t + dt) dW(t)] equal to xi eta sum_j c_j (1 - e^(-x_j dt)) / x_j
  (0.003452 against 0.003445 to 0.003470, standard error 0.000019). Var Y(T) of the lift
  converges to T^(2H) as factors go 2, 4, 8 (14%, 4%, 0.6% off at H = 0.1, T = 0.5).
- C++: deterministic variance gives leverage 1 to 1e-12, a flat local vol gives Black-Scholes
  calls within 4 standard errors and a martingale forward, 1 and 4 threads give identical
  bits, bad lifts and non-uniform grids throw. 7 new gtest cases, 148 in all.
- Benchmark after the template refactor: Heston 34.8 and 66.3 ns per particle step (kernel,
  conditional) against 34.1 and 65.9 before, so the policy indirection cost nothing.

Results (SPY 7 November 2026, 83-day expiry, daily fixings on calendar days):

- Rough Bergomi on seven expiries from 7 to 90 days: H 0.110, eta 2.96, rho -0.90. Heston on
  the same surface: v0 0.060, kappa 8.6, theta 0.050, xi 2.20, rho -0.76. The 8-factor lift is
  0.39% off in Var Y(T).
- Hybrid against lift at 4 steps a day, full rough base: up-and-out 14.480 (hybrid), 14.504,
  14.493, 14.465 (2, 4, 8 factors), standard error 0.028; down-and-out put 1.969, 1.833, 1.931,
  1.996 (0.012). C++ lift 1.1 to 2.0 s, numpy hybrid 59.7 s.
- At 32 steps a day: up-and-out 12.01 to 15.07 on Heston and 11.99 to 14.83 on rough across
  mixing fractions 0 to 1; down-and-out 2.24 to 1.87 and 2.23 to 1.81 with a minimum of 1.743
  at 0.75 on rough; forward-start ATM vol (day 41 to expiry) 17.57 to 14.69 and 17.54 to
  14.06. Vanillas within 0.11 vol points everywhere.

Found along the way:

- At 4 steps a day the full rough base left the 104% call 0.37 to 0.46 vol points rich under
  both the hybrid and the lift. With eta near 3 and H near 0.1, V is lognormal with log
  variance around 6 by expiry, and a left-point Euler step over a quarter day is too coarse
  for that. At 32 steps a day the same calibration is within 0.04 at that strike.
- The first version of the Gyongy test asked for |L - 1| < 0.04 at every grid point and failed
  at 2 of 21 points: the target is itself a kernel estimate from 200,000 paths, and its noise
  at 1.5 sd is 4 to 8%. Testing the mean and RMS deviation per slice measures what matters (a
  sign error in rho or a wrong conditioning would move the mean).
- The running example held the core DLL open, so the C API was compiled and tested as an
  object and through gtest until it finished. The C++ particle march for the hybrid scheme
  would need the whole variance matrix in memory (4 GB for the SPY case at 32 steps a day),
  which is why the C++ path runs the lift only.

- The rough base's down-and-out minimum is real: three more seeds at fractions 0.625, 0.75,
  0.875 and 1 average 1.766, 1.743, 1.762 and 1.823, each within about 0.01 across seeds.

Next: why the rough down-and-out turns up past 0.75 (the leverage surface near the barrier
at each fraction), the per-step floor bandwidth for the conditional estimator from the
particles' conditional widths, a triangular square root of the lifted step covariance (pivoted
Cholesky) to halve the 116 ns step, and the lift's weak error on barriers as the factor count
and H vary.

## 2026-12-06: LSV follow-ups: pivoted lifted step, fused barrier Greeks, one-touch targets, width floor

Built:

- `rlsv.pivoted_cholesky`: a pivoted Cholesky factor of the lifted step covariance that pivots
  on remaining variance relative to each coordinate's own variance and stops at 1e-12 of it.
  Rows stay in the original order, so the row pivoted j-th has j + 1 nonzeros. `lift_arrays`
  uses it in place of the eigendecomposition root, and the numpy lift draws only as many
  normals as the factor's rank.
- The C++ lifted stepper reads each root row's length from its trailing zeros and draws as
  many normals as the longest row. Any root works; a dense one costs what it did before.
- `Watch` in the C++ calibration and `monitor=k, carry=...` in `lsv.calibrate` and
  `rlsv.calibrate` (both backends): the terminal log-spot and the running minimum and maximum
  over the fixings, with the carry added so barriers are in spot terms. The C ABI goes to 13.
- `floor="width"`: the Gaussian width floor of the conditional estimator as a multiple of the
  RMS conditional width of the step, next to the Silverman one.
- `examples/spy_lsv_touch.py`: the mixing fraction fitted to vanna-volga one-touches on the
  SPY 83-day expiry for Heston and rough bases, and Greeks of a down-and-out put and a
  one-touch by bump and recalibration with and without common seeds.
  `examples/lsv_floor.py`: the two floor rules on a Feller-failing Heston target.
- `bench_lsv` builds the real step covariance of a geometric lift and times a dense root
  against the pivoted one.

Checks:

- The pivoted factor reproduces the step covariance to 1e-13 of the largest variance and
  every correlation to 1e-10, at 4 and 32 steps a day; a rank-3 5x5 covariance stops at
  rank 3; dW is pivoted first.
- Rough LSV repricing Black-Scholes now runs with a triangular and with a rotated dense root,
  both estimators (4 gtest cases in place of 2).
- Watched particles equal `paths` with the calibration seed bit for bit: gtest for Heston
  with both estimators, Python for Heston on numpy and C++ and for the lift on C++. With
  `carry` the end shifts by exactly carry T. A fused up-and-out price matches fresh paths on
  another seed within 4 standard errors.
- The width floor fixes the Feller-failing ATM call like the Silverman one does, and the
  numpy leverage slice with it equals the Gaussian mean at the RMS width to 1e-12. The Heston
  unit-leverage test runs for the width floor too. 153 gtest cases, full pytest suite green.

Benchmarks (`build/bench_lsv`, 1,888 steps, 200,000 particles, conditional estimator, old
binary and new on the same machine, back to back):

- 8 factors, one thread: 115.9 ns per particle step (old, dense root), 116.9 (new, dense),
  97.9 (new, pivoted). 4 factors: 86.6, 88.0, 79.4. 16 threads, 8 factors: 20.0, 17.1, 14.8.
- The multiply count halves (44 of 81 at 8 factors) but the step only drops 16%: the
  conditional estimator's Gaussian regression costs about 30 ns more per step than the kernel
  one, and the normals and the exponential stay.

Results (SPY 7 November 2026, 83-day expiry, 32 steps a day, daily fixings, 200,000
particles):

- Vanna-volga with market survival weights is not a usable target at this expiry: the
  down-touch probabilities are flat to rising from 91% to 89% (0.265, 0.266) and 5.2 times
  Black-Scholes at 85%. On the barriers with survival gamma >= 0.6 the RMSE is 5.32
  probability points at fraction 0 (Heston base) and 5.41 (rough), rising with the fraction
  to 6.44 and 6.77, so the fit sits at 0. Mixing lowers every touch probability, most on the
  upside: the 107% touch is 0.361 under local vol, 0.283 and 0.288 at full mixing.
- Greeks at rough base, mixing 0.75, four seeds: down-and-out put 1.755, delta 0.01590,
  gamma -0.00085, vega -0.1020 per vol point. Common seeds cut the seed-to-seed sd of delta
  from 0.00258 to 0.00077, gamma from 0.00078 to 0.00032 and vega from 0.0080 to 0.0021.
  On the 95% one-touch the gamma sd goes from 0.00008 to 0.00001.
- Floor rules, Gyongy unit-leverage test on the SPY Heston parameters (Feller ratio 0.18), 8
  steps a day: best RMS of L - 1 is 0.0101 for Silverman at 0.4 and 0.0116 for the width
  floor at 0.8; the default (Silverman 0.1) gives 0.0127. The width floor loses.

Found along the way:

- The rough LSV C++ smile test failed at k = 0.2 by 0.0032 against a 0.003 tolerance after
  the root changed. Over six seed pairs both roots carry the same wing error at that strike
  (2.37e-3 pivoted, 2.64e-3 eigen, sd 0.5e-3): it is the 100-step bias, not the root, and the
  old tolerance sat one sd above it. It is 4e-3 now.
- The first vanna-volga run passed barriers as fractions of spot to a pricer that wants
  dollars and printed zeros everywhere; the table is printed before any LSV run now, so that
  shows in a minute.
- Stopping a background shell does not stop the Python it started on Windows: two
  superseded example runs kept going and one overwrote the chart. Check the process list
  before trusting an output file.

Next: why the rough down-and-out turns up past mixing 0.75 (the leverage near the barrier at
each fraction, now cheap to read off a fused pass), a barrier target that is arbitrage-free
(vanna-volga at 20 to 47 days where it held up, or the LV PDE with a skew stickiness
assumption), Silverman 0.4 as the default once it is checked on the SPY smile and barriers,
and the regression pass itself as the next thing to speed up (binning the Gaussian weights
instead of one exponential per particle and grid point in its window).

## 2026-12-06: L1-optimal lift kernels, the norm that fits each model, the lift inside the SPY fit

Built:

- `rough_heston.kernel_l1`: the exact L1 error of an exponential sum against the fractional
  kernel, relative to int_0^T K. Sign changes of K minus the sum are bracketed on a
  log-spaced grid of 2000 points over 14 decades and bisected (55 vectorized steps), and the
  error is the sum of absolute increments of the closed-form antiderivative between them.
  The gradient in (c, x) needs only the sign of each piece, because the integrand vanishes
  where the crossings move.
- `kernel_fit(H, n, T, "l1")`: BFGS on that value and gradient in log coordinates, fitted on
  [0, 1] and rescaled (c T^(H - 1/2), x / T). The node-growing multistart of the L2 fit moved
  into `grow` and serves both.
- `LiftedHeston.steps` and `simulate(..., exact=True)`: factors stepped as OU processes given
  the start-of-step variance, with the factor increments and dW drawn jointly from their
  Gaussian law through an eigen root of the (n + 1)-square step covariance. The implicit
  Euler step stays the default and keeps its random stream.
- `rlsv.lift(H, n, T, norm)` so the rough Bergomi lift can use either kernel.
- `LiftedHestonXi`: the lift on a forward variance curve, using that the lifted h is the
  kernel convolved with F(h), so the El Euch-Rosenbaum xi form carries over. `riccati` now
  returns h on the whole grid.
- `kernel_table(n, norm)`: unit-interval nodes fitted on 40 values of H in [0.01, 0.4] and
  interpolated in H by a cubic spline on log c and log x; cached per (n, norm).
- `rough_pade.calibrate(..., lift=n, norm=...)`: the same 7-parameter fit with the lift as
  the pricer, H capped at 0.4.
- `examples/lift_norms.py` and `docs/img/lift_norms.png`; `examples/spy_rough_lift.py`.

Checks:

- L1 error against adaptive quadrature split at the crossings: 1e-9 relative. Gradient
  against central differences to 1e-8. The [0, 0.01] fit is the [0, 1] fit rescaled to
  1e-12. The 3-node fit is at least as good as 8 random BFGS starts. Each fit beats the
  other in its own norm at 1, 2, 4 and 6 nodes, and the L1 error about halves or better per
  added node (0.164, 0.057, 0.024, 0.011, 0.0056 for 1 to 5 nodes at H = 0.1).
- Bayer and Breneis Table 3 (H = 0.1, T = 0.01, 301 strikes): the L2 column matches to the
  third digit for all ten n, L1 within 1% for n = 1 to 6 and 8 (7.308 vs 7.348, 0.304 vs 0.306,
  0.068 vs 0.069, 0.019 vs 0.019), and worse at 7, 9, 10 (0.035, 0.011, 0.006 against 0.029,
  0.008, 0.004). Four of the cases are a test at 2%.
- Over 25 expiries in [0.04, 1] with nodes on [0, 1], L1 wins from six nodes (0.44% vs
  0.63%) and loses at two and four.
- Rough Bergomi barriers at three months, daily monitoring, one million paths, reference
  from the exact Cholesky law of (Y, W) on the grid: eight L2 factors within 1.7 se on every
  product, eight L1 factors 20 se off on the down-and-out put (-7.6 bp). The test pins the
  mechanism: the L2 lift's Var(Y_T) is at least twice as close to T^(2H) at 2, 4 and 8
  factors.
- Exact lift step: with nu = 0.05 and 12 steps a year, calls are within 0.5 se of Fourier on
  400k paths where implicit Euler is 4.6 se rich. With the Table 3 parameters at one year both
  schemes are biased by the variance floor (V < 0 on 41% of path-steps at 200 steps).
- `LiftedHestonXi` with a flat curve matches `LiftedHeston` to 3e-6 at 200 steps and the gap
  falls 8-fold at 800; six L1 nodes are within 1e-4 vol of the Adams `RoughHestonXi`. The
  kernel table is within 1e-10 of the L1 optimum off the grid. The lifted calibration
  recovers a 3-factor lift's seven parameters from synthetic smiles to 2e-3.
- SPY, 8 expiries, exponential xi: Pade fit 0.55 RMSE at H = 0.28; L1 lifts with 2, 3, 4
  factors give H = 0.221, 0.261, 0.275 and agree with the rough model at their own
  parameters to 0.87, 0.21, 0.07 vol points. A 3-factor L2 lift fits as well (0.57) but at
  H = 0.06, lam = 0.39, where the rough model misses it by 0.97. At 100 Riccati steps the
  lift costs 5.4 ms per characteristic function against 4.4 ms for the rational form.

Next: the rational pricer inside the joint fit with Merton jumps across seven sessions,
a positivity-preserving weak scheme for the lifted Heston Monte Carlo (Bayer and Breneis,
Efficient option pricing in the rough Heston model using weak simulation schemes, 2024) so
barriers under rough Heston can be priced on the L1 lift, the L1 kernel inside the SSR and
rough LSV code paths where the model is affine, and a direct BL2-style comparison (L2 with
a penalty on fast nodes), which Bayer and Breneis report beats both pure norms.

## 2026-12-13: a weak scheme for the lifted Heston MC, rough Heston barriers, capped nodes

Built:

- `rough_heston.three_point_law` and `three_point`: the Lileika-Mackevicius three-point
  step for dV = s sqrt(V) dW (zero-dimension squared Bessel), nodes V + A z -+ sqrt((3V +
  A^2 z) z) and V + (A - 3/4) z with A = (6 + sqrt 3) / 4, z = s^2 h. Weights written from
  the central moments, (Vz + d_j d_k) / ((d_i - d_j)(d_i - d_k)), so nothing cancels when
  z is small.
- `LiftedHeston.drift_flow(h)`: the exact flow of the linear drift dZ = (A Z + b) dt with
  A = -diag(x) - lam 1 c^T, from the matrix exponential of the bordered matrix.
- `LiftedHeston.weak_steps` and `scheme="weak"`: Bayer and Breneis (2024), half drift
  flow, three-point draw shared by every factor, half drift flow; log price from the
  slowest factor's increment plus trapezoid integrals, with the Black-Scholes part before
  or after at random. `simulate` and `steps` take `scheme` ("euler", "exact", "weak") in
  place of the old `exact` flag.
- `vl::three_point` and `vl::lifted_weak` in the C++ core (cpp/src/lifted.cpp), exposed as
  `vl_lifted_weak` (ABI 14) and `LiftedHeston.monitored(..., backend="cpp")`, which returns
  the terminal log price, running min and max at every `every`-th step, and V_T. The numpy
  path stays as the fallback.
- `kernel_fit(..., x_max=cap)`: L1 or L2 nodes with the speeds bounded (L-BFGS-B in log
  coordinates, same node-growing multistart).
- `examples/rough_heston_weak.py` with `docs/img/rough_heston_weak.png`, and
  `examples/lift_caps.py`.

Checks:

- Three-point law against the BESQ(0) moments: orders 0 to 4 to 1e-15, the fifth off by
  a ratio between 8 and 16 when z halves (O(z^3)). Draw frequencies within 4 sd of the
  weights. Zero is absorbing.
- Drift flow against `solve_ivp` to 1e-9. One factor at x = 0 is Heston: with the Feller
  condition violated (2 kappa theta = 0.15 < xi^2 = 0.36), 8 steps a year and 400k paths
  price five strikes within 3 se of Fourier, E[V_T] is exact, min V = 0.
- Bayer-Breneis Table 2 (H = 0.1, BL2 nodes, 2M paths, against the lift's Fourier price):
  weak N=2 25.02 / 15.68 / 7.25 / 2.66 / 0.68 / 0.19% at M = 1 to 32 against their
  25.10 / 15.94 / 7.16 / 2.40 / 0.67 / 0.18; N=3 matches to 1% relative or better from
  M = 1 to 16. A test pins M = 16 under 1%, an error ratio above 2.5 from 8 to 16 steps,
  and Euler above 5% at 16.
- C++ against numpy on a daily down-and-out under the 6-factor L1 lift within 4 se;
  same output on 1 and 4 threads; weekly monitoring sees a narrower range than daily on
  the same paths.
- Capped fits: a cap above the free fit's fastest node gives the same error to 1e-4, and
  the error rises strictly as the cap tightens, both norms.

Findings:

- The weak scheme cares about the fastest node. On three months with daily steps, a
  2- or 3-factor L1 lift has no visible bias at one step a day (ATM put within 1.7 se on
  1M paths), 4 factors are 5 se off, 6 factors (fastest node 18,061 a year) 17 se. The
  three-point z at one step is then 1.4 against V = 0.02.
- Rough Heston barriers, three months, daily monitoring: 3 factors at 1 step a day give
  124.47 (0.19) bp for the 100/85 down-and-out put and 216.86 (0.18) for the 100/110
  up-and-out call; at 32 a day 124.67 and 217.85. The converged 6-factor lift agrees to
  0.3 bp. Euler on the 6-factor lift is still 1 bp rich on the down-and-out and 4 bp on the
  95 put at 16 steps a day.
- Caps against the rough model (T = 0.25, 11 strikes, 4M paths): 6 factors go from 5.18%
  to 1.03% at one step a day with a cap of 500, but no node set gets below about 0.9% at
  one step a day, so that floor is the scheme. At four steps a day, 6 factors capped at
  2000 (0.36%) tie 4 free factors (0.37%).
- Timing: 200k paths x 252 steps x 6 factors, numpy 8.7 s, C++ 2.9 s on one thread and
  0.31 s on 16. Folding the three weight divisions into one shared reciprocal changed
  nothing measurable (2.54 s to 2.52 s with two factors), so the per-step cost is
  elsewhere (RNG, two square roots, the small mat-vecs).

Not done: Bayer and Breneis's BL2 fit itself. Its definition is in their appendix, which
I could not read in full, so the capped fit stands in for it and is named as my own.

Next: BL2 from the paper's appendix once it is read properly, against the capped fit;
the rough LSV with a rough Heston base on the weak scheme; the L1 kernel in the affine SSR;
and finding out where the C++ per-step time goes, with a profile instead of guesses.

## 2026-12-23: a front page and an index

The README had grown to 5,173 lines, so it is now a front page and the write-ups moved,
unchanged, to 22 pages in `docs/` with an index. Figures moved to `docs/img/` and the
examples write there.

Ubuntu's GCC found a rounding bug in the three-point law behind the weak scheme. At
x = 0 its lowest node was A z - sqrt(A^2 z^2), which came out below zero for 52 of 400
step sizes, and that node is a variance. The nodes and weights are now written as
products of non-negative terms, in C++ and numpy, within 2e-15 of a 50-digit reference.
