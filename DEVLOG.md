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
