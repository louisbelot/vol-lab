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
