# Dividends and borrow

## Discrete dividends and implied borrow

![discrete dividends](img/dividends.png)

Single stocks pay cash dividends on known dates, and their options are American, so the
continuous yield used everywhere else in this repo is the wrong model for them. The
model in `dividends.py` is the one practitioners mean by "spot model": the stock is
lognormal between ex-dates and drops by D at each one (by all of S if S < D, so it never
goes negative). Three ways to price it:

- `european` integrates the BS price after the last dividend against the lognormal law
  at each earlier ex-date with Gauss-Hermite (the Haug, Haug and Lewis recursion), one
  nested level per dividend. Without dividends it is BS to 1e-13, it satisfies parity to
  1e-10, and it matches 400,000 exact Monte Carlo paths within 4 standard errors.
- `price` is a trinomial lattice on a fixed log grid. Each stretch between events (ex-dates,
  Bermudan dates) gets its own time step, so every event lands exactly on a step, and the
  branch probabilities are solved so the step is an exact martingale with the right
  variance. At an ex-date the values after the dividend are put on a cubic spline in S
  (with the S = 0 value as an extra knot) and read off at S - D. The step just before
  each ex-date is replaced by an exact one-period lognormal expectation of
  max(spline(S - D), exercise), on 161 points, which is Broadie and Detemple's trick of
  smoothing the kink at expiry applied to the exercise kink at every ex-date.
- `lsm.DividendGBM` runs Longstaff-Schwartz with Andersen and Broadie's dual bound on the
  same model, so the lattice gets an independent check.

The lattice took a few tries. A CRR tree with Vellekoop and Nieuwenhuis's interpolation
at the ex-dates has two problems. Linear interpolation costs h^2 gamma / 8 per dividend
(2e-3 on the benchmark below at 3,200 steps), which cubic splines remove. The worse
problem is that a uniform grid has to round each ex-date to a step: the error then
swung between -0.001 and +0.010 from 200 to 260 steps, and Richardson extrapolation made
it worse. With the dates on the grid calls converge smoothly (2e-4 at 100 steps, 1e-5 at
400), and the pre-ex smoothing accounts for a factor of 10 of that. American puts keep the
usual first-order bias from the exercise boundary, 9e-4 at 400 steps on a 165 stock.

Cosma, Galluccio, Pederzoli and Scaillet (2020) quote 7.180, 18.526 and 34.033 for a 3-year
American call (K = 100, r = 5%, sigma = 20%, 2.00 paid at the end of each year) from a
10,000-step tree, and 18.213 if the dividends are replaced by a 1.3% yield. The lattice
gives 7.181, 18.527 and 34.034 at 400 steps in 11 ms each, and the yield number comes back
as 18.2128 from the CRR tree. That call is never exercised early: a dividend of 2 is worth
less than a year of interest on the strike (100 (1 - e^-0.05) = 4.88), so the American
price equals the European one, which the integral gives as 18.5272. The quoted 18.526 is
therefore 1.2e-3 low, about what a 10,000-step tree misses by. With one dividend of 5 at
six months (S = K = 100, sigma 30%, 1 year) early exercise does matter:

| | lattice | 50-date Bermudan lattice | LSM 95% interval, 50 dates | European |
|---|---|---|---|---|
| call | 11.880 | 11.880 | 11.832 to 11.905 | 11.637 |
| put | 12.252 | 12.229 | 12.217 to 12.235 | 11.636 |

The left panel compares the shortcuts on the 3-year European call. Treating the stock
minus the dividends' PV as lognormal with the same vol (escrowed) is 24 cents cheap at the
money. Scaling the vol by S / (S - PV) overshoots by 22 cents. Bos and Vandermark's split,
which takes each dividend partly off the spot and partly onto the strike in proportion to
its date, is within 1.3 cents everywhere.

**Implied carry from American quotes.** Put-call parity gives the forward for European
options, but listed single-stock options are American, and the forward depends on two
unknowns that parity alone cannot separate: dividends and the stock borrow rate.
`implied_vol` inverts the lattice for each strike (Illinois regula falsi on all strikes at
once, or from a guess when one is given), and `implied_borrow` finds the continuous borrow b that makes the call and put vols
agree on the strikes nearest the forward, given a dividend schedule. `implied_dividend`
does the same for a common scale on every dividend before expiry, with b fixed. On a
synthetic chain priced at 1,600 steps and inverted at 200, both come back within 2e-5 of
the borrow and 5e-4 of the scale. Strikes are weighted by the inverse square of their
combined call and put spread: on real quotes a single strike with a wide put moved the KO
forward by 0.1.

`examples/implied_dividends.py` runs this on XOM and KO from CBOE's delayed quotes, with
Yahoo's dividend history and the Treasury bill curve. The schedule is last year's ex-dates
moved forward by 52 weeks at the latest amount. An earlier version spaced dividends by
the median gap instead, which put KO's next ex-date on 17 December. KO actually goes ex
around 1 December, and the expiries on 4 and 11 December implied 830 to 940 bp of borrow,
which was just the 0.53 dividend landing before them.

Error bars take each strike's parity error as uniform over its combined spread. Two to
six weeks out they reach ±110 bp, so the short end says little about borrow. Past
two months XOM's borrow is between -43 and -1 bp and its dividends come in at 0.87 to
1.00 of 1.03. KO's borrow is 9 to 66 bp with dividends 1.04 to 1.30 times 0.53, and in the
first six weeks KO's December dividend is priced 1.2 to 1.6 times the last one (or the
borrow is that much higher, the two cannot be told apart from one expiry). Borrow
of a few tens of bp is also the size of the gap between T-bill yields and the rate the
options market finances at, so without box spread quotes a 30 bp borrow and a 30 bp rate
basis look the same. The continuous-yield forward (the de-Americanizing used for the SPY
surfaces) is off the dividend-aware forward by up to 0.30 on KO at 218 days, and plain
European parity by up to 0.28 on XOM at 310 days.

## Joint carry fit, box rates and the year-end turn

![carry](img/carry.png)

The per-expiry numbers above leave three things tangled: dividends, borrow and the rate.
`carry.py` separates them in two steps.

**The rate.** For European options C - P = DF (F - K), so regressing C - P on K across
strikes gives DF as minus the slope: a box spread, the rate at which the options market
lends. `box_rate` runs that regression weighted by the inverse square of the combined
spread and scales the error bar by the residual variance (400 noisy synthetic chains: z-scores
with standard deviation inside 0.85 to 1.15). On the SPXW chain of 13 Nov (31 expiries from
two weeks to ten months) the box rate sits 41 to 65 bp over the bill curve, which is in the
range van Binsbergen, Diamond and Grotteria (2022, Risk-free interest rates) report for SPX
boxes against Treasuries. A smooth Nelson-Siegel curve misses the short end by 20 to 35 bp,
because the curve has a step in it: expiries up to 22 Dec price at about 4.3%, and the first
one after the 24th jumps to 4.8%. That is the year-end turn, the premium for lending across
31 December. `fit_forward_curve` fits piecewise-constant forward rates (linear least squares
on r T) with a bucket for 23 to 31 Dec and gets 4.43% before it, 6.88% across it and 4.67%
to 5.22% after, at half the chi-square of Nelson-Siegel (330 against 701). The fits below
discount at that curve.

**The forwards.** For each expiry, `implied_forward` finds the borrow that makes call and
put lattice vols agree near the money and turns it into a forward. That forward barely
depends on how carry is split, so `fit_forwards` then fits all of them at once:
F(T) = S e^{C(T)} - sum over ex-dates t_j < T of D_j e^{C(T) - C(t_j)}, with C(t) the rate
integral minus a piecewise-constant borrow integral. The unknowns are the dividends, the
borrow per bucket (0 to 3 months, 3 to 6, past 6) and optionally the spot. Each dividend has
a prior at the projected amount (25% sd), the borrow a 200 bp prior, and the problem goes to
Levenberg-Marquardt with an analytic Jacobian (checked against central differences to
1e-7). The covariance is the inverse Gauss-Newton Hessian: on 300 noisy synthetic sets the
z-scores of every parameter have standard deviation between 0.8 and 1.2 and the mean
chi-square is the expected N - p. Since the early-exercise premium depends on where the
dividends sit, `fit_chain` puts the fitted dividends and spot back into the lattice and
repeats. On a synthetic American chain priced by the same lattice the error shrinks about
tenfold per pass and ends at 1e-5 on the dividends and 3e-7 on the borrow.

The spot is free because a quoted spot is not always the one the options were priced off.
Cboe's SPY snapshot from 01:04 UTC on 18 Nov carries an after-hours print of 737.42. The fit
puts the spot at 732.256 +- 0.014, and the official close was 732.44. With the quoted spot,
the gap shows up as a borrow of about 2,200 bp at 13 days, falling like 1/T.

**SPY.** With box-rate discounting and discrete dividends the SPY borrow comes out at
+0.2 +- 3.1, -43 +- 7 and -7 +- 4 bp over the three buckets. The same forwards on bills give
-55, -72 and -85 bp, which is the rate basis again. A continuous yield cannot do this: the
flat yield implied per expiry jumps from 24 bp at 14 days to 196 bp at 31 days, because the
18 December expiry is also an ex-date, and stays at 95 to 300 bp after. Worse, the
de-Americanized forward under a flat yield is off the discrete one by 0.9 to 1.6 dollars
at the seven expiries that share a day with a projected ex-date (every quarterly one from
18 Dec 2026 to 15 Dec 2028) and by under 0.6 elsewhere. On those days an ITM call is
exercised the evening before, and a yield spreads that dividend over the whole life. `surface.smile` and `american_forward` now take a `divs` schedule and
de-Americanize with the lattice (American minus European on the same lattice and vol, so the
discretization error cancels).

**Single names.** On eight dividend payers from 13 Nov, the borrow past six months is +39,
+37, +5, +18, -12, -8, -22 and +7 bp (KO, XOM, JNJ, PG, CVX, PM, MRK, ABBV) on box rates,
roughly centred on zero as it should be for names that are easy to borrow, and -20 to -80 bp
on bills, negative for all eight. Most implied dividends are within one standard error of
last quarter's amount. The exceptions sit at the short end: KO's 30 November dividend comes
in at 0.715 +- 0.032 against the 0.53 actually paid on 1 December, with a front borrow of
-55 bp next to it, the same pull that the per-expiry fit showed; MRK's December dividend is
1.05 +- 0.12 against 0.85. XOM's implied spot is 169.33 against a quote of 170.36 with a
front borrow of +136 bp; both look like a stale stock quote rather than carry, but one
snapshot cannot say which. Each name takes four to ten passes to settle to 1e-4.

## A faster dividend lattice

The carry fit spent nearly all of its 41 minutes inverting the lattice: `implied_borrow`
is a root in b, each step of it inverts a call and a put vol per strike, and each of those
is about ten lattice runs. Two changes, one in the algorithm and one in the code, bring the
example down to 77 seconds with the same printed numbers to the last digit (KO's 30 Nov
dividend 0.715 +- 0.032, SPY's implied spot 732.256 +- 0.014).

Fewer lattice runs. Inside the borrow root the vols barely move from one b to the next, so
`implied_vol` takes the previous answer as a guess: one lattice run there, one more a
Newton step past the root (1.2 times the step a Black-Scholes vega on the escrowed spot
asks for, so the pair brackets the root unless that vega is more than 20% off), and the
usual Illinois iteration inside the bracket. A strike the step fails to bracket falls back
to the full range. The outer root also used to price both ends of its bracket twice,
because brentq evaluates the endpoints again; a cache on b fixes that. On a six-strike
synthetic chain the borrow solve went from 130 lattice runs to 60, and `fit_chain` starts
every pass after the first within 50 bp of the last pass's borrow.

Cheaper lattice runs. `vl_dividend_lattice` is a port of `dividends.price` to C++: the same
event-aligned grid, branch probabilities, not-a-knot cubic spline at each ex-date (a
tridiagonal solve, written to match scipy's `CubicSpline` boundary rows) and 161-point
expectation across the dividend. In that expectation the spline is evaluated at
increasing points for each node, so the interval search is a pointer that only moves
forward. Strikes run in parallel. It agrees with the numpy lattice to 1.5e-15 relative on
calls, puts, Americans, Europeans and Bermudans, and passes the same checks in GoogleTest
(Black-Scholes without dividends, parity with them, the Cosma et al. benchmark, Bermudan
between European and American).

`examples/lattice_speed.py` on this machine, while another job was using several cores:

```
8 strikes, 3 cash dividends, n = 200 steps
backend   lattice, 1 thr     lattice, all     implied borrow
numpy           29.02 ms         29.73 ms          1553.7 ms
cpp              4.26 ms          1.39 ms            87.9 ms
```

On an idle machine an earlier run of the same comparison with six strikes gave 13.2 ms
against 1.54 ms on one thread and 0.52 ms on sixteen, and the borrow solve 1,710 ms before
both changes against 46 ms after.

## Discounting SPY at box rates

![spy discount](img/spy_discount.png)

The SPY surfaces in this repo are de-Americanized with Treasury bills and a continuous
dividend yield. The box rates read off SPXW parity sit 40 to 65 bp above bills, and SPY
pays quarterly cash dividends, so `examples/spy_discount.py` asks how much each of those
two shortcuts moves the vols. It takes the 17 Nov close (18 Nov 01:04 UTC snapshot), fits
the carry with `fit_chain` on the box curve to get the spot (732.256) and a dividend
schedule, and builds every smile three ways: bills with a yield, box rates with a yield,
box rates with the discrete dividends.

The rate matters at the long end. ATM vol goes up by 0.001 vol points at 8 days, 0.02 at 100
days, 0.06 at 300 days and 0.16 at 794 days; with the dividends switched on as well, the
1-sd put wing ends up 0.13 higher at 395 days and 0.31 at 794. The quoted premium is the
discounted payoff, so a rate higher by dr asks for about dr T more undiscounted value,
around 1% of the price at two years, and the vol scales with it.

Dividends matter at the short end. Up to 24 days, before the 18 Dec ex-date, nothing moves.
The 18 Dec expiry, which is the ex-date, loses 0.41 vol points ATM and 0.33 on the put wing,
the next two 0.23 and 0.15, and from 60 to 100 days the ATM vol is 0.12 to 0.15 lower. Past
120 days the two treatments agree to within 0.08. The forward moves where the yield was
worst: 0.9 to 1.6 dollars (12 to 22 bp) on the seven expiries that share a day with an
ex-date, where a yield spreads a dividend the call holder collects by exercising the evening
before. SVI fits the three versions equally well (median RMSE 0.556, 0.559 and 0.544 vol
points), so the fit itself cannot say which treatment is right; the carry fit can.

---

[All write-ups](README.md) · Next: [Stochastic rates](rates.md)
