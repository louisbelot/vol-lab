# Barriers

## Barrier options

`barrier.price` is Reiner and Rubinstein's closed form in Haug's
notation: two vanilla legs struck at K and at H, their images reflected in the barrier,
and a rebate term, combined with different signs in each of the 16 cases (down or up, in
or out, call or put, K above or below H). The table of signs is `_TERMS`. Knock-in
rebates are paid at expiry and knock-out rebates when the barrier is hit. The tests
reproduce all 36 entries of Haug's table for sigma = 25% and NAG's worked down-and-in put
(7.7988) to four decimals, and in plus out equals the vanilla to 1e-12 in 16 cases.

Listed barriers are monitored on closes. Broadie, Glasserman and Kou (1997) showed that a
price with m monitoring dates is, to o(1/sqrt(m)), the continuous price with the barrier
moved away from the spot by a factor exp(beta sigma sqrt(T/m)), where
beta = -zeta(1/2) / sqrt(2 pi) = 0.5826 and zeta is the Riemann zeta function.
`barrier.discrete` applies that shift. To check it, `barrier.pde` runs Crank-Nicolson in
ln S. With continuous monitoring the grid stops at the barrier, which gets the rebate as
a Dirichlet condition. With discrete monitoring the grid runs past the barrier, the
solution is reset to the rebate beyond it on every monitoring date, and Rannacher's
implicit half steps restart after each reset, since the reset puts a jump back into the
solution. My first version kept the barrier on a grid node and converged at first order:
a down-and-out call with H = 90, sigma = 30% and 125 dates came out 7.470, 7.501 and
7.519 on 500, 1000 and 2000 nodes, for a limit of 7.5373. With the barrier halfway
between two nodes it gives 7.546, 7.539 and 7.538.

![barrier options](img/barrier.png)

On the left (`examples/exotics.py`), the shifted barrier is within 0.003 of the PDE from
32 dates on, while the continuous price is still 0.36 too low at 504 dates. With 4 dates
the expansion is not good enough yet (0.22 off). The correction is weaker when the payoff
is in the money at the barrier: on 125 dates it misses an up-and-out call (K = 100,
H = 115) by 1.3% and a down-and-out put (H = 90) by 2.0%, against less than 0.001% for
the down-and-out call and the up-and-out put with the same barriers.

A Monte Carlo that only checks the barrier at its time steps prices a discrete barrier,
so with 256 steps the continuous down-and-out call still comes out 0.49 too high (right
panel). Between two simulated points ln S is a Brownian bridge, and the chance that it
touched the barrier in between is exp(-2 d0 d1 / (sigma^2 dt)), with d0 and d1 the log
distances to the barrier at both ends. `barrier.mc` multiplies the survival probabilities
1 - p along each path instead of drawing a uniform per step, which keeps that noise out.
ln S is exactly a Brownian motion with drift and the bridge does not depend on the drift,
so the estimate has no monitoring bias at any step count: with 2 steps it is 0.002 off,
a third of a standard error. A vanilla option is the control variate. The C++ test checks
the survival rate of 4-step paths against the closed-form first passage probability.
Rebates are paid at the end of the step in which the barrier is hit, which is the
contract under discrete monitoring and an O(dt) approximation with the bridge.

## Double barriers

A knock-out with barriers L < S < U has no single reflection: the
image of the starting point in L must itself be reflected in U, and so on. Kunitomo and
Ikeda (1992) sum the images, which sit at shifts of 2n ln(U/L) in log space, and get a
series of Reiner-Rubinstein-like terms for n from minus to plus infinity. The barriers
may also curve as L e^{d_l t} and U e^{d_u t}. `double_barrier.price` writes every
payoff as an asset leg and a cash leg over a strike window [A, B] inside the band, so a
call is the window [max(K, L), U], a put [L, min(K, U)] and the double no-touch the
whole band paying cash. Each term is computed as exp(log weight + log(N(a) - N(b))) with
`log_ndtr`, because the image weights (U/L)^{n mu} overflow for small sigma while the
normal differences underflow, and only their product is finite. The sum stops when a
pair of terms is under 1e-16. MathWorks documents a flat and a curved double knock-out
call (1.1073 and 1.4548), and both match to the four digits printed.

The images converge fast when sigma^2 T is small next to ln(U/L)^2. The opposite case
suits the other classic solution: the killed process has a discrete spectrum on the
band, so its transition density is a sine series
(2/l) sum sin(n pi xi/l) sin(n pi eta/l) e^{-sigma^2 n^2 pi^2 T / (2 l^2)}, times a
Girsanov factor for the drift, with l = ln(U/L). Integrating e^{a eta} sin(omega eta)
against a call or put payoff has a closed form, so `method="eigen"` is a vectorized sum
over n with no quadrature. The two derivations share nothing but the answer, and the
tests hold them to 1e-8 over short and long, narrow and wide cases. Pushing U to 1e6
gives the single down-and-out closed form back to 1e-12. A random sweep of 200
contracts checks that the double knock-out is never above either single knock-out and
that the two singles minus the double never exceed the vanilla. On my machine one price
costs 0.24 ms with the images and 0.03 ms with the sine series.

`double_barrier.pde` is the same Crank-Nicolson as the single barrier solver, with the
grid between the barriers for continuous monitoring and the barriers halfway between two
nodes for discrete monitoring (the cell-averaged payoff never straddles them). Spot
generally falls between nodes, so price, delta and gamma come from the cubic through the
four nearest nodes. On the MathWorks case the error falls by a factor of 4 per doubling,
and on 800 x 800 it is within 2e-6 relative of the series. With 12 fixings the PDE is
1.2 standard errors from a 400k path Monte Carlo. Broadie-Glasserman-Kou on both
barriers shifts L down and U up by e^{0.5826 sigma sqrt(dt)}. On 50 fixings of the
MathWorks call it gives 1.3419 against 1.3215 from the PDE and 1.3149 +/- 0.0055 from
Monte Carlo, the same failure as the single up-and-out call: the payoff is large at
the upper barrier.

The volatility can also be a function sigma(S, t), evaluated at the middle of each time
step. `localvol.spot_vol` turns a total variance surface w(k, T) into Dupire's local vol
in spot terms, and on the SSVI test surface the PDE with far barriers reprices puts at
three strikes to within 5e-4 relative of the surface's own Black-Scholes prices.

## Vanna-volga for barriers

FX desks price barrier options off three quotes the same
way as vanillas: hedge the exotic's vega, vanna and volga with the 25 delta put, the
ATM and the 25 delta call, and add the cost of that hedge at market vols over its cost
at the ATM vol. `vannavolga.exotic` takes any pricer f(S, sigma), bumps it for the three
Greeks and solves the 3 x 3 system. On a vanilla it reproduces Castagna and Mercurio's
closed form to 1e-7, as it should: their weights are the unique solution of the same
system. Bossens et al. (2010) point out that near a barrier vanna is large while the
survival probability is small, so desks multiply the correction by something like the
no-touch probability, and `survival` does that.

![SPY barriers](img/spy_barriers.png)

`examples/spy_barriers.py` prices two families on the 27-day SPY expiry with daily
fixings, quotes from 2026-11-07, spot 735.29: a double no-touch on S(1 -/+ w) and an
ATM up-and-out call. Black-Scholes and vanna-volga use the shifted series. Local vol is
the eSSVI surface fitted to every expiry under six months, run through the discrete
PDE. Heston is calibrated to this expiry alone and simulated with QE on four steps a day,
400k paths. Heston fits the pillars to 0.6 vol points. eSSVI cannot bend to this
expiry and is 1.6 points rich at the 25 delta put, which flatters local vol on the lower
barrier.

| contract | BS | VV | VV x survival | local vol | Heston |
|---|---|---|---|---|---|
| double no-touch, 4% | 0.248 | 0.249 | 0.248 | 0.326 | 0.355 |
| double no-touch, 6% | 0.566 | 0.526 | 0.543 | 0.647 | 0.659 |
| double no-touch, 12% | 0.956 | 0.958 | 0.958 | 0.897 | 0.908 |
| up-and-out, 3% | 0.86 | 0.71 | 0.79 | 1.83 | 2.14 |
| up-and-out, 5% | 3.31 | 4.81 | 4.34 | 8.65 | 8.83 |
| up-and-out, 10% | 12.30 | 20.00 | 19.50 | 16.86 | 17.08 |

Local vol and Heston agree with each other far better than either agrees with
vanna-volga. SPY's skew is steep and spot and vol move against each other: Heston starts
at 13.3% vol with rho = -0.8, so the paths that rally do it at even lower vol and a 5% up
barrier survives far more often than the 19.9% ATM vol says,
and the up-and-out call is worth 2.6 times its Black-Scholes price. Vanna-volga only sees
the three pillars through second-order Greeks at the ATM vol. Near the barrier it moves
the price the wrong way (the 3% up-and-out drops from 0.86 to 0.71 when both models say
1.8 to 2.1), and far from it the correction overshoots past the vanilla itself (20.00
against 17.98 on the market smile), an arbitrage that desks clamp away. Survival
weighting softens both errors without fixing them. On the wide double no-touch the
opposite happens: the 12% band is mostly a bet on the left tail beyond the 25 delta
put, which the pillars cannot see, and both smile models value it 5 to 6 cents lower
per dollar.

## Calibrated vanna-volga weights

The market shortcut above scales the whole smile cost by
the survival probability. Bossens, Rayee, Skantzos and Deelstra (2010) split it. The
pillars give a market price per unit of each Greek, Omega = G^-1 c, where G holds the vega,
vanna and volga of the three pillar options at the ATM vol and c is what each pillar costs
on the smile over the ATM vol. Any three options spanning the same space (25 delta put,
ATM, 25 delta call, or ATM, risk reversal and butterfly) give the same Omega. The exotic
then gets

    X = X_BS + p_vanna X_vanna Omega_vanna + p_volga X_volga Omega_volga,
    p_vanna = a gamma,    p_volga = b + c gamma,

with the vega term dropped and gamma either the survival probability or the expected first
exit time over T, each averaged over the money-market and share measures (drift r - q and
r - q + sigma^2, the domestic and foreign measures in their FX setting). `firstexit.py`
has both: survival in closed form for one barrier and through the image series for two,
and E[min(tau, T)] / T as Gauss-Legendre over the survival curve. The tests check it
against the reflection principle, the driftless double-barrier exit time
ln(U/S) ln(S/L) / sigma^2, ln(S/L) / |nu| with drift towards the barrier, a Brownian
bridge Monte Carlo, and the asset-or-nothing knock-out for the share measure. Since a, b
and c enter linearly, `vannavolga.fit_weights` is one least-squares solve.

![Calibrated vanna-volga weights on SPY](img/spy_vv_weights.png)

`examples/spy_vv_weights.py` prices 144 contracts on six expiries (9 to 104 days, daily
fixings) through the slice local vol PDE and uses that as the market: down and up
one-touches 2 to 10% away, double no-touches 3 to 10% wide and up-and-out calls struck at
spot. The weights are fitted to 18 one-touches (20, 27 and 47 days; barriers 3, 5 and 8%)
and scored everywhere else. RMSE in cents per 1 of payout, with contracts whose price is
outside 1 to 99 cents left out:

| | train | OT, other barriers | OT, other expiries | DNT | up-and-out call |
|---|---|---|---|---|---|
| contracts | 18 | 23 | 39 | 33 | 24 |
| Black-Scholes at ATM vol | 5.32 | 5.88 | 6.01 | 2.04 | 392 |
| vanna-volga, full | 4.95 | 6.22 | 9.18 | 5.51 | 127 |
| vanna-volga x survival | 2.22 | 2.30 | 2.69 | 2.78 | 171 |
| market weights, survival (1, 0.5, 0.5) | 2.58 | 2.67 | 3.56 | 3.81 | 157 |
| market weights, exit time (1, 0, 1) | 3.01 | 2.97 | 3.93 | 3.19 | 139 |
| fitted a, b, c on survival | 1.68 | 1.97 | 2.40 | 7.91 | 198 |
| fitted a, b, c on exit time | 1.50 | 1.55 | 2.14 | 7.58 | 196 |
| fitted a = c, b = 0 on exit time | 1.90 | 1.93 | 2.64 | 2.48 | 193 |

The up-and-out call column is in cents per share on a 735 spot.

The free fit is the best on one-touches and the worst on double no-touches. On exit time
it lands at a = 0.70, b = -2.54, c = 3.63, so p_volga goes negative below gamma = 0.70.
The training one-touches all have gamma between 0.6 and 1, and the narrow double
no-touches sit below that, where the line extrapolates into nonsense. With one parameter
(a = c = 0.68, b = 0, the form Bossens et al. settle on, at 0.42 for USDCHF and 0.60 for
USDJPY) the one-touch error is 2 to 16% below the survival shortcut and the double
no-touch error is the lowest of the vanna-volga variants. Black-Scholes at the ATM vol does
better there (2.04), but only because its errors change sign across band widths. The
one-parameter fit also holds up on other dates. Fitted on
2026-11-07 and applied to the 27 to 30 day one-touches and double no-touches of earlier
snapshots:

| date | contracts | BS | VV x survival | market, exit time | fitted a = c |
|---|---|---|---|---|---|
| 2026-10-19 | 20 | 3.91 | 2.23 | 2.57 | 1.71 |
| 2026-10-21 | 19 | 3.57 | 1.88 | 2.31 | 1.55 |
| 2026-10-22 | 19 | 3.95 | 2.30 | 3.61 | 2.04 |

None of the weightings fixes the up-and-out call. Its price is mostly vanilla call value
that dies at the barrier, the barrier sits where SPY's call-side local vol is lowest, and
any attenuated vanna-volga adjustment stays $1.3 to $2.0 per share away from local vol.
Wystup points out the same failure for reverse knock-outs in FX. The 22 October date also
showed a slice-surface bug: slices fitted with rho = -1 have a call wing whose total
variance tends to zero, the SVI density underflows, and Dupire was 0/0 there. Local
variance is now 0 wherever the density is exactly 0.

---

[All write-ups](README.md) · Next: [The C++ core](cpp-core.md)
