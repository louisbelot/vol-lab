# SABR

dF = sigma F^beta dW, dsigma = nu sigma dZ, d<W, Z> = rho dt. Hagan's 2002
formula gives the Black vol as a leading term times
1 + T [(1 - beta)^2 alpha^2 / (24 (FK)^(1 - beta)) + rho beta nu alpha /
(4 (FK)^((1 - beta)/2)) + (2 - 3 rho^2) nu^2 / 24]. The leading term contains
z / x(z), with z = (nu / alpha)(FK)^((1 - beta)/2) ln(F/K) and
x(z) = ln((sqrt(1 - 2 rho z + z^2) + z - rho) / (1 - rho)). At the money that is
0/0, so below |z| = 1e-7 the code uses the series 1 - rho z / 2 + (2 - 3 rho^2) z^2 / 12.
For z well below rho with rho near 1 the log's argument cancels, and there x is
computed as ln((1 + rho) / (sqrt(...) - z + rho)), the same number because the two
arguments multiply to (1 + rho) / (1 - rho). Obloj (2008) replaces the leading term
with nu ln(F/K) / x(zeta), zeta = (nu / alpha)(F^(1 - beta) - K^(1 - beta)) / (1 - beta),
which is the correct short-maturity limit. Writing F^(1 - beta) - K^(1 - beta) as
K^(1 - beta) expm1((1 - beta) ln(F/K)) gives one expression that holds at the money
and at beta = 1, where it reduces to Hagan's.

Hagan's vols match QuantLib's `sabrVolatility` to 1e-13 on four parameter sets,
beta = 0 included. That checks the transcription, not the approximation, so there
are two numerical references as well. For beta = 1, the log forward is Gaussian
given the vol path, so a call is the average of Black-Scholes prices over simulated
(sigma_T, integrated variance) pairs (Romano and Touzi's mixing). With the forward as
a control, 100k paths pin vols to about 1 bp near the money. At nu = 0.3, T = 1
Hagan is within 7 bp from 67% to 135% of the forward. At nu = 0.6 it is 6.5 bp off at
the money and 48 bp at 67%: the formula is an expansion in nu^2 T. For beta = 1/2
the reference is QuantLib's finite-difference SABR engine, converged to 1e-4 in price.
Hagan is 1.1 bp off at the money and 14 bp at 60% of the forward. Obloj does no better
there (15 bp).

Both formulas share a known flaw. With F = 4.88%, alpha = 0.026, beta = 1/2,
rho = -0.1, nu = 0.4 and T = 10 (a rates-like smile), the density implied by the vols
(second difference of call prices) goes negative for strikes below about 0.9%, down
to -41 for Hagan and -111 for Obloj. `sabr.arbitrage_strike` finds the highest strike
below the forward where that happens. The fix comes after the SPY charts.

`sabr.calibrate` fixes beta, takes the ATM vol from a quadratic through the three
nearest strikes, and solves the cubic in alpha that makes the model hit it (West's
method), so the least squares only runs over (rho, nu), from three starting points.
On SPY's 2026-10-23 02:06 UTC snapshot, 56 fits (28 expiries, beta = 1 and 1/2) take
0.6 s. With beta = 1, rho sits between -0.60 and -0.71 on every expiry and nu falls
like 1/sqrt(T): nu sqrt(T) stays between 0.83 and 1.01 from 8 days to two years
(an expiry with only 23 strikes gives 0.74), the same square-root
skew decay that SSVI builds in. The spread-weighted vol RMSE is 0.05 to 0.50 vol
points past one month, close to SVI's 0.01 to 0.56 with two free parameters against
five. On the weeklies it is 1.0 to 1.5 against SVI's 0.2 to 0.3. At the lowest 8-day
strike, 31% below the forward, SABR has 75% vol where the market has 83% (Heston: 42%).
Per-expiry parameters buy a lot of skew, but not all of it.
beta = 1/2 fits the short end slightly better and the long end worse, and its rho and
nu sqrt(T) drift with maturity instead of staying flat, so beta = 1 is the default.

![SABR on SPY](img/spy_sabr.png)

![SABR parameters](img/spy_sabr_terms.png)

## Arbitrage-free SABR

Hagan, Kumar, Lesniewski and Woodward (2014) write down a
one-dimensional forward equation whose solution matches the SABR expansion to the
order the formula is good for, but is a genuine density:

```
dQ/dT = d^2/dF^2 ( 1/2 D(F)^2 E(T, F) Q )
z = (F^(1 - beta) - f^(1 - beta)) / (1 - beta)
D(F) = sqrt(alpha^2 + 2 alpha rho nu z + nu^2 z^2) F^beta
E(T, F) = exp(rho nu alpha Gamma(F) T),  Gamma(F) = (F^beta - f^beta) / (F - f)
```

with absorbing boundaries that collect probability mass at F = 0 and at the top of
the grid. The E term is what lines up the ATM vol: at F = f, sqrt(E) averaged over
time gives the rho beta nu alpha T / 4 term in Hagan's formula. The grid is uniform
in y = int dz / sqrt(alpha^2 + 2 alpha rho nu z + nu^2 z^2), in which the forward has
roughly unit local vol, and z(y) has a closed form,
(alpha / nu)(sinh(nu y) + rho (cosh(nu y) - 1)). For beta < 1 the left edge is the y
of F = 0 when that lies within five standard deviations.

`sabr_pde.solve` discretizes in finite-volume form: each node carries the mass of
its cell and the flux between cells is the difference of M Q over the gap. The
matrix is tridiagonal with the two boundary masses as extra unknowns, and its
columns sum to zero against both (1, w_j, 1) and (F_0, w_j F_j, F_n), so any linear
time step conserves total mass and the forward exactly: both come out at 1e-14 on
every test case, T = 10 included. Time stepping is TR-BDF2 (a trapezoid stage to
t + 0.59 dt, then BDF2), which Le Floc'h and Kennedy single out for this problem.
Plain Crank-Nicolson rings on the initial delta: with 10 steps over 10 years it
leaves node masses as low as -0.2, where TR-BDF2 stays positive at every step count
I tried. The delta is split between the two nodes around f so that mass and mean
are exact from the start. Calls are sums over the node masses, so prices are convex
and decreasing by construction, and linear between nodes. On a lognormal case that
interpolation costs under 0.1 bp of vol at 800 nodes.

Checks: with nu = 0 the equation is CEV with absorption, which has a closed form
(non-central chi-square, Schroder 1989). Prices converge to it at second order
(error 1.4e-4, 3.5e-5, 8.6e-6 of the forward at 100, 200, 400 nodes), and the mass
absorbed at zero converges to the incomplete gamma formula, 0.209612 against
0.209611 at T = 8. With beta = 1 and nu = 0 it is Black-Scholes to 0.07 bp. At
T = 0.5 it agrees with Hagan's formula to 0.14 bp at the money and 1.7 bp one
standard deviation out. The 400 x 100 solve takes 10 ms.

![Arbitrage-free SABR](img/sabr_arbfree.png)

On the rates-like example above, Hagan's density reaches -65 near zero and the PDE
density stays positive, with 4.4% of the mass absorbed at F = 0. Neither is exact
SABR, so the green points are a direct simulation (Euler for F with absorption,
exact lognormal steps for sigma, 2000 steps, 200k paths). At 10% of the forward the
simulation gives 37.7% vol, the PDE 40.0% and Hagan 46.4%; at the money 12.5%, 13.1%
and 13.3%. The PDE is closer at every strike, but both sit above the simulation:
nu sqrt(T) = 1.26 is far outside where the expansion is accurate, and the
simulation absorbs less mass (3.0%). With alpha = 0.0873, beta = 0.7, rho = -0.48,
nu = 0.47, f = 3.25% the picture is the same: simulation 21.5% at the money, PDE
24.3%, Hagan 25.1%.

On the 2026-10-23 20:00 UTC SPY fits, none of the 27 expiries has a negative Hagan
density within six standard deviations below the forward, with beta = 1 or 1/2. The
problem needs a forward that is close to zero relative to its vol, as with low
rates. An equity forward sits many standard deviations above zero.

---

[All write-ups](README.md) · Next: [Local-stochastic volatility](lsv.md)
