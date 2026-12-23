# Heston

## Heston and Fourier pricing

With X = ln(F_T / F), Heston's characteristic
function is exp(C + D v0) with closed-form C and D. The textbook form takes a complex
log whose argument winds around the origin. For Fang and Oosterlee's parameters at
T = 10 it first jumps at u = 0.76, by up to 1.6. `Heston.cf` uses the equivalent form
from Albrecher et al. ("the little Heston trap"), which stays on the principal
branch, and a test checks both. `fourier` has three pricers that take any
characteristic function:

- `lewis`: one integral per strike along Im u = -1/2, with adaptive quadrature. It
  takes 1.4 ms per strike and serves as the reference.
- `carr_madan`: the damped call price on an FFT grid of 4096 log-strikes, Simpson
  weights, cubic interpolation. 1000 strikes take 0.9 ms, accurate to about 3e-7. The
  damping alpha = 1.5 needs E[S_T^2.5] to be finite. Heston moments explode at a
  finite time, and with xi = 1, rho = 0.3 and T = 5 they already have, so the price
  comes out 13 off.
- `cos`: Fang and Oosterlee's cosine expansion of the density on [a, b]. Puts are
  priced directly and calls by parity, so the payoff coefficients stay bounded. The
  error falls exponentially in N.

Fang and Oosterlee size [a, b] from the cumulants: c1 +- L sqrt(c2 + sqrt(c4)) with
L = 12. I derived c2 myself, as Var(I)/4 + E[I] - Cov(I, M) with I the integrated
variance and M the martingale part of X, because the expression I first copied went
negative for some parameters. The tests check c1 and c2 against finite differences
of log cf. c4 comes from a fourth difference of log cf. It matters: without it the
range at T = 1 is about +-2.1, too narrow for Heston's exponential left tail, and the
ATM price is off by 4e-5 no matter how large N gets. With it, `Heston.price` gives
5.7851554340 and 22.3189457912 for Fang and Oosterlee's T = 1 and T = 10 cases
(published: 5.785155450 and 22.318945791475) and matches NAG's 7.2743 with r = 2.5%.
The same rule makes the range very wide for long, high vol-of-vol cases: +-43 in log
space for Andersen's case I below, where N = 512 is 0.08 off and N = 2048 still
1.5e-5 off. So unless N is given, `price` doubles it from 128 until two passes agree
to 1e-11 F. 1000 strikes at T = 1 take 57 ms that way, 16 ms with N = 512 fixed. COS also agrees with Lewis to 1e-9 at N = 2048 for
four parameter sets, including rho = -0.95 and xi = 1. A 100k-path Euler simulation
lands within four standard errors. As xi goes to zero the price tends to
Black-Scholes at the average variance, and the gap halves each time xi does.

## Heston on SPY

`heston.calibrate` fits (v0, kappa, theta, xi, rho) to every
expiry at once by bounded least squares on the vol error, again weighted by one over
the spread, using only quotes between 5 and 95 delta. Model vols come from COS prices
of the out-of-the-money option, inverted with the same normalized solver as `iv`. On
the 2026-10-22 close it takes 2.1 seconds and gives v0 = 0.0276, kappa = 3.55,
theta = 0.0505, xi = 1.48 and rho = -0.67. That makes 2 kappa theta - xi^2 = -1.83,
far from the Feller condition, which is usual for an index. On an earlier snapshot
the same day, five different starting points ended within 0.02% of the same cost,
with kappa between 3.74 and 3.79 and xi moving with it: the flat valley Heston fits
are known for. Inside the band the per-expiry error is 0.17 to 0.87 vol points.
Outside it the model gives up. At the lowest 8-day strike, 31% below the forward,
it has 42% vol where the market has 83%. One diffusive variance factor can't build
that much skew in a week, which is the usual argument for jumps or rough
volatility. On
synthetic Heston smiles the calibration recovers the parameters to 1e-4, and still
does with every vol outside the band halved.

![Heston on SPY](img/spy_heston.png)

## Heston Monte Carlo

Euler with full truncation (negative variance floored at
zero in the drift and diffusion) is the usual baseline. Its bias is first order in
the step and large: on Andersen's case I (kappa = 0.5, xi = 1, rho = -0.9, T = 10) a
yearly step overprices the ATM call by 6.4 out of 13.08. The variance has an atom
near zero and a long right tail, and a Gaussian step fits that badly. Andersen's QE
scheme samples the next variance from a distribution that matches the exact
conditional mean m and variance s^2 of the CIR transition (a scaled noncentral
chi-square). When psi = s^2 / m^2 is at most 1.5 it draws a(b + Z)^2. Above that it
uses a mass p at zero plus an exponential tail, sampled by inverting the CDF at one
uniform. The log price follows the exact relation
ln S_{t+dt} = ln S_t + (rho / xi)(v_{t+dt} - v_t - kappa theta dt) + ..., with the
integrated variance replaced by the trapezoid. The martingale correction (QE-M)
swaps the constant K0 for -ln E[exp(A v_{t+dt})] - (K1 + K3/2) v_t, which has a
closed form in both branches, so E[S_{t+dt} | S_t] is exactly S_t. For rho > 0 that
expectation can be infinite at large steps, and `terminal` raises instead of
returning nonsense.

The tests check m and s^2 against scipy's noncentral chi-square, check that QE
samples hit them in both branches, and reproduce Andersen's Table 2: with a yearly
step and 1M paths, the biases at K = 70, 100 and 140 land within four combined
standard errors of his for Euler, QE and QE-M. `examples/heston_qe.py` reruns his
convergence study for the ATM call:

| 1/dt | Euler | QE | QE-M | Andersen's QE-M |
|---:|---:|---:|---:|---:|
| 1 | -6.362 | -1.033 | -0.245 | -0.233 |
| 2 | -3.708 | -0.355 | -0.142 | -0.133 |
| 4 | -2.031 | -0.052 | -0.006 | -0.002 |
| 8 | -1.094 | -0.000 | 0.007 | 0.006 |
| 16 | -0.533 | 0.006 | 0.006 | 0.005 |
| 32 | -0.280 | 0.019 | 0.019 | -0.009 |

Bias is exact minus Monte Carlo (Andersen's sign). The standard error is 0.013 for
QE and 0.014 to 0.029 for Euler. QE-M is unbiased within the noise from four steps
a year and plain QE from eight, while Euler at 32 steps is still 20 standard errors
out. In numpy a QE step
costs 1.8 Euler steps (42 s against 23 s for all six rows), mostly the `ndtri` call.
Antithetic pairs (U and 1 - U for the variance, Z and -Z for the price) only cut the
error by about 10% on these cases. The forward as a control variate does better, 4x
on a deep in-the-money call, and it makes put-call parity hold exactly, which a test
checks.

![QE bias](img/heston_qe.png)

---

[All write-ups](README.md) · Next: [SABR](sabr.md)
