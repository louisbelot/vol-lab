# Stochastic rates

## Stochastic rates: Heston-Hull-White

![Heston-Hull-White](img/hhw.png)

A 10-year option is exposed to the rate as much as to the stock. In `hhw.py` the short
rate follows Hull-White, dr = lambda (theta(t) - r) dt + eta dW_r, fitted to any discount
curve, on top of Heston with three correlations (stock-variance, stock-rate,
variance-rate). Under the T-forward measure the forward F = S / P(t, T) has instantaneous
variance v + 2 rho_xr eta B sqrt(v) + eta^2 B^2 with B = (1 - e^{-lambda (T - t)}) / lambda. The
sqrt(v) cross term is what stops the model from being affine.

Grzelak and Oosterlee's H1-HW approximation replaces sqrt(v) there by its mean, which has
a closed form (v(t) is a scaled noncentral chi-square, so E sqrt(v) is a Kummer function).
With the variance-rate correlation at zero the characteristic function then factors into
plain Heston times a Gaussian with variance V(T) = integral of eta^2 B^2 + 2 rho_xr eta B
E sqrt(v), done by 128-point Gauss-Legendre. A nonzero variance-rate correlation adds two
more sqrt(v) terms (the measure change puts -rho_vr xi eta B sqrt(v) into the variance
drift, and the stock-variance covariance picks up the same amount); both get the same
treatment and leave an integral of the Heston D function against B E sqrt(v). Prices come
from COS.

The full model is simulated under the bank-account measure: QE for the variance, the
Hull-White state and its time integral drawn exactly as a correlated Gaussian pair, and
the log stock built from the variance increment the way Andersen's scheme does it, with
the rate shock sharing the variance's normal draw so all three correlations come out
right. Discounted stock is the control variate.

Checks: with eta at zero it is Heston to 1e-9. With constant variance it is
Black-Scholes-Hull-White, whose total variance is a closed-form integral, to 2e-5 in vol.
With both cross correlations at zero H1-HW is exact, and 100,000 paths agree within 3
standard errors at every strike. The H1-HW column of Grzelak and Oosterlee's Table 1
(T = 10, Feller badly violated) comes back to the second decimal at all ten points, and
our Monte Carlo sits inside their Monte Carlo error bars:

| rho_xr | K | H1-HW | our MC (se) | paper's MC (sd) |
|---|---|---|---|---|
| 0.2 | 40 | 25.87 | 25.98 (0.05) | 26.26 (0.22) |
| 0.2 | 100 | 18.55 | 18.35 (0.03) | 18.43 (0.24) |
| 0.2 | 180 | 17.55 | 17.27 (0.04) | 17.40 (0.22) |
| 0.6 | 40 | 26.21 | 26.51 (0.05) | 26.27 (0.14) |
| 0.6 | 100 | 19.84 | 19.26 (0.03) | 19.11 (0.10) |
| 0.6 | 180 | 18.92 | 18.32 (0.04) | 18.25 (0.11) |

So H1-HW is 0.6 to 0.8 vol points rich from the money up when rho_xr = 0.6. The cross
term in the real model moves with v, and v is correlated with the stock; freezing it at
its mean loses that. The paper reports the same bias. On a Heston with the Feller
condition met (kappa = 2, xi = 0.3, eta = 1%) the approximation is much better: the vol
change from adding rho_vr = 0.5 matches Monte Carlo to 0.03 points, against up to 0.6
points off with the variance parameters above. Dropping the rho_vr terms is worse still:
with eta = 2% the largest error goes from 0.8 to 1.7 points.

Negative stock-rate correlation is where H1-HW breaks outright. V(T) is negative while
2 |rho_xr| E sqrt(v) outweighs eta B, which for the 20% vol stock on the left with eta = 1%
and rho_xr = -0.3 lasts out to 21 years. The characteristic function then carries a factor
exp(+|V| u^2 / 2) and grows again after it has decayed. `price` scans for the point where
it is below 1e-15 and raises if it never gets there, instead of returning noise. Very short
maturities survive (|V| is tiny) and so do the longest ones (the Heston factor has decayed
far enough first), but everything from 0.5 to 14 years raises. There `mc_price` is the
answer, which is why the green line has a gap from 0.5 to 14 years and the green dots in
it come from Monte Carlo.

The left chart is the point of the exercise. Heston alone (dashed) puts the 30-year ATM
vol at 18.66%. Hull-White with a 1% rate vol and no correlation lifts it to 21.4%, and
rho_xr = 0.6 to 25.2%, while rho_xr = -0.3 takes 0.4 to 0.5 points off at 5 and 10 years.
At one year the rates add at most 0.3 points, so a short-dated calibration says nothing
about the long end.

## H2: sqrt(v) as a Gaussian state, and Heston-CIR

![H1 against H2 on Heston-Hull-White and Heston-CIR](img/hybrid_h2.png)

The fix Grzelak and Oosterlee propose for the H1 bias is to stop treating sqrt(v) as a
number. Fisher's square-root normal approximation of a chi-square says sqrt(v(t)) is close
to Gaussian, so H2 adds a state nu(t) with dnu = mu(t) dt + s(t) dW_v, driven by the same
Brownian motion as the variance, with mu and s chosen so nu(t) has the exact mean and
variance of sqrt(v(t)). Both are closed form: E sqrt(v) is the Kummer function from H1, its
time derivative follows from d/dz 1F1(a; b; z) = (a / b) 1F1(a + 1; b + 1; z), and
Var sqrt(v) = E v - (E sqrt(v))^2. The paper Taylor-expands Fisher's approximation for these
instead; the exact derivatives are just as cheap. At t = 0 they reduce to the Ito limits,
mu = (kappa (theta - v0) - xi^2 / 4) / (2 sqrt(v0)) and s^2 = xi^2 / 4.

Every covariance with a sqrt(v) in it then becomes linear in the state: rho_xr eta sqrt(v)
is rho_xr eta nu, and the covariances of nu with the stock and the variance,
rho s(t) sqrt(v) and xi s(t) sqrt(v), become rho s(t) nu and xi s(t) nu. The model is affine with time
dependent coefficients, but the Riccati system no longer has a closed form, so it goes to
`affine.py`: a general solver for E[exp(-integral r) exp(B0 . X_T)] when the drift is
K0(t) + K1(t) X and the covariance is H0(t) + sum_k X_k H1_k(t), by classical RK4 on
B and A, vectorized over the COS frequencies, with the coefficients evaluated once on the
half-step grid. The step count scales with xi times the largest frequency, since the
variance equation has an eigenvalue of size about xi u and RK4 goes unstable past
h |lambda| = 2.8 (at u = 100 and 100 steps over ten years it does).

Hull-White factors out of the curve: with r = phi(t) + y and y a zero-mean OU, the forward
characteristic function is exp((iu - 1) V(T) / 2) times the affine transform of
(x, v, y, nu), whatever P(0, t) is. Heston-CIR does not factor, and its cross term is
rho_xr eta sqrt(v r), a product of two square roots. `hcir.py` follows section 5 of the
paper: nu for sqrt(v), R for sqrt(r), and z = nu R with the Ito dynamics of the product,
dz = (nu mu_R + R mu_nu + rho_vr s_v s_R) dt + nu s_R dW_r + R s_v dW_v. That is six states;
each covariance is written out with sqrt(v) nu -> v, sqrt(v) R -> z and nu^2 -> v so the
matrix stays linear. H1-CIR freezes sqrt(v r) at E sqrt(v) E sqrt(r). The CIR Monte Carlo
uses QE for the rate as well as the variance, driven by the correlated normal.

Checks: the generic solver reproduces Heston and the CIR bond to 1e-9 and shows fourth
order convergence. Fed the H1 covariance it reproduces the closed-form H1-HW cf to 1e-8,
including the rho_vr terms derived separately by measure change. With the cross
correlations at zero, H2 equals the exact model; for Heston-CIR that exact model factors
into the Heston cf times the CIR Laplace transform E exp(-(1 - iu) integral r), and the
six-state solver matches it to 1e-11 at 2000 steps (1e-7 at the default). Both forward
cfs are martingales to 1e-12.

The chart is the worst error against 400,000 Monte Carlo paths over seven strikes at
T = 10, on the Grzelak-Oosterlee variance parameters (Feller badly violated). At
rho_xr = 0.5 and 0.7 H2 cuts the worst error by a factor of two to three in both models:

| model | rho_xr | K = 100: H1 / H2 error | K = 150: H1 / H2 | worst H1 / H2 |
|---|---|---|---|---|
| HHW | +0.3 | +0.27 / -0.03 | +0.40 / -0.09 | 0.40 / 0.10 |
| HHW | +0.7 | +0.70 / -0.02 | +0.95 / -0.26 | 0.95 / 0.33 |
| HCIR | +0.3 | +0.05 / +0.07 | +0.40 / -0.08 | 0.43 / 0.12 |
| HCIR | +0.7 | +0.25 / +0.22 | +0.87 / -0.23 | 0.89 / 0.43 |

The bigger win is on the negative side. H1 has no decaying cf for HHW at rho_xr < -0.1 and
for HCIR at any rho_xr < 0 (its frozen cross term makes the Gaussian factor's variance
negative). H2 keeps nu random, so the cross variance rho_xr eta nu enters through a state
and the cf decays. At rho_xr = -0.3 its worst error is 0.08 points for HHW and 0.10 for
HCIR, close to the Monte Carlo noise. What it does not fix is the far tail at strong
correlation: nu can go negative where sqrt(v) cannot, and with Feller violated this hard
sqrt(v) is not very Gaussian, so the wings are still 0.15 to 0.4 points off once
|rho_xr| reaches 0.5. One H2 smile at T = 10 takes about 1 s (H1: 0.03 s).

## SPX LEAPS: does the rate factor matter out to five years?

![SPX LEAPS fitted by Heston and H2-HW](img/spx_leaps.png)

`examples/spx_leaps.py` takes the nine SPX expiries past 0.9 years in the 17 November 2026
close snapshot (spot 7340.53, the longest is December 2031) and fits Heston and H2-HW
jointly to all of them inside the 10 to 90 delta band, weighted by inverse bid/ask width.
Forwards and discount factors come from the put-call parity regression at each expiry,
which is a box spread: the implied rate runs from 5.06% at 0.9 years to 5.26% at 5 years,
60 to 80 basis points over the 4.47% 52-week bill on the same day. SPX boxes usually price
above Treasuries; the H2-HW forward cf does not depend on the curve, so the gap only moves
discounting. Rate vol cannot be read off equity options, so the Hull-White leg is fixed at
eta = 1% and lambda = 0.05 and the fit is run at three stock-rate correlations:

| model | v0 | kappa | theta | xi | rho | RMSE 0.9 to 3.1 y | RMSE 4.1 / 5.1 y |
|---|---|---|---|---|---|---|---|
| Heston | 0.0454 | 0.810 | 0.0654 | 0.632 | -0.716 | 0.11 to 0.19 | 0.38 / 0.40 |
| H2-HW, rho_xr = -0.3 | 0.0452 | 0.875 | 0.0667 | 0.656 | -0.708 | 0.11 to 0.20 | 0.39 / 0.41 |
| H2-HW, rho_xr = 0 | 0.0456 | 0.765 | 0.0651 | 0.609 | -0.723 | 0.10 to 0.18 | 0.39 / 0.41 |
| H2-HW, rho_xr = +0.3 | 0.0462 | 0.729 | 0.0619 | 0.584 | -0.739 | 0.09 to 0.18 | 0.41 / 0.43 |

Out to five years the rate factor is a small correction that the equity parameters absorb.
With positive correlation the rates carry part of the long-dated variance, so the fit
lowers the long-run variance and the vol of vol (theta 0.0654 to 0.0619, xi 0.63 to
0.58) and gets slightly better from one to three years; negative correlation pushes the
other way. None of the fits separates from the others by more than the bid/ask: the 4 and
5 year smiles are 5 vol points wide, and every model misses them by about 0.4 points. The
H2-HW fits take 4 to 5 minutes each (started from the Heston solution) against 1 s for
Heston.

---

[All write-ups](README.md) · Next: [Earnings and correlation](single-names.md)
