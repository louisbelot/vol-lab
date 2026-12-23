# Path-dependent volatility

![VIX against past SPX returns](img/spx_pdv_fit.png)

Guyon and Lekeufack (2023, Volatility is (mostly) path-dependent) write volatility as a
function of the index's own past:

    sigma_t = beta0 + beta1 R1_t + beta2 sqrt(R2_t)
    R1_t = sum_i K1(t - t_i) r_i,   R2_t = sum_i K2(t - t_i) r_i^2

with r_i daily simple returns, time in years on a 1/252 grid and 1,000 lags. R1 is a trend
(a weighted average return, annualized) and beta1 < 0 is the leverage effect; R2 is a
weighted average squared return and beta2 > 0 is volatility clustering. `pdv.fit`
regresses VIX on these with time-shifted power-law kernels K(tau) = Z (tau + delta)^-alpha,
normalized so the weights sum to one. For fixed (alpha1, delta1, alpha2, delta2) the betas
are an OLS problem, so the nonlinear search only sees the four kernel parameters (variable
projection), and a fit over 13,076 SPX returns takes 0.09 s.

On the paper's split (train 2000 to 2018, test 2019 to 15 May 2022):

| kernels | train R^2 | test R^2 | after the paper | beta0, beta1, beta2 | kernel parameters |
|---|---|---|---|---|---|
| TSPL | 0.947 | 0.863 | 0.735 | 0.052, -0.090, 0.868 | alpha = 1.13, 1.58; delta = 0.022, 0.050 |
| two exponentials | 0.948 | 0.870 | 0.727 | 0.051, -0.082, 0.869 | lambda1 = 50.6, 3.8; theta1 = 0.78; lambda2 = 17.0, 1.2; theta2 = 0.41 |

The paper reports train above 87% and test above 80% for VIX; the fitted TSPL shape
(alpha1 near 1.1 with a one-week shift, alpha2 near 1.6 with a two-week shift) lands on its
values. "After the paper" is 16 May 2022 to 13 November 2026, data nobody tuned on, and the
fit still explains 73% of VIX. The right panels show the two kernel families: two
exponentials match the power law over the first hundred days and then fall off, which costs
nothing in R^2 because the weight out there is tiny.

Two exponentials per kernel make the model Markovian (the four-factor PDV of Guyon and
Lekeufack, priced and calibrated by Gazzani and Guyon 2024):

    sigma_t = beta0 + beta1 R1 + beta2 sqrt(R2) + beta12 R1^2 1{R1 > 0}
    R1 = (1 - theta1) R1,0 + theta1 R1,1,   dR1,p = lambda1,p (sigma dW - R1,p dt)
    R2 = (1 - theta2) R2,0 + theta2 R2,1,   dR2,p = lambda2,p (sigma^2 - R2,p) dt

The discrete weights in the fit are exactly the continuous kernel averaged over each day,
(1 - e^{-lambda Delta}) e^{-lambda k Delta}, so `pdv.factors` reads the starting state off
the SPX history with no recalibration and the simulation picks up where the data stops.
`pdv.simulate` steps the factors with an exponential integrator (sigma frozen over a step,
four steps a day) in trading time, and sigma is clipped to [0, 1.5]. VIX_T^2 is
E_T[(1/D) int sigma^2] over the 30 days after T, estimated by regressing one inner path of
integrated variance on the factors at T: a quadratic in the four factors, powers of
sigma_T, and the integrated variance along the noise-free factor path, which carries most
of the curvature. Against nested Monte Carlo (20,000 inner paths) at 40 random states the
error is 0.61 vol points RMS, worst 2.7 points at a VIX of 54.

![PDV smiles on SPX and VIX](img/spx_pdv.png)

`examples/spx_pdv.py` prices the 13 November 2026 close with the state built from SPX
returns to that day. Fitted to VIX history, the model says sigma is 20.7 (VIX closed at
19.30) and prices every SPX expiry about 6 points above market ATM with less than half
the skew: VIX is a variance swap rate, which sits above ATM vol by the skew, so treating it as
sigma_t overstates the level. Keeping the kernels and calibrating only the four betas to
four SPX expiries (9 to 70 sessions) fits the smile to 0.15 to 0.19 vol points:

| | beta0 | beta1 | beta2 | beta12 |
|---|---|---|---|---|
| P, VIX history | 0.051 | -0.082 | 0.869 | 0 |
| Q, SPX smile | 0.113 | -0.379 | 0.230 | 0.693 |

The smile wants four to five times more leverage and much less clustering than history
does, plus the hockey-stick term. With those betas the VIX futures come out 0.5 to 0.7
points under market (18.93, 18.91, 19.82 against 19.44, 19.64, 20.29) and the VIX smile
misses by 16 points on December and 10 on January, too steep near the money and too flat in
the wings. The November expiry is two sessions away, and there the model is above market
near the money and far below its 250 to 330% wings. SPX alone does not pin down the VIX
smile here either, which is the joint calibration puzzle again.

---

[All write-ups](README.md) · Next: [Rough Bergomi](rough-bergomi.md)
