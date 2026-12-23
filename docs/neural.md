# Neural networks

## Differential machine learning

A pricing function can be learned from simulated payoffs: draw a spot, simulate one path,
record the payoff, and regress. Each label is very noisy (a single path), but the
regression converges to the conditional expectation, which is the price. Huge and Savine
(2020) add the derivative of each payoff with respect to the inputs as a second label. For
a call that is 1{S_T > K} S_T / S, free with AAD and unbiased for the delta. The twin
network in `dml.py` returns y and dy/dx from one set of weights (the second half is the
backward sweep of the first), and the loss weighs both errors with the paper's
normalization. Training differentiates the backward sweep too, so the gradient goes through
softplus'' as well; it is written out in `loss_grad` and matches finite differences to
3e-10.

![Differential machine learning](img/dml.png)

On the Black-Scholes call from their notebook (K = 1.1, vol 0.2, one year left, spots
spread with vol 0.3), mean RMSE over 10 independent training sets on spots 0.5 to 1.6:

| paths | standard price | standard delta | differential price | differential delta |
|---|---|---|---|---|
| 256 | 0.0214 | 0.144 | 0.0121 | 0.067 |
| 1024 | 0.0164 | 0.081 | 0.0097 | 0.045 |
| 4096 | 0.0077 | 0.060 | 0.0052 | 0.021 |
| 8192 | 0.0050 | 0.039 | 0.0026 | 0.014 |

The differential delta from 1024 paths is about as good as the standard one from 8192.
The gain is larger with more inputs. On a call surface over (S, sigma, tau) with delta,
vega and dC/dtau labels, 4096 differential paths beat 16384 standard ones on all four
errors (price 0.0094 against 0.0122, vega 0.106 against 0.123). On a Bachelier basket
call with random correlations and the basket vol fixed at 0.2, the price error relative to
the spread of test prices is:

| assets | standard, 4096 | standard, 32768 | differential, 4096 |
|---|---|---|---|
| 1 | 0.043 | 0.020 | 0.023 |
| 5 | 0.143 | 0.041 | 0.035 |
| 10 | 0.293 | 0.059 | 0.064 |
| 20 | 0.529 | 0.145 | 0.086 |
| 30 | 0.658 | 0.227 | 0.127 |

The derivative labels tell the network that the price only depends on the basket
direction, which the values alone take many more paths to reveal.

Pathwise labels are wrong for discontinuous payoffs: a digital has pathwise delta zero on
every path, and training on that makes things far worse than no labels (delta RMSE 0.71
against 0.26). Glasserman and Karmarkar (2025) replace them with likelihood ratio labels,
payoff times z / (S sigma sqrt(T)), which are unbiased (delta RMSE 0.18). Their barrier
example is a down-and-out call monitored once, at T/2, with the barrier at 0.85;
`dmldata.down_out_price` gives the exact price and delta by quadrature over the monitoring
date, including the boundary term that pathwise labels miss, C(B) phi(z_B) / (S vol).
How much that matters depends on the strike. With K = 1 the option is nearly worthless at
the barrier, the pathwise bias is small, and the noisy LR labels lose to it. With K = 0.8
the option is worth 0.08 when it knocks out, pathwise labels are biased and LR labels are
too noisy to help at 1024 paths. A third label fixes both: by in-out parity the knock-out
is the vanilla minus the knock-in, so the label is the pathwise vanilla delta minus the LR
delta of the knock-in part. It stays unbiased and only knocked-out paths carry the noisy
weight. Mean RMSE over 10 training sets of 1024 paths:

| payoff | labels | price | delta |
|---|---|---|---|
| digital | none | 0.0309 | 0.258 |
| digital | pathwise | 0.1966 | 0.708 |
| digital | likelihood ratio | 0.0262 | 0.181 |
| down-out, K = 1 | none | 0.0127 | 0.079 |
| down-out, K = 1 | pathwise | 0.0073 | 0.043 |
| down-out, K = 1 | likelihood ratio | 0.0145 | 0.092 |
| down-out, K = 1 | pathwise + LR knock-in | 0.0078 | 0.041 |
| down-out, K = 0.8 | none | 0.0144 | 0.104 |
| down-out, K = 0.8 | pathwise | 0.0178 | 0.111 |
| down-out, K = 0.8 | likelihood ratio | 0.0174 | 0.120 |
| down-out, K = 0.8 | pathwise + LR knock-in | 0.0088 | 0.036 |

## Deep hedging with transaction costs

`deephedge.py` sells one three-month ATM call (S = K = 100, vol 0.2, 63 rebalances) and
hedges it with stock at a proportional cost per trade. A strategy is scored by entropic
risk, (1 / lambda) log E[exp(-lambda X)] for the P&L X before premium, which is the
indifference price: the premium at which a hedger with exponential utility is willing to
sell. The network follows Imaki et al.'s no-transaction band: from log-moneyness and time
left it outputs a band around the Black-Scholes delta, and the position is last step's
position clamped into it. That structure is what lets a network learn not to trade; a
network that outputs the position directly ("no band" below) cannot see its current
holding and pays almost the full delta-hedging cost. Because the network only sees
(moneyness, time), one forward pass covers every step and path, and the clamp is the only
loop; its adjoint runs backwards in time and the full gradient matches finite differences
to 1e-9.

![Deep hedging](img/deep_hedging.png)

The baselines are Black-Scholes delta, delta at Leland's adjusted vol, and Whalley and
Wilmott's band, Delta +/- (3 c S Gamma^2 / (2 lambda))^(1/3), which is the small-cost
asymptotic optimum for this exact utility. Indifference prices with lambda = 1 per dollar
on 50,000 test paths (Black-Scholes price 3.988):

| cost per trade | BS delta | Leland | Whalley-Wilmott | WW, lambda tuned | network, band | network, no band |
|---|---|---|---|---|---|---|
| 5 bp | 4.247 | 4.241 | 4.258 | 4.221 | 4.216 | |
| 20 bp | 4.734 | 4.676 | 4.559 | 4.521 | 4.498 | 4.648 |
| 50 bp | 5.773 | 5.481 | 5.055 | 5.014 | 4.952 | |

The band network is cheapest at every cost: 0.06 below Whalley-Wilmott with the same
lambda at 20 bp and 0.10 below at 50 bp, and 0.005 to 0.06 below it with a tuned lambda.
Whalley-Wilmott with the true lambda trades too
little: its band is the right shape but too wide at this rebalancing frequency, and at
5 bp it is worse than plain delta hedging. Picking its lambda on separate training paths
closes most of the gap. The learned band is narrower than the formula near the money and
does not overshoot below 0 or above 1 close to expiry, where the formula's gamma blows up.
At 20 bp the network trades 1.61 shares over the life against 3.02 for delta hedging, pays
0.32 in costs instead of 0.60, and takes a wider P&L (sd 0.61 against 0.49) in exchange.

## Neural calibration of rough Bergomi

Rough Bergomi has no characteristic function, so every smile is a simulation and a
calibration takes seconds. Horvath, Muguruza and Tomas (2019) train a network on simulated
surfaces once and then calibrate against the network. `neuralcal.py` does that with one
change that removes the maturity axis. With a flat forward variance xi, substituting
t = T s gives W^H_{T s} = T^H W^H_s in law, so log S_T has the law of a rough Bergomi at
maturity one with variance xi T and vol of vol eta T^H. The whole surface is then

    sigma(k, T) = sqrt(xi) g(log(xi T), eta T^H, rho, H, k / sqrt(xi T))

for a single function g of five numbers. The hybrid scheme obeys the same identity path by
path (same seed and step count: the two smiles agree to 1e-10 in the tests), so a training
label is one unit-maturity simulation and the network never sees T.

The training set is 32,768 Sobol points over the paper's ranges (xi 0.01 to 0.16, eta 0.5
to 4, rho -0.95 to -0.1, H 0.025 to 0.475) and maturities from a week to two years, each
with 16 random strikes between -3 and +2 standard deviations, priced with 20,000 antithetic
paths and the mixed estimator: 524,288 labels in 6.5 minutes on the C++ core. The network
is 5-64-64-64-1 with softplus units and reuses the differential ML code, so the backward
sweep that gave deltas there gives the Jacobian in the model parameters here.

![Neural calibration](img/neural_calibration.png)

Against a separate test set of 2,048 parameter sets simulated with 400,000 paths, the
error in percent of the implied vol is:

| region | mean | median | 95% | 99% | max |
|---|---|---|---|---|---|
| all strikes | 0.14 | 0.08 | 0.41 | 0.90 | 6.27 |
| -1.5 to +1 standard deviations | 0.12 | 0.08 | 0.38 | 0.85 | 6.27 |
| wings | 0.15 | 0.09 | 0.44 | 0.92 | 3.49 |

On a 20% vol the median is 0.016 vol points. The training labels carry a median standard
error of 0.19% each, more than twice the network's median error: the fit averages the
noise of neighbouring parameter sets, which is why 20,000 paths per label are enough.

Calibration is bounded least squares on the network with its analytic Jacobian (the chain
rule through the reduction; the H column picks up eta T^H log T). On 256 synthetic
surfaces, 6 maturities from 0.05 to 1.5 years by 8 strikes, drawn from the box and priced
with 200,000 fresh paths, always starting from the same point:

| parameter | median abs error | 90% | range |
|---|---|---|---|
| xi | 0.0001 | 0.0004 | 0.01 to 0.16 |
| eta | 0.0054 | 0.0148 | 0.5 to 4 |
| rho | 0.0015 | 0.0058 | -0.95 to -0.1 |
| H | 0.0014 | 0.0036 | 0.025 to 0.475 |

One calibration takes 6.3 ms and 9 evaluations. The fit RMSE has median 0.027 vol points
(95% 0.069, max 0.23), and Monte Carlo at the calibrated parameters is within 0.024 of the
surface at the median and 0.22 at worst over the first 64. The same least squares run
directly on Monte Carlo (20,000 paths, common random numbers, finite-difference Jacobian)
takes 2.8 s, 438 times longer, and stops at the same parameters (H and rho within 0.003
on average). A surface with its Jacobian costs 251 microseconds from the network and
55 ms by simulation without one.

A flat xi cannot follow a real term structure, so `calibrate(..., term=True)` frees one xi
per expiry and shares eta, rho and H. Read as a model, that is a piecewise-flat forward
variance curve with the fitted total variance at each expiry, and for a curve the scaling
is only approximate: the smile depends on where the variance sits before T and not only on
its total. On the SPY chain of 7 November 2026 (9 expiries from 9 to 327 days, 1,093 quotes
inside 5 to 95 delta) the fit takes 83 ms and gives H = 0.132, eta = 2.59, rho = -0.868
with an RMSE of 0.35 vol points. Repricing that curve with 400,000 paths:

| days | xi to expiry | forward xi | network RMSE | Monte Carlo RMSE | network minus Monte Carlo |
|---|---|---|---|---|---|
| 9.3 | 0.0613 | 0.0613 | 0.67 | 0.66 | 0.04 |
| 13.3 | 0.0684 | 0.0848 | 0.34 | 0.37 | 0.11 |
| 20.3 | 0.0603 | 0.0449 | 0.29 | 0.32 | 0.07 |
| 27.3 | 0.0598 | 0.0581 | 0.34 | 0.39 | 0.09 |
| 47.3 | 0.0589 | 0.0577 | 0.27 | 0.29 | 0.05 |
| 54.3 | 0.0585 | 0.0557 | 0.27 | 0.31 | 0.08 |
| 83.3 | 0.0576 | 0.0560 | 0.13 | 0.14 | 0.05 |
| 174.3 | 0.0616 | 0.0653 | 0.23 | 0.25 | 0.09 |
| 327.3 | 0.0689 | 0.0773 | 0.50 | 0.59 | 0.23 |

All in vol points. The flat-per-expiry shortcut costs 0.04 to 0.11 out to six months and
0.23 at eleven months, below the fit error at every expiry.

Sampling the whole parameter box also broke the mixed estimator. Its control variate is a
Black-Scholes price at variance rho^2 (max QV - QV), which for a far out-of-the-money
strike at small |rho| is around 1e-70 on almost every path while its exact mean is carried
by paths that never show up in the sample. The fitted coefficient then multiplies a mean
that is off by many standard errors, and prices came back as large as 1e21. The correction
the control applies equals -corr(X, Y) z se(X), with z the control's own z-score against
its known mean, so it is safe exactly when z is ordinary. The estimator now drops the
control for a strike when |z| > 5 and falls back to the conditional price alone.

---

[All write-ups](README.md) · Next: [Dividends and borrow](dividends.md)
