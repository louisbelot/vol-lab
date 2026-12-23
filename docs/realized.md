# Realized vol and variance swaps

## Realized volatility from daily bars

`realized.py` holds five estimators of daily variance over a rolling window. Close to close
uses squared log returns. Parkinson uses the high-low range, (ln H/L)^2 / (4 ln 2).
Garman-Klass adds the open-to-close return to the range. Rogers-Satchell uses
ln(H/C) ln(H/O) + ln(L/C) ln(L/O), which stays unbiased under drift, and Yang-Zhang combines
the overnight variance, the open-to-close variance and Rogers-Satchell with the weight
k = 0.34 / (1.34 + (n + 1) / (n - 1)), which makes it unbiased with both drift and
overnight gaps. Parkinson, Garman-Klass and Rogers-Satchell measure the session only, so
they miss the overnight variance unless it is added back.

The simulator (`realized.simulate`) draws each 5-minute step and then the exact maximum and
minimum of the Brownian bridge across it, M = (a + b + sqrt((b - a)^2 - 2 s^2 ln U)) / 2,
so the daily high and low carry no discretization bias. On 200,000 simulated days the mean
squared range is 4 ln 2 sigma^2 to 0.1% and the fourth moment is 9 zeta(3) sigma^4 to 0.2%
(Parkinson's 1980 values). The one-day efficiencies come out at 4.95 for Parkinson (4.91 in
closed form), 7.53 for Garman-Klass (7.4 in their paper) and 6.08 for Rogers-Satchell. With
21-day windows:

| simulated 21-day windows | close | Parkinson | Garman-Klass | Rogers-Satchell | Yang-Zhang |
|---|---|---|---|---|---|
| efficiency, no drift, no overnight | 1.0 | 4.9 | 7.4 | 5.9 | 6.9 |
| mean / true, 20% overnight, drift 0.5 sd a day | 1.26 | 0.90 | 0.84 | 0.80 | 1.00 |

![Realized vol estimators and HAR forecasts](img/spx_har.png)

The bars come from Yahoo's chart API for ^GSPC: 9,281 days from 1990-01-02 to 2026-11-06.
39 of 9,280 closes differ from CBOE's by more than a basis point, the largest by 2.44% on
2000-12-22, where CBOE repeats the previous close. The opens are not usable everywhere. The
open equals the previous close on 84% of days from 1990 to 2005, 29% in 2006 and 2007, 20%
from 2011 to 2013 and 0.1% since 2014, and `realized.stale_opens` flags those days. From
2014 to 2026 the overnight move carries 20.4% of close-to-close variance, and the range
estimators read a lower vol than close to close even with the overnight term added back
(Yang-Zhang 12.87 against 14.48 on average). That makes them better forecasts of next
month's close-to-close variance by squared error (RMSE 711 to 713 against 837 variance
points) and worse by QLIKE (0.736 against 0.655), which punishes forecasts that come in
low.

## HAR forecasts against VIX

`har.py` is Corsi's heterogeneous autoregression: next month's average daily variance on
the last day's, week's and month's averages, with optional extra regressors and a log
version (exponentiated with the residual variance correction). `har.forecast` refits at
every origin from cumulative X'X and X'y sums, so an expanding or rolling fit over 9,000
origins is one batched solve. A row only enters the fit at origin T once its target is
complete, at T - h, and a test checks that changing the data after T leaves every forecast
up to T unchanged. Losses are MSE and QLIKE (Patton's two robust losses for a noisy
proxy), compared with Diebold-Mariano statistics on Newey-West variances with h - 1 lags.

The target is SPX realized variance over the next 21 trading days. The window expands, and
the first forecast comes after 1,000 observations. The range proxy is the overnight squared
return plus the Garman-Klass day term, falling back to the squared close-to-close return on
stale-open days. RMSE is in variance points (annualized variance times 10,000).

| model | RMSE 1995-2026 | QLIKE 1995-2026 | DM QLIKE vs HAR | RMSE 2014-2026 | QLIKE 2014-2026 |
|---|---|---|---|---|---|
| random walk (last 21 days) | 663 | 0.441 | -4.20 | 837 | 0.655 |
| VIX^2 | 557 | 0.315 | 0.27 | 640 | 0.404 |
| a + b VIX^2 | 560 | 0.406 | -1.42 | 635 | 0.669 |
| HAR | 577 | 0.320 | | 686 | 0.412 |
| log HAR | 561 | 0.323 | -0.33 | 658 | 0.441 |
| HAR + VIX | 563 | 0.299 | 1.49 | 653 | 0.419 |
| log HAR + VIX | 543 | 0.294 | 1.55 | 635 | 0.422 |
| HAR range | 585 | 0.359 | -2.00 | 657 | 0.430 |
| HAR range + VIX | 560 | 0.328 | -0.33 | 640 | 0.461 |

The random walk loses clearly (DM -4.20). Past that, nothing separates by more than 1.6
standard errors. HAR with VIX has the best numbers on the long sample, and raw VIX^2, which
sits above realized variance by the premium, ties HAR. The full-sample fit with VIX puts
0.594 (Newey-West se 0.104) on VIX^2 and 0.181 on the weekly term, and the monthly term
drops to zero. The range proxy does not help. My reading is that the target is
close-to-close variance while the range proxy measures something 20% lower on the same
days, so it trades lower noise for a level the regression keeps having to correct.

## Variance swaps from the strip, and the premium

`varswap.strip` is the discrete replication behind the VIX, (2 / T) sum dK / K^2 Q(K) / D
minus (F / K0 - 1)^2 / T, and `vix.Term` now calls it. On a smooth smile the only kink in
the integrand is at the forward, where the slope of put minus call jumps by one, so the
trapezoid error is dK^2 / (6 T F^2) whatever the model. On a 30-day Heston strip from 0 to
400 with F = 100 that predicts 202.8 variance points at dK = 10 against 204.1 measured, and
the two agree to three decimals from dK = 2.5 down. Truncation goes the other way: strikes
from 85 to 115 miss 3.9 variance points, 70 to 130 miss 0.012. Under Merton jumps the strip
prices the log contract, sigma^2 + 2 lambda (E[e^J] - 1 - E[J]) (412.459 variance points,
matched to the third decimal), and not the expected quadratic variation (425). The
difference is the cubic term: per day, r^2 - 2(e^r - 1 - r) is about -r^3 / 3. On SPX since
1990 it averages 0.29 variance points a month, peaking at 116 for the month from 2020-02-21
and at -51 for the month from 2008-10-09.

![Variance swap strip and the variance risk premium](img/spx_vrp.png)

VIX^2 averaged 437 variance points against 324 realized over the next 21 days, a premium
of 113 (median 125), positive on 85.9% of days. Selling a 21-day variance swap at VIX^2
every 21 days with vega notional (P&L (VIX^2 - RV) / (2 VIX)) made 2.68 vol points a trade
on average with an sd of 7.82 and a skew of -5.4 over 441 trades, a Sharpe of 1.19. The
worst entries were 2020-02-10 (-78.4), 2008-09-04 (-51.7) and 2008-10-03 (-51.1).

Bollerslev, Tauchen and Zhou found that the premium predicts index returns, best at a
quarter. Here the annualized SPX log return over the next h days is regressed on VIX^2
minus last month's realized variance, with Newey-West errors on h - 1 lags:

| sample | 21 days | 63 days | 126 days | 252 days |
|---|---|---|---|---|
| 1990-2007 | t 2.25, R^2 0.015 | t 3.60, R^2 0.035 | t 3.10, R^2 0.032 | t 1.60, R^2 0.016 |
| 2008-2026 | t 0.12, R^2 0.000 | t 0.28, R^2 0.002 | t -0.21, R^2 0.000 | t -2.18, R^2 0.014 |

The effect is there in their sample, strongest at 63 days, and gone after 2008. Using the
out-of-sample HAR forecast in place of last month's realized gives the same split (t 2.38
at 63 days before 2008, 0.91 after). These are price returns without dividends or the bill
rate, and daily squared returns stand in for the paper's 5-minute realized variance.

## Simple variance swaps and Martin's bound

![SVIX and the premium term structure](img/svix_term.png)

Martin's simple variance swap pays the sum of squared forward moves scaled by the starting
forward, sum ((F_i - F_{i-1}) / F_0)^2. Because F is a martingale its increments are
orthogonal, so the expected payoff is var*(F_T / F_0) exactly, at any monitoring frequency
and with jumps. That variance is spanned by the strip with flat weights,
(2 / F^2) times the integral of undiscounted out-of-the-money prices over strike, where the
classical variance swap needs 1/K^2 weights and continuous paths. `svix.strip` uses
Cboe's strike selection and the same K0 correction as the VIX strip. Under any model with
a characteristic function the exact value is cf(-2i) - 1, which is `svix.from_cf`.

Checks: Black-Scholes gives (e^{sigma^2 T} - 1) / T, and the strip carries exactly the
same dK^2 / (6 T F^2) bias as the log-contract strip (both agree with the closed form to
1e-8 once it is removed, under Black-Scholes and under Merton jumps). On 400,000 Merton
paths monitored 12 times in three months the simple variance swap averages its strike
within 3 standard errors, while the squared-log-return swap averages k2 + k1^2 T / n, more
than 10 standard errors above the log contract that is supposed to price it.

Martin (2017) turns the same number into a lower bound on the expected market return:
E R - R_f >= var*(R) / R_f under his negative correlation condition (roughly, that the
market return and the stochastic discount factor move against each other). On SPX at 14:18 New York on 12 November
2026 (spot 7613.98):

| expiry | days | VIX-style | SVIX | VIX^2 - SVIX^2 (var pts) | bound (% a year) |
|---|---|---|---|---|---|
| 2026-11-20 | 8 | 16.83 | 16.30 | 17.6 | 2.66 |
| 2026-12-18 | 36 | 18.37 | 16.96 | 49.6 | 2.88 |
| 2027-03-19 | 127 | 20.58 | 17.75 | 108.7 | 3.18 |
| 2027-09-17 | 309 | 22.19 | 18.32 | 156.9 | 3.46 |
| 2028-12-15 | 764 | 23.12 | 18.32 | 199.0 | 3.66 |
| 2031-12-19 | 1863 | 22.05 | 18.46 | 145.1 | 4.28 |

So the bound says the market is priced to beat bills by at least 2.7% a year over a month
and 3.5% over a year; Martin's average from 1996 to 2012 was about 5%, in a higher-vol
sample. The gap between the two vols is skew. For a Levy log return with cumulants k_n,
VIX^2 T = k2 + k3 / 3 + k4 / 12 + ... while log(1 + SVIX^2 T) = k2 + k3 + 7 k4 / 12 + ...,
so a negative third cumulant pushes SVIX below VIX, more as the skew builds with maturity.
SVIX is also much steadier on the sparse LEAPS strips: the log contract puts 1/K^2 weight
on deep puts, where the long expiries have few strikes (35 on the 2031 strip), and the
VIX-style number moves by up to two vol points from one expiry to the next past a year while
SVIX moves by at most 0.15.

The right chart is the variance premium by horizon. Each Cboe index (VIX9D, VIX, VIX3M,
VIX6M, VIX1Y, all rebuilt elsewhere in this repo) is held against realized SPX variance
over the matching number of trading days, on the common sample since January 2011:

| index | implied | realized | premium (var pts, NW se) | short swap Sharpe |
|---|---|---|---|---|
| VIX9D | 19.26 | 17.17 | 75.9 (21.1) | 1.63 |
| VIX | 19.35 | 17.17 | 79.8 (35.0) | 0.77 |
| VIX3M | 20.94 | 17.21 | 142.6 (47.0) | 0.84 |
| VIX6M | 22.18 | 17.28 | 193.7 (55.5) | 0.34 |
| VIX1Y | 23.07 | 17.17 | 237.2 (66.3) | 0.47 |

Realized vol is flat at 17.2% across horizons and implied rises, so the premium in variance
points triples from nine days to a year. Per unit of risk it goes the other way: selling
the 9-day swap every 6 trading days has a Sharpe of 1.6, the 1-year swap 0.5, and the
Newey-West error bars widen with the overlap.

---

[All write-ups](README.md) · Next: [Delta and vega hedging](hedging.md)
