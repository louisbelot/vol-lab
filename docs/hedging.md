# Delta and vega hedging

## Delta hedging

`hedging.hedge` buys (or sells) an option at one vol, holds
-delta shares computed at a hedge vol, rebalances at every step of the given paths,
finances everything at r and charges a proportional cost on each trade (the initial
hedge included, the final unwind not). It returns the discounted P&L per path, the
cost paid, and the gamma P&L, the sum of 1/2 gamma S^2 (R^2 - sigma_h^2 dt) with R
the discounted return over each step.

![Delta hedging](img/delta_hedging.png)

Four results come out of it, each one a test:

- If the stock drifts at r, the hedge gains have mean zero step by step, so the
  mean P&L of an option bought at sigma_i and hedged at sigma_i is exactly
  V(sigma_r) - V(sigma_i) at any rebalancing frequency. Bought at 20% with 25%
  realized: 1.992 simulated against 1.982.
- Path by path, the P&L is the gamma P&L: correlation 0.9955 with daily
  rebalancing (right panel). Hedging at the implied vol makes the P&L depend on
  where the gamma was when the variance arrived. Hedging at the realized vol locks
  in V(sigma_r) - V(sigma_i) up to discretization noise (sd 0.55 against 0.99 on the
  same paths).
- Hedged at the true vol, the P&L sd of an at-the-money option is about
  sqrt(pi/4) vega sigma / sqrt(N) (Derman and Kamal). The error is a sum of
  1/2 gamma S^2 sigma^2 (Z^2 - 1) dt terms with variance
  (dt / 2) int E[(gamma S^2 sigma^2)^2] dt. For an ATM option the integral is
  S^2 sigma^2 / 4 (the time integral is int dt / sqrt(T^2 - t^2) = pi/2), so the sd
  is S sigma sqrt(T / 8N), which is the formula since vega = S sqrt(T / 2 pi). Simulated against formula: 0.950 and
  0.976 weekly, 0.436 and 0.443 daily, 0.219 and 0.222 four times a day. It is an
  asymptotic result and runs 4% high with monthly rebalancing.
- With a cost of c per unit of value traded, the expected cost per step is
  c S E|d delta| = c gamma S^2 sigma sqrt(dt) sqrt(2/pi), the same order as a gamma
  P&L term. Leland folds it into the vol: sigma_L^2 = sigma^2 (1 + 2 c sqrt(2/pi) /
  (sigma sqrt(dt))) for a short option. Selling an ATM call at 20% and hedging daily
  at c = 10 bp loses 0.555 on average. Selling and hedging at Leland's 21.23% loses
  0.053, and 0.054 of that is the cost of buying the initial delta, which Leland's
  argument leaves out.

## Heston Greeks on many states

A hedging simulation needs the model price, delta and
variance sensitivity of every option on every path at every date. Heston's characteristic
function is exp(C(u, tau) + D(u, tau) v), so C and D are computed once per maturity and
each path only adds v D(u) inside one exponential. `heston.state_greeks` takes arrays of
forwards and variances and evaluates the COS series for all of them with one interval:
its lower end comes from the largest variance and its upper end from the smallest. The
delta comes from differentiating the put payoff, dP/dF = -D E[e^z 1(z < -ln(F/K))], whose
COS coefficients are the chi terms alone, and dP/dv multiplies each term of the series by
D(u). With N = 1024 and L = 10 the prices are within 2e-6 of the adaptive single-state
pricer from one day to one year, for variances from 0.005 to 0.35, and both Greeks match
finite differences. Low variance with a vol of vol of 1.48 is the hard case: the density
is sharp and N = 256 was off by 2e-3.

## Vanna-volga

Castagna and Mercurio price an option off three quotes (25 delta put, ATM,
25 delta call) as its Black-Scholes price at the ATM vol plus the smile cost of the three
options that match its vega, vanna and volga. With every Greek at the ATM vol, vanna is
-vega d2 / (S sigma sqrt(T)) and volga is vega d1 d2 / sigma, and d1 d2 = d2^2 + sigma
sqrt(T) d2. Writing y_i = x_i vega_i / vega, the three conditions become sum y_i p(d2_i) =
p(d2) for p = 1, d2 and d2^2, which is quadratic interpolation in d2, and d2 is linear in
ln K. So the weights are the Lagrange basis in ln K times a vega ratio, which is the closed
form in `vannavolga.weights`; a test checks it against a 3 x 3 solve to 1e-11.
`second_order` is their second-order vol approximation, rewritten as sigma_2 + q /
(sigma_2 + sqrt(sigma_2^2 + d1 d2 q)) so that it has no 0/0 at the money.

![SPY vanna-volga](img/spy_vannavolga.png)

On SPY (2026-10-29 01:31 UTC quotes, pillars at the quotes nearest 25 delta put, the
forward and 25 delta call) the method reprices every quote between the pillars to 0.01 to
0.04 vol points, and the second-order formula is as good. Between 10 and 90 delta it is off
by 0.32 to 0.76 vol points RMSE against 0.03 to 0.13 for a butterfly-free SVI fit. Below
the put pillar the vanna-volga smile turns over and falls while the quotes keep rising:
three quotes and a quadratic in ln K cannot carry an equity put wing. The method was built
for FX smiles, which are closer to symmetric.

## Vega, vanna and volga hedging

`vegahedge` sells a 3 month 90 put under the Heston
parameters calibrated to SPY earlier (v0 = 0.0276, kappa = 3.55, theta = 0.0505, xi = 1.48,
rho = -0.67) and hedges it on 2,000 QE paths. Every option is marked with the Heston price
on every path, so the market is the model and the trader's Greeks are what change. The
strategies: stock at the Black-Scholes delta (at the option's own implied vol), at the
Heston delta, and at the minimum-variance delta; stock plus a 6 month ATM call against vega,
with Black-Scholes or Heston ratios; and stock plus 6 month 90, 100 and 110 strike options
matching Black-Scholes vega, vanna and volga. The P&L is the sum of holdings times price
changes, so with r = 0 every strategy has mean zero under the pricing measure, and every
simulated mean is within 0.6 standard errors of it.

![Vega hedging](img/vega_hedging.png)

sd of the P&L, per 100 of spot (the put is worth 0.976):

| rebalances | 4 | 12 | 21 | 63 | 126 | 252 |
|---|---|---|---|---|---|---|
| BS delta | 2.149 | 1.571 | 1.483 | 1.378 | 1.344 | 1.303 |
| Heston delta | 2.430 | 1.849 | 1.766 | 1.657 | 1.622 | 1.585 |
| min-variance delta | 1.968 | 1.445 | 1.363 | 1.276 | 1.247 | 1.210 |
| BS vega, 6m | 1.342 | 0.821 | 0.717 | 0.554 | 0.494 | 0.446 |
| vanna-volga, 6m | 1.094 | 0.759 | 0.681 | 0.577 | 0.536 | 0.494 |
| Heston vega, 6m | 1.186 | 0.688 | 0.576 | 0.349 | 0.253 | 0.180 |

- The Heston delta is the worst hedge. It is dV/dS with v held fixed, but with rho = -0.67
  a spot drop comes with a variance rise. Regressing dV on dS gives dV/dS + rho xi
  (dV/dv) / S, the minimum-variance delta, and it beats both deltas at every frequency.
  The Black-Scholes delta at the option's own implied vol sits between the two.
- With the 6 month call against vega, only the Heston ratios keep improving at the 1 /
  sqrt(N) rate of a complete-market hedge: 0.349 to 0.180 from daily to four times a
  day, a ratio of 0.52. Black-Scholes ratios go from 0.554 to 0.446. What is left is model
  error: the Black-Scholes vega of a 3 month put and a 6 month call do not move together
  the way their exposure to v does.
- Matching vanna and volga as well helps when rebalancing is rare (1.09 against 1.34 with
  four rebalances, when vol moves between trades are large) and is slightly worse than
  plain vega daily (0.577 against 0.554). Heston has one vol factor, and the extra
  Black-Scholes sensitivities measure the wrong thing more precisely.
- My first run also hedged with 3 month options. A hedge that expires with the target loses
  its vega in the last days, the ratio blows up, and the P&L sd came out at 5e10. A desk
  would roll into a longer option, so the study only uses 6 month hedges.

## Vanna-volga hedging under SABR

Heston has one mean-reverting variance factor, and the
three-option vanna-volga hedge above did no better than plain vega. The same study under
lognormal SABR (beta = 1, alpha = 0.2, rho = -0.6, nu = 1), where the vol itself is a
geometric Brownian motion, is closer to the dynamics vanna and volga are meant to capture.
`sabr.paths` simulates alpha exactly and steps ln F conditionally on the alpha path:
since d alpha = nu alpha dZ, the correlated part of the integral of alpha dW is
rho (alpha_{t+dt} - alpha_t) / nu exactly, and the rest is Gaussian with variance
(1 - rho^2) times the integrated variance (trapezoid rule). `vegahedge.sabr_book` marks
every option on every path with Hagan's formula at the path's (F, alpha). The SABR delta
and vega are bumps of that price in F and in alpha. The Bartlett delta is the SABR delta
plus rho nu / F times the alpha sensitivity, the same minimum-variance correction as for
Heston (`pnl(..., rho_xi=rho * nu)`). Same short 3 month 90 put, same 6 month hedges, 4,000
paths.

![Vanna-volga under SABR](img/sabr_hedging.png)

sd of the P&L, per 100 of forward (the put is worth 1.122):

| rebalances | 4 | 12 | 21 | 63 | 126 | 252 |
|---|---|---|---|---|---|---|
| BS delta | 1.676 | 1.173 | 1.012 | 0.847 | 0.817 | 0.789 |
| SABR delta | 1.785 | 1.296 | 1.138 | 0.981 | 0.953 | 0.928 |
| Bartlett delta | 1.635 | 1.128 | 0.971 | 0.807 | 0.778 | 0.750 |
| BS vega, 6m | 1.196 | 0.728 | 0.561 | 0.332 | 0.241 | 0.180 |
| SABR vega, 6m | 1.195 | 0.728 | 0.560 | 0.328 | 0.232 | 0.168 |
| vanna-volga, 6m | 1.044 | 0.668 | 0.516 | 0.308 | 0.230 | 0.173 |

- Here vanna-volga is the best hedge up to 126 rebalances: 1.044 against 1.196 with four,
  0.308 against 0.332 daily. With nu = 1 the implied vols move a lot between trades, and
  vol of vol is what volga prices; the -0.6 spot-vol correlation is what vanna prices. In
  Heston the same Black-Scholes sensitivities measured the wrong thing.
- BS vega and SABR vega ratios are almost the same hedge. With beta = 1 every implied vol is
  close to alpha times a function of K/F, so a Black-Scholes vega ratio already scales with
  the right factor. At 252 rebalances SABR vega edges ahead (0.168 against 0.180 and 0.173).
- The deltas repeat the Heston story: holding alpha fixed (SABR delta) is the worst, and the
  Bartlett correction beats Black-Scholes at every frequency.
- The means are not zero, and the reason is the marks. Under simulated SABR (400,000 paths)
  Hagan's formula is rich by 0.025 on the 3 month 90 put and by 0.077 on the 6 month 90
  put, and cheap by 0.033 on the 6 month 110 call. A short put marked rich earns that
  difference on average: daily, the delta and vega hedges make +0.017 to +0.023 (se 0.005 to
  0.016). Vanna-volga buys the rich 90 put and sells the cheap 110 call, and loses 0.025
  (se 0.005). The study measures hedge noise; the drift is the price of marking with an
  approximation, and a desk using Hagan's vols would see the same thing.

## Gamma scalping on SPX

`scalp.scalp` buys a 21 trading day ATM straddle on every
close from 1990-01-02 to 2026-10-02 (9,252 of them), prices it with Black-Scholes at an
entry vol, and hedges it on the closes until expiry. The data is CBOE's daily SPX and VIX
history. Rates and dividends are set to zero. P&L is quoted in vol points: dollars divided
by the straddle's vega at entry, so a 1990 straddle on SPX at 350 and a 2026 one at 7,500
are on the same scale.

![Gamma scalping](img/gamma_scalping.png)

VIX averaged 19.43 and the realized vol of the next 21 closes 15.33, and VIX was above
realized on 85.9% of entry dates. Priced at VIX, the hedged straddle lost 4.17 vol points
on average (21.9% of its premium) and made money 14.5% of the time. That overstates what a
straddle buyer pays, because VIX is a 30 day variance swap rate: it integrates the whole
smile, and on an index with a put skew it sits above ATM vol. On the 2026-10-28 SPY surface
(SVI per expiry, interpolated to 30 days) the variance swap came out at 16.90 against a
VIX close of 16.91, and ATM vol at 13.31, a ratio of 0.788. Priced at 0.788 VIX the mean
P&L is 0.00 vol points, and the break-even is 0.798 VIX. So most of the VIX premium is
the skew, paid by OTM put buyers, and the ATM straddle is close to fair over 36 years.
That rests on one day's ratio applied to every year. The ratio moves with the skew, and
there is no free ATM vol history to do better.

The distribution is the usual long-vol shape: median -0.72, 40.4% winners, the best entry
2008-10-07 (+57.9) and the worst 2008-12-08 (-27.9). Summed over non-overlapping months,
2008 made 101 vol points, 2020 made 50 and 2022 made 39, while 1990 lost 41 and 2021 lost 28.

On daily closes the P&L correlates 0.971 with sum 1/2 Gamma S^2 (R^2 - sigma^2 dt), with a
residual sd of 1.39 vol points against 4.94 for the P&L itself. The residual is what the
formula drops (third order terms and gamma changing within a day), and it is largest on
the biggest moves: the 1% of entries with the largest residual have a median largest daily
move of 4.9%, against 1.9% for all entries.

The hedge vol matters less than expected. Hedging at the entry vol gives an sd of 4.94,
at each day's VIX (scaled by the same 0.788) 5.13, and at the realized vol of the window,
known only in hindsight, 6.14. On GBM paths the realized-vol hedge is much quieter (0.34
of the implied-vol hedge's sd over a year, in the tests), because it locks in
V(sigma_realized) - V(sigma_implied). That is linear in the vol difference, while the
implied-vol hedge collects gamma-weighted variance and gamma fades once the index trends
away from the strike. Across entries the dispersion is mostly the vol outcome itself, so
locking it in more tightly spreads the results out: the difference between the two hedges
correlates 0.60 with realized minus implied vol and 0.38 with the size of the move.

Rebalancing at 2 bp per unit of index traded (about half an E-mini tick at today's level),
with tracking error the sd of the P&L before costs minus the daily-hedged P&L:

| rule | trades | cost (vp) | tracking (vp) |
| --- | --- | --- | --- |
| daily | 21.0 | 0.240 | 0 |
| every 2 days | 11.0 | 0.179 | 3.16 |
| every 5 days | 5.0 | 0.121 | 5.76 |
| band 0.05 | 15.7 | 0.181 | 0.90 |
| band 0.10 | 13.4 | 0.145 | 1.68 |
| band 0.20 | 10.5 | 0.102 | 3.20 |
| Whalley-Wilmott, g = 1000 | 15.6 | 0.180 | 0.78 |
| Whalley-Wilmott, g = 100 | 12.6 | 0.142 | 1.53 |
| Whalley-Wilmott, g = 10 | 9.2 | 0.102 | 2.86 |

A band holds the hedge while it is within a fixed distance of the Black-Scholes delta and
trades to the nearest edge when it leaves. Whalley and Wilmott's band has half-width
(3 lambda S Gamma^2 / (2 gamma))^(1/3), with lambda the proportional cost and gamma the
absolute risk aversion, so it is widest near the strike close to expiry, where delta
swings the most per point and chasing it costs the most. The study sets gamma = g / S0
so the band means the same thing at every index level. At equal cost the
Whalley-Wilmott band tracks daily hedging 9 to 14% more closely than a fixed band, and
both beat the calendar by a wide margin: hedging every second day costs as much as the
0.05 band and tracks 3.5 times worse.

## Backtesting delta-hedged options on real quotes

![Rolling short straddle books on SPY](img/spy_backtest.png)

`backtest.run` replays a merged timeline of Cboe chain snapshots and daily closes. Options
trade only when a snapshot has them quoted, at the bid or ask (`fill=1`) or anywhere
inside (`fill=0.5` pays half the half-spread). Shares are rebalanced to the Black-Scholes
delta at every event, at a cost in bp of notional, and cash earns the bill rate. Each leg
keeps the implied vol and carry of its last quote: the carry comes from put-call parity on
its own expiry, so SPY's December dividend sits in the forward instead of in the vol.
Between snapshots a leg is marked at Black-Scholes with that vol; at expiry it settles at
the close.

Every step's change in equity splits into delta, gamma (Gamma dS^2 / 2), theta, vega
(vega times the change in quoted vol), a residual for everything higher order, financing
and costs. The pieces sum to the equity curve to 1e-9 by construction, which the tests
check on a path with moving vols, spreads, rates and stock costs. The gain of one trade is
what Bakshi and Kapadia (2003) call the delta-hedged gain, here with real fills.

    from vollab import backtest as bt
    events = bt.timeline(bt.last_per_session(bt.quote_events(snaps, root="SPY")), closes)
    res = bt.run(events, bt.once(t0, bt.straddle(30)), r=0.04, stock_cost=0.5e-4)
    res.attribution()

Two checks against outside numbers, on simulated Black-Scholes chains with 600 paths and
32 rebalances over 30 days. With realized vol equal to implied, the hedging error of an ATM
call has sd 0.351 per share against 0.358 from Derman and Kamal's sqrt(pi/4) vega sigma /
sqrt(N). With the two vols different, the mean gain should be
(sigma_r^2 - sigma_i^2) / 2 times the integral of E[Gamma S^2] over the life, and with
lognormal S that expectation is a Gaussian integral:

    E[Gamma_t S_t^2] = K phi(x / sqrt(v)) / sqrt(v),   v = sigma_i^2 (T - t) + sigma_r^2 t,
    x = ln(S0 / K) - sigma_r^2 t / 2 - sigma_i^2 (T - t) / 2

which gives 0.5716 per share at 25% realized against 20% implied; the backtester gets
0.5716 (se 0.021). At 15% it is -0.5717 against -0.5741 (se 0.014).

On SPY there are eight quoted sessions between 19 Oct and 17 Nov 2026 (the snapshots
`chains.fetch_cboe` happened to cache), so `examples/spy_backtest.py` sells one contract
set at each of the first seven and hedges at the 20 closes in between:

| short, hedged daily | mean gain | gain / S | wins |
|---|---|---|---|
| ATM straddle, 7 days | $53 | 7 bp | 3 of 7 |
| ATM straddle, 30 days | -$1,876 | -245 bp | 0 of 7 |
| 25 delta strangle, 30 days | -$1,187 | -155 bp | 0 of 7 |
| 25 delta put, 30 days | -$719 | -94 bp | 1 of 7 |

Seven trades in one month is an anecdote, not a premium estimate. It happens to be a month
where SPY fell 4.4% on 5 November: the 30-day straddles sold at 13.4 to 15.5% implied saw
22 to 27% realized, and gamma lost $2,800 to $3,500 per straddle against $660 to $1,450 of
theta. The one sold on 6 November at 20.2% saw 21.1% and lost $107. Unhedged, the same
30-day straddles lose $1,032 on average instead of $1,876: after the drop the short puts
were long delta, so the hedge was short shares, and the rebound to 760 cost the hedge
money the unhedged straddle kept. Crossing the spread costs $29 to $107 a straddle round trip; at mid the mean is
-$1,817.

The after-hours trap: the 17 Nov snapshot was taken at 20:04 New York time and its
`current_price` was 737.42, an after-hours print, while the options were quoted against the
4:00 close of 732.44. Hedging at 737.42 put a -85% annual carry on the 3-day expiry and a
$2,858 residual on the last step of the 30-day book. Snapshots taken after the close now
use the payload's `close` field, and the residual on that step is $36.

---

[All write-ups](README.md) · Next: [Neural networks](neural.md)
