# Earnings and correlation

## Earnings jumps read off the term structure

![Earnings jumps in the term structure](img/earnings_term.png)

Dubinsky, Johannes, Kaeck and Seeger (2019) model an announcement as a jump on a known
date: ATM implied total variance is sigma^2 tau for expiries before it and sigma^2 tau + J^2
for expiries after. Two post-event expiries then give J^2 = (w1 tau2 - w2 tau1) /
(tau2 - tau1), which is `earnings.two_expiry`. Single names now list weeklies, so
`earnings.jump_fit` uses all of them: implied variance is sigma^2 + J^2 / tau on the expiries
past the event, fitted by nonnegative least squares. `earnings.locate` tries every split
that leaves two expiries after the event and keeps the best one, so the options say where
the event is without an earnings calendar. Time is counted in NYSE sessions (`nyse.py`
has the holiday rules, Good Friday from the Easter computus and the Saturday and Sunday
observance), since a weekly spans five sessions and an announcement does not care about
weekends.

On the top 50 SPY names at 14:13 New York on 13 November 2026, with expiries out to 100
days, 12 names have a jump that explains at least 80% of the term structure's variance:

| name | event after | event before | ex-event vol | jump sd | normal move | R^2 |
|---|---|---|---|---|---|---|
| NVDA | 2026-11-16 | 2026-11-18 | 53.8% | 9.84% | 7.85% | 0.900 |
| WMT | * | 2026-11-20 | 25.1% | 6.75% | 5.39% | 0.989 |
| HD | * | 2026-11-20 | 26.5% | 5.28% | 4.22% | 0.998 |
| PANW | * | 2026-11-20 | 55.8% | 11.46% | 9.14% | 0.999 |
| AMAT | * | 2026-11-20 | 57.7% | 4.94% | 3.94% | 0.953 |
| LRCX | * | 2026-11-20 | 62.0% | 4.47% | 3.57% | 0.937 |
| INTC | * | 2026-11-20 | 66.2% | 4.76% | 3.80% | 0.881 |
| GEV | * | 2026-11-20 | 52.2% | 4.01% | 3.20% | 0.957 |
| COST | 2026-12-04 | 2026-12-11 | 20.9% | 4.02% | 3.20% | 0.900 |
| ORCL | 2026-12-11 | 2026-12-18 | 59.9% | 11.83% | 9.44% | 0.975 |
| JPM | 2026-12-31 | 2027-01-15 | 22.1% | 4.38% | 3.49% | 0.939 |
| WFC | 2026-12-31 | 2027-01-15 | 24.6% | 5.42% | 4.33% | 0.827 |

The star means the event sits before the first listed expiry (the snapshot was taken on a
Friday, after that week's weeklies expired). That is the original two-expiry setup, but a
term structure that simply decays fits it too. For AMAT, LRCX, INTC and GEV the jump could
be their own news or NVDA's report, which the NVDA weeklies put before the 18 November
expiry and which moves the AI names with it; one snapshot cannot tell the two apart. The
banks land before the January monthly, Oracle before the December one. Below the 80% cut
the split is mostly noise: JNJ, XOM and GS all got an event in December, and none of them
reports in December.

The "normal move" is E|X| = sqrt(2 / pi) J for a normal jump. Real earnings moves are often
bimodal, so the tests also price ATM options under a binary jump of +-m plus diffusion and
run the fit on those prices:

| diffusion vol | m | normal move / m | jump sd / m |
|---|---|---|---|
| 10% | 2% | 0.863 | 1.081 |
| 10% | 10% | 0.990 | 1.241 |
| 25% | 5% | 0.862 | 1.081 |
| 50% | 2% | 0.801 | 1.004 |
| 50% | 10% | 0.861 | 1.079 |

The true size always sits between the normal move and the jump sd. When the jump dominates,
the ATM option is a bet on |X| and the normal move reads m; when diffusion dominates, the
option is locally quadratic, prices the jump's variance, and the jump sd reads m.

For the realized side, `earnings.announcements` reads a company's SEC filings and keeps the
acceptance time of each 8-K with item 2.02 (results of operations). `reaction_session` maps
it to the session whose close first reflects it (after 16:00 New York goes to the next
session), `reaction_moves` takes the close-to-close log return of that session, and
`project` guesses the next date as last year's same-quarter filing plus 52 weeks. SEC asks
automated clients to send a contact in the User-Agent, so this part reads it from
`SEC_USER_AGENT`, and `examples/earnings_moves.py` skips the comparison when it is unset.

## Implied correlation and dispersion

![COR3M against the correlation that followed](img/dispersion.png)

If a basket with weights w_i had one pairwise correlation rho, its variance would be
sum w_i^2 sigma_i^2 + rho ((sum w_i sigma_i)^2 - sum w_i^2 sigma_i^2). Solving for rho with
the index's implied variance on the left gives implied correlation, `correlation.implied`.
Cboe's COR3M takes the 50 largest S&P 500 names and 3-month ATM vols. The rebuild reads
SPY's daily holdings file from State Street (an xlsx, parsed with `zipfile` and
`ElementTree`), keeps the top 50 and renormalizes. `vix.atm_vol` takes the call and put
implied vols at the strikes either side of the put-call parity forward, averages each pair
(the early-exercise premium in the American puts biases the parity forward, and the call
and put vols move in opposite directions from it) and interpolates to the forward. Each
name's 91-day variance is interpolated linearly in total variance between expiries.

At 14:13 New York on 13 November 2026 that gives 12.46, against a COR3M close of 11.88 the
day before. SPX is at 15.07% and the weighted single-name vol at 36.54%.

Earnings season pulls this number down. If an earnings jump is idiosyncratic it adds
w_i^2 J_i^2 / T to the index variance and J_i^2 / T to the name's variance, so it cancels in
the numerator and only inflates (sum w_i sigma_i)^2 in the denominator. The fix is to use
ex-earnings vols in the denominator only, which is the `jump` argument. Taking out the 12
located events moves implied correlation from 12.46 to 12.86; taking out every fitted jump
inside the 91 days (all 50 names, most of them reporting in late January) gives 13.37.

Realized correlation needs the same construction to be comparable. Over the last 252
sessions SPX realized 13.71% and the top 50 basket 16.11%, because the other 450 names
diversify the index. The equicorrelation solved against SPX is 10.46, against the basket
16.35, and the weighted average pairwise correlation is 12.76. Only the first is like for
like with COR3M. Held against the next 63 sessions of it:

| period | COR3M | realized | premium | share > 0 |
|---|---|---|---|---|
| 2010-2015 | 54.67 | 22.89 | 31.78 | 0.98 |
| 2016-2020 | 37.17 | 18.81 | 18.36 | 0.89 |
| 2021-2023 | 35.42 | 20.64 | 14.78 | 0.98 |
| 2024-2026 | 16.62 | 13.37 | 3.26 | 0.74 |

The early rows are biased: the realized side uses today's top 50 at today's weights, so in
2012 NVDA, AMD and TSLA carry weights they did not have, the weighted single-name vol is
too high and the realized equicorrelation too low. From 2021 the basket is close to the
real one. Over 2021 to August 2026 COR3M averaged 26.66 against 17.25 realized, a premium
of 9.41 correlation points (Newey-West se 1.77, 63 lags) that was positive 87% of the time.
That is the correlation risk premium Driessen, Maenhout and Vilkov (2009) find in index
options against single-stock options. It went sharply negative once, for windows that ran
into the April 2025 selloff, when realized correlation reached 0.40 with COR3M near 0.15.
The dispersion boom shows in the level: COR3M averaged 35 from 2021 to 2023 and 17 since.

---

[All write-ups](README.md) · Next: [Usage](usage.md)
