# Rebuilding the VIX

## VIX from the SPX strip

`vix.py` follows Cboe's VIX methodology (version 6.0) and its mathematics methodology
step by step. Time to expiry is counted in whole minutes to the settlement instant (9:30
New York for AM-settled SPX, 16:00 for SPXW) over 525,600. The forward comes from the
strike where |call mid - put mid| is smallest, lowest strike on ties, and K0 is the
listed strike at or below it. Out-of-the-money puts are taken walking down from K0 and
calls walking up, skipping zero bids and stopping for good at the second zero bid in a
row; K0 itself uses the average of its put and call mids. Each strike contributes
dK / K^2 e^(RT) Q(K), where dK is half the gap between its selected neighbours (the
full gap at the ends), and sigma^2 = (2/T) sum - (F/K0 - 1)^2 / T. The last term
corrects for K0 sitting below F: the strip replicates the log contract around K0, not
F. Two terms bracketing the target are mixed linearly in total variance by minutes.

The check against Cboe is their own worked example. Appendix 4 of the methodology lists
every quote used on 27 September 2022 at 10:45:15 (`tests/data/vix_sample.csv`), and the
code reproduces every printed number from it: 34,484 and 44,954 minutes, F = 1962.89996
and 1962.40006, the strike ranges 1370 to 2125 and 1275 to 2200, the contribution sums
0.0006320516 and 0.0008314016, sigma^2 = 0.019233906 and 0.019423884, and VIX =
13.927842. Testing the minute count found a real bug: subtracting two New York datetimes
that share a tzinfo is wall-clock arithmetic in Python, so a window across the November
DST change came out an hour short. The count now goes through UTC.

On the 6 November 2026 close (SPX snapshot taken after the close, rates from that day's
bill curve instead of Cboe's bounded CMT spline):

```
 index  days        near        next    ours    Cboe
 VIX9D     9 2026-11-13 2026-11-20  27.175   27.18
   VIX    30 2026-12-04 2026-12-11  25.643   25.64
 VIX3M    93 2027-01-29 2027-02-19  24.604   24.60
 VIX6M   184 2027-04-16 2027-05-21  24.705   24.70
 VIX1Y   365 2027-09-17 2027-12-17  24.302   24.30
```

The expiry universe matters more than any formula detail. VIX, VIX9D and VIX3M use the
monthly SPX plus the SPXW expiring at the end of each week, minus SPXW on standard dates.
With that universe VIX6M came out at 24.04 and VIX1Y at 23.61. VIX6M matches with
standard monthly SPX only, and VIX1Y with the March quarterly cycle, which Cboe stated
when it launched the index in 2018. The VIX6M rule is inferred from this match; I could
not find it written down. The reason it matters: end-of-month SPXW expiries are listed
on a narrow strike range (3,200 to 9,800 against 800 to 12,000 for the monthly SPX), and
the truncated strip prices about a vol point less variance. The 30 April SPXW gives
23.47 while the 16 April SPX gives 24.72.

## VIX options and futures

VIX options settle on the VIX special opening quotation on a Wednesday morning, and
their underlying is the VIX future of the same expiry, not spot VIX. Put-call parity on
the option mids gives that future, and on the 6 November close it lands within 0.07 of
the CFE settlement for all nine monthlies (23.765 against 23.6945 in November, 22.050
against 22.051 in January). `vixopt.smile` turns out-of-the-money mids, bids and asks
into Black-76 vols on that forward. The VIX smile slopes up, the opposite of SPX: the
November options have about 1.5 vol at the forward and 2.7 at twice the forward.

The same strip replicates E[VIX_T^2] without a model. For any x, x^2 = K0^2 + 2 K0 (x - K0)
+ 2 int_0^K0 (K - x)^+ dK + 2 int_K0^inf (x - K)^+ dK, so E[VIX_T^2] = F^2 - (F - K0)^2 +
2 e^(rT) sum dK Q(K) over the VIX option strip. On the SPX side VIX_T^2 is the price at
T of the 30-day log contract, so E[VIX_T^2] = 10^4 (W(T + 30d) - W(T)) / (30/365), with W
the total variance curve of the SPX strips. `vixopt.forward_vix2` reads that off the
monthly SPX terms. The window always ends on a monthly SPX expiry, because VX expiries
are set 30 days before one.

```
    expiry  days       VX   parity |  sqrt E[VIX^2] VIX opts bid / mid / ask |    SPX | vol of vol
2026-11-18  11.7   23.695   23.765 |                 25.62 / 25.81 / 26.00 |  25.33 |       2.27
2026-12-16  39.7   22.184   22.161 |                 24.89 / 25.13 / 25.38 |  24.11 |       1.52
2027-01-20  74.7   22.051   22.050 |                 25.70 / 25.96 / 26.22 |  24.23 |       1.26
2027-02-17 102.7   21.936   21.975 |                 25.82 / 26.10 / 26.37 |  25.03 |       1.11
2027-03-17 130.7   21.700   21.746 |                 25.63 / 25.93 / 26.22 |  24.10 |       0.99
2027-04-21 165.7   21.777   21.796 |                 25.87 / 26.19 / 26.52 |  24.56 |       0.90
2027-05-18 192.7   21.725   21.719 |                 26.12 / 26.69 / 27.25 |  23.14 |       0.88
2027-06-16 221.7   21.675   21.692 |                 26.30 / 26.91 / 27.51 |  24.15 |       0.84
2027-07-21 256.7   21.875   21.871 |                 26.86 / 27.51 / 28.15 |  27.58 |       0.81
```

Both sides of Jensen's inequality show up. The futures sit 2 to 4 points under
sqrt E[VIX^2]. That gap is the concavity of the square root, priced through the vol of
vol in the last column, sqrt(ln(E[VIX^2] / F^2) / T), which falls from 2.3 at two weeks
to 0.8 at eight months. The less expected part is that the VIX option strip, even
replicated at its bids, prices a larger E[VIX_T^2] than the SPX strip for every monthly
through June, by 0.3 to 3 points. In a frictionless market the two numbers are the same
contract, so any model fitted to both smiles has to absorb that gap somewhere, which is
the joint SPX/VIX calibration problem (Guyon 2020) in its simplest model-free form. Two
caveats on the size. The SPX side is a truncated, discrete strip
whose long-dated monthly forwards are noisy (the July window jumps to 27.58 because the
July and August SPX strips disagree), and the deep VIX call wing is quoted near the
tick.

![VIX term structure and smiles](img/vix_term.png)

---

[All write-ups](README.md) · Next: [SPX and VIX together](spx-vix.md)
