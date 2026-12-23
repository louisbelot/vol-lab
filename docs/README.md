# vol-lab: write-ups

Each page has the method, the checks and what it says about real SPY, SPX or VIX
quotes. Figures are in [`img/`](img), and the script behind each one is in
[`examples/`](../examples).

## Pricing

- [Vanilla options](vanilla.md): Implied vol, trees, PDEs, fast American pricing, Longstaff-Schwartz, variance reduction and Asians.
- [Barriers](barriers.md): Closed forms, discrete monitoring, double barriers and vanna-volga against local vol and Heston.
- [The C++ core](cpp-core.md): Seven kernels behind a C ABI, thread-independent random numbers, and timings against numpy.
- [Adjoint Greeks](aad.md): A reverse-mode tape through the Heston and rough Bergomi simulators, and what goes wrong with pathwise Greeks.

## Surfaces and models

- [The SPY surface](surface.md): From raw quotes to arbitrage-free SVI, SSVI and eSSVI, local vol and risk-neutral densities.
- [Heston](heston.md): Fourier pricing, the fit to SPY and Andersen's QE scheme.
- [SABR](sabr.md): Hagan's and Obloj's formulas, and the arbitrage-free density where they break.
- [Local-stochastic volatility](lsv.md): Calibration by the particle method, on Heston and on rough Bergomi.
- [Path-dependent volatility](pdv.md): Guyon and Lekeufack's model: VIX from past SPX returns, then both smiles.

## Rough volatility

- [Rough Bergomi](rough-bergomi.md): The hybrid scheme, turbocharged pricing, the SPY fit, and Bergomi models without roughness.
- [Rough Heston](rough-heston.md): The fractional Riccati equation, jumps, Markovian lifts and the rational approximation.
- [Skew-stickiness ratio](ssr.md): How the smile should move with spot, by model.

## VIX and variance

- [Rebuilding the VIX](vix.md): Cboe's indices from SPX quotes, VIX options and implied futures.
- [SPX and VIX together](spx-vix.md): Which models can fit both smiles, rough or not.
- [Realized vol and variance swaps](realized.md): Five estimators, HAR forecasts against VIX, the variance premium and Martin's bound.

## Hedging and learning

- [Delta and vega hedging](hedging.md): The gamma P&L identity, vanna-volga, gamma scalping SPX since 1990, and a backtest on real quotes.
- [Neural networks](neural.md): Differential machine learning, deep hedging with costs, and calibrating rough Bergomi in 6 ms.

## Dividends, rates and single names

- [Dividends and borrow](dividends.md): Cash dividends, implied borrow, and the financing rate read off SPX boxes.
- [Stochastic rates](rates.md): Heston with Hull-White or CIR rates, and whether five-year SPX options notice.
- [Earnings and correlation](single-names.md): Earnings jumps in the term structure, and implied correlation from 50 names.

## Reference

- [Usage](usage.md): Installing, building the core, and the API for every model.
- [Data](data.md): Where the quotes, rates and dividends come from.
