# vol-lab

[![tests](https://github.com/louisbelot/vol-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/louisbelot/vol-lab/actions/workflows/tests.yml)

Options pricing and volatility research in Python with a C++20 core. It starts at
Black-Scholes and goes through to rough volatility and joint SPX/VIX models. The
models are fitted to real SPY, SPX and VIX quotes, and every pricer is checked
against a published value or a second method.

![SPY implied vol smiles for six expiries](docs/img/spy_smile.png)

SPY smiles from Cboe's free delayed quotes on 2026-10-19, with forwards from
put-call parity. On the 8-day expiry, a put 28% below the forward trades at 77%
vol. Much of this repo is about which models can produce that shape and what it
costs to hedge.

## Some results

- **The VIX, rebuilt from SPX quotes.** Five Cboe volatility indices come out within
  0.005 points of the official closes, from 9 days to a year.
  [Rebuilding the VIX](docs/vix.md)
- **Heston can't make the short-dated skew.** Fitted to SPY, it has 42% vol at the
  lowest 8-day strike where the market has 83%. [Heston](docs/heston.md)
- **Past returns explain most of the VIX.** Guyon and Lekeufack's model has an R² of
  0.86 on their test years and 0.73 on data after the paper.
  [Path-dependent volatility](docs/pdv.md)
- **Rough Bergomi calibrated in 6 ms** through a small neural network, against 2.8 s
  for the same fit on Monte Carlo. [Neural networks](docs/neural.md)
- **The C++ core** runs 500,000 Heston paths in 36.5 ms on 16 threads, against 1.5 s
  in numpy, and gives the same bits for any thread count.
  [The C++ core](docs/cpp-core.md)

## Quick start

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

On Windows the folder is `.venv/Scripts`. Python 3.10+, numpy and scipy.

```python
from vollab import bs, iv, pde, trees

bs.price(100, 105, 0.5, 0.04, 0.25, q=0.01, kind="call")  # 5.548166344536867
iv.implied_vol(5.0, 100, 105, 0.5, 0.04, q=0.01, kind="call")  # 0.23034248048266112

# Hull's American put: S = K = 50, r = 10%, sigma = 40%, five months
trees.binomial(50, 50, 5 / 12, 0.1, 0.4, kind="put", n=1001, american=True, method="lr")
# 4.284171585833409
```

The C++ core is optional. Functions that have a C++ version take `backend="cpp"`:

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build
```

The rest of the API is in [Usage](docs/usage.md).

## Write-ups

| Topic | Pages |
|---|---|
| Pricing | [Vanilla options](docs/vanilla.md) · [Barriers](docs/barriers.md) · [The C++ core](docs/cpp-core.md) · [Adjoint Greeks](docs/aad.md) |
| Surfaces and models | [The SPY surface](docs/surface.md) · [Heston](docs/heston.md) · [SABR](docs/sabr.md) · [Local-stochastic volatility](docs/lsv.md) · [Path-dependent volatility](docs/pdv.md) |
| Rough volatility | [Rough Bergomi](docs/rough-bergomi.md) · [Rough Heston](docs/rough-heston.md) · [Skew-stickiness ratio](docs/ssr.md) |
| VIX and variance | [Rebuilding the VIX](docs/vix.md) · [SPX and VIX together](docs/spx-vix.md) · [Realized vol and variance swaps](docs/realized.md) |
| Hedging and learning | [Delta and vega hedging](docs/hedging.md) · [Neural networks](docs/neural.md) |
| Dividends, rates and single names | [Dividends and borrow](docs/dividends.md) · [Stochastic rates](docs/rates.md) · [Earnings and correlation](docs/single-names.md) |
| Reference | [Usage](docs/usage.md) · [Data](docs/data.md) |

The [index](docs/README.md) has a line on each page, and [DEVLOG.md](DEVLOG.md)
is the history.

## Layout

| Folder | Contents |
|---|---|
| `src/vollab` | the Python package |
| `cpp` | the C++ core and its GoogleTest suite |
| `examples` | one script per figure or table |
| `tests` | checks against papers, closed forms and second methods |

Run the tests with `python -m pytest` and `ruff check .`. They use small trimmed
copies of the market data and never touch the network.

## License

MIT
