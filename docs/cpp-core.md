# The C++ core

`cpp/` has seven kernels behind a C ABI (`vl_heston_qe`,
`vl_gbm_averages`, `vl_barrier_paths`, `vl_rbergomi`, `vl_mixed_otm`, `vl_pde_price`,
`vl_dividend_lattice`),
compiled into one shared library and loaded with ctypes. The Windows Python is built
with MSVC and the C++ with MinGW, and a plain C interface over numpy buffers is the one thing both sides
agree on without a binding generator. The MinGW build links its runtime statically, so
the DLL only imports the Windows CRT. Errors come back as a return code plus a
thread-local message, which `vollab.core` turns into `ValueError`.

The PDE is a line-for-line port and agrees with the numpy solver to 1e-11 on 24
combinations of option, exercise style and grid (on Hull's American put above the
two give the same digits). The Monte Carlo kernels can't match numpy path for path
(different generator), so they run through the same statistical tests as the numpy
versions: the C++ QE reproduces Andersen's Table 2 biases and the COS prices within
four standard errors.

Random numbers come from xoshiro256**. Paths are cut into blocks of 1024, and block b
gets the generator advanced by b jumps of 2^128 draws, so streams never overlap and
the output depends only on the seed: 1, 3 or 16 threads give bit-identical paths,
and the first 1500 paths are the same whether 1500 or 9000 are asked for. A test
checks the jump polynomial by building the 256 x 256 transition matrix of the
generator over GF(2), squaring it 128 times and comparing with `jump()`. Normals for
the price come from a 256-layer ziggurat (3.1 ns a draw against 7.4 ns for inverting
the CDF), checked with Kolmogorov-Smirnov, a 100-bin chi-square, tail counts past
3.65 and 4.5, and the equal-area condition of its layers (top layer to 1.4e-13).
QE's variance step needs the inverse normal CDF of a uniform, so that part keeps
Wichura's AS241, which matches scipy's `ndtri` to 8e-16 relative down to p = 1e-300.

`examples/bench_core.py` on a 16-thread desktop (best of 3, milliseconds):

| | numpy | C++, 1 thread | C++, 16 threads |
|---|---:|---:|---:|
| Heston QE, 500k paths x 32 steps | 1498 | 323 | 36.5 |
| Arithmetic Asian, 100k paths x 252 fixings | 271 | 166 | 19.7 |
| Barrier with bridge, 100k paths x 252 steps | 502 | 135 | 15.6 |
| Rough Bergomi, 50k paths x 256 steps | 976 | 374 | 45.1 |
| European put PDE, 400 x 200 | 7.34 | 0.505 | |
| American put PDE, 400 x 200 | 67.7 | 0.854 | |

![C++ speedups](img/core_speed.png)

The barrier kernel took 217 ms on one thread at first. Most of its steps end far from
the barrier, where the crossing probability exp(-a) is below 2^-53 once a > 40, so 1 - p
rounds to exactly 1. Skipping the exp there gives 137 ms and the same output bit for bit
(checked on all 300k numbers the benchmark returns).

The Asian kernel started out slower than numpy on one thread (342 ms against 253):
each step paid 6.6 ns for the inverse CDF, while numpy draws normals with a ziggurat
and runs exp vectorized. Switching to the ziggurat halved it. The American PDE gains
the most because numpy runs Brennan-Schwartz as a Python loop.

Rough Bergomi is dominated by the Volterra sum, n^2 / 2 multiply-adds per path against
numpy's FFT convolution. Written as one dot product per date it was slower than numpy
on one thread at 256 steps (887 ms against 825): each term waits on the previous add, a
4-cycle chain. The kernel now runs 8 paths side by side with the increments stored
[step][path], so the inner loop over paths has no dependency between iterations and
compiles to packed SSE2 without `-ffast-math`. Every path still adds its terms in the
same order, so the output is bit-for-bit what the scalar loop produced (checked on 5002
antithetic paths, whose last group has 5 paths). One thread went from 887 to 332 ms.
AVX2 would double the width again, but it needs `-march`, and the DLL has to run on any
x86-64.

---

[All write-ups](README.md) · Next: [Adjoint Greeks](aad.md)
