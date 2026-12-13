# vol-lab

Options pricing and volatility research in Python: Black-Scholes and Greeks, an
implied-vol solver, binomial and trinomial trees, a Crank-Nicolson PDE solver,
Monte Carlo with variance reduction (controls, antithetics, scrambled Sobol with a Brownian
bridge), Andersen, Lake and Offengenden's fixed-point American pricer, Longstaff-Schwartz
with Andersen and Broadie's dual upper bound, and implied-vol surfaces built from live SPY
quotes: de-Americanized with a tree, fitted with arbitrage-free SVI per expiry, SSVI
and eSSVI surfaces, and turned into Dupire local vol. Heston is priced through its
characteristic function (COS, Carr-Madan and Lewis), calibrated to the same
quotes, and simulated with Andersen's QE scheme. SABR is fitted per expiry with
Hagan's and Obloj's formulas, and through Hagan's arbitrage-free density PDE where
the formulas break. A delta-hedging simulator checks the gamma P&L identity, Derman
and Kamal's hedging error and Leland's transaction-cost vol, and a second one hedges a
short put under SPY-calibrated Heston with stock only, with one option against vega, and
with three options against vega, vanna and volga (Castagna and Mercurio's vanna-volga
method, also used to rebuild SPY smiles from three quotes). The same strategies are
compared under lognormal SABR, where vanna-volga is the best hedge up to twice-daily
rebalancing. Rough Bergomi is simulated
with the hybrid scheme, checked against exact Cholesky paths, priced with McCrickerd and
Pakkanen's turbocharged estimator, and calibrated to the short end of the SPY surface
on a forward variance curve read off variance swaps. One-factor, two-factor and
path-dependent Bergomi models share an exact Cholesky simulator and are compared with
rough Bergomi on the same SPY quotes, from one week to two years. A gamma scalping study buys a one
month ATM straddle on every SPX close since 1990, hedges it on the closes, and compares
calendar, fixed-band and Whalley-Wilmott rebalancing. Barrier options get Reiner and
Rubinstein's closed form, Broadie, Glasserman and Kou's shift for discrete monitoring, a
Crank-Nicolson solver for both kinds of monitoring and a Brownian bridge Monte Carlo that
has no monitoring bias at any step size. Double barriers get Kunitomo and Ikeda's image
series, checked against an independent eigenfunction expansion, and a Crank-Nicolson
solver that also takes a local vol surface. A barrier vanna-volga study on SPY compares
the market shortcut with local vol and Heston on the same one-month smile, and a local vol
built from calendar-ordered SVI slices (call prices interpolated between them) fixes the
1.7 point put-wing error the eSSVI surface had there. Bossens, Rayee, Skantzos and Deelstra's
calibrated vanna-volga weights are fitted to one-touches priced on that local vol and
tested on other barriers, expiries, double no-touches and dates, and an interactive page
shows the whole SPY surface in 3D. Arithmetic Asians are priced with Vecer's
one-dimensional PDE, which matches Linetsky's published values to 1e-6. Risk-neutral
densities come out of any fitted smile by Breeden-Litzenberger, and the model-free
skewness and kurtosis of the SPY term structure come out of the Bakshi, Kapadia and Madan
spanning contracts. Cboe's VIX, VIX9D, VIX3M, VIX6M and VIX1Y are rebuilt from SPX
quotes with the published rules and match the closes to the second decimal, and VIX options
give Black-76 smiles, implied VIX futures and a model-free E[VIX_T^2] to hold against the
same number read off the SPX strip. The VIX at a future date has an exact law under Heston
and under every Gaussian Volterra Bergomi model (one and two factors, rough), which shows
how far SPX-calibrated models miss the VIX smile, and the quintic Ornstein-Uhlenbeck model
of Abi Jaber, Illand and Li is fitted to both markets at once. Merton, Kou, variance gamma,
CGMY and Bates are priced by COS and match Fang and Oosterlee's published values. Rough
Heston is priced through its fractional Riccati equation with an implicit Adams step, next
to Abi Jaber's lifted Heston as a Markovian approximation (with L2- and L1-optimal kernels;
the L1 fit reproduces Bayer and Breneis's smile errors and four fitted factors replace 160
partition factors), and on a fitted forward
variance curve with Merton jumps it fits the SPY short end better than Bates. Gatheral and
Radoicic's rational approximation replaces the Adams solver at a tenth of the cost, and
lets a three-parameter forward variance curve stand in for one level per expiry. The Heston QE
simulator, the Asian and barrier path generators, the rough Bergomi simulator and the PDE
solver also have a C++20 core, loaded through a small C ABI with ctypes, with numpy as the
fallback. The core differentiates the QE simulator three ways (a reverse-mode tape, forward
dual numbers and bumps) on a Heston with a term structure of theta, and a conditional
estimator fixes the heavy tails of pathwise QE Greeks.
Local-stochastic vol is calibrated with Guyon and Henry-Labordere's particle method on a
Heston base, checked at both ends of the mixing fraction against the local vol PDE and
pure Heston, and used to show how far barriers and the forward skew move on one SPY smile.
Cash dividends are priced exactly (a Gauss-Hermite recursion for Europeans, an event-aligned
trinomial lattice for Americans and Bermudans, checked against a published benchmark and a
Longstaff-Schwartz interval), and the same lattice backs out implied borrow and implied
dividends from XOM and KO quotes. A joint carry fit reads per-ex-date dividends, a borrow
curve and the spot itself off every expiry of a chain at once, discounting at the financing
rate implied by SPX box spreads instead of bills.
For long-dated options the short rate gets Hull-White dynamics under Heston: Grzelak and
Oosterlee's H1-HW characteristic function, extended to a variance-rate correlation and
checked against their published table, next to a full Monte Carlo of the three-factor model.
Their H2 approximation (sqrt(v) carried as a Gaussian state) goes through a general affine
Riccati solver, for Hull-White and for CIR rates, and prices the negative stock-rate
correlations where H1 has no usable characteristic function.
Daily SPX bars since 1990 feed five realized vol estimators (close to close, Parkinson,
Garman-Klass, Rogers-Satchell, Yang-Zhang), checked on simulated paths with exact
Brownian-bridge highs and lows, and HAR forecasts of next-month variance that are run out
of sample against VIX. The variance swap strip has a closed-form discretization bias, and
the variance risk premium is followed from 1990 to 2026 as a short variance swap and as a
predictor of SPX returns.
Martin's simple variance swap is priced off the same strip with flat weights, checked to be
exact under jumps and discrete monitoring, and gives his lower bound on the equity premium
across the SPX term structure, next to the variance premium from VIX9D out to VIX1Y.
Earnings jumps are read off single-name term structures in NYSE session time, with the
event located by the options themselves, and Cboe's 3-month implied correlation is rebuilt
from the top 50 SPY names, adjusted for earnings and held against realized correlation.
Guyon and Lekeufack's path-dependent volatility explains VIX with past SPX returns alone
(R^2 0.86 out of sample), and its four-factor Markovian version prices the SPX and VIX
smiles from today's return history, with betas fitted either to VIX history or to the smile.
Two small numpy networks with hand-written backward passes close the list: Huge and Savine's
differential machine learning, which fits prices to single-path payoffs and their pathwise
or likelihood-ratio derivatives, and a deep hedger with a no-transaction band that is
trained on entropic risk under proportional costs and beats Leland and Whalley-Wilmott.
A third network learns the rough Bergomi smile. Maturity scales out of the model exactly,
so five inputs cover every expiry, and a least-squares fit through the network calibrates a
surface in 6 ms where the same fit on Monte Carlo takes 2.8 s.

![SPY smiles](docs/spy_smile.png)

Smiles above come from CBOE's free delayed quotes for SPY on 2026-10-19, with
forwards from put-call parity and discount factors from that day's Treasury bill
curve. The short-dated put skew is steep (77% vol at 28% below the forward on the
8-day expiry) and flattens with maturity. The small kink at k = 0 on the longest
expiry is where the smile switches from puts to calls. SPY options are American
and this chart treats them as European; the de-Americanized version is below.

## Install

```
python -m venv .venv
.venv/Scripts/pip install -e ".[dev]"     # .venv/bin/pip on Linux and macOS
.venv/Scripts/python -m pytest
```

Requires Python 3.10+, numpy and scipy. matplotlib is only needed for the examples,
mpmath only for the tests.

The C++ core is optional. It needs CMake and a C++20 compiler; CI builds it with gcc
and clang on Ubuntu, and on Windows it builds with MSYS2's MinGW-w64 g++:

```
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build
```

That builds `libvollab_core` into `src/vollab/` (or point `VOLLAB_CORE` at it) and
runs the GoogleTest suite. Functions that have a C++ version take `backend="cpp"`;
the default stays `"numpy"`. Without the library the Python tests for it are skipped,
unless `VOLLAB_REQUIRE_CORE=1` is set, which is how CI makes sure they run.

## Usage

```python
from vollab import asian, barrier, bs, iv, mc, pde, trees

bs.price(100, 105, 0.5, 0.04, 0.25, q=0.01, kind="call")  # 5.548166344536867
iv.implied_vol(5.0, 100, 105, 0.5, 0.04, q=0.01, kind="call")  # 0.23034248048266112

# Hull's American put: S = K = 50, r = 10%, sigma = 40%, five months
trees.binomial(50, 50, 5 / 12, 0.1, 0.4, kind="put", n=1001, american=True, method="lr")
# 4.284171585833409
pde.price(50, 50, 5 / 12, 0.1, 0.4, kind="put", american=True, nx=800, nt=800)
# PDEResult(price=4.284110934882667, delta=-0.4139710802644474, gamma=0.03336178465419837)

from vollab import alo, rnd, svi

alo.price(50, 50, 5 / 12, 0.1, 0.4, kind="put")  # 4.284215680255041
alo.price(100, [90, 100, 110], 1.0, 0.03, 0.25, q=0.06, kind="call")
# array([13.59268649,  8.51182637,  5.10820059])
rnd.smile_moments(svi.SVI(0.01, 0.08, -0.6, 0.02, 0.15).w)
# Moments(mean=-0.016566947794292776, var=0.03730370249873055, skew=-2.1311404625702535,
#         kurt=12.934430696942474)

from vollab import lsm, qmc

b = lsm.price(lsm.GBM(r=0.06, sigma=0.2), 36.0, 40.0, 1.0, n_dates=50, seed=1)
b.lower.price, b.upper, b.interval()  # 4.47387, 4.47992, (4.47261, 4.48140)
qmc.asian(100, 100, 1.0, 0.05, 0.2, n_fix=64, control=True, seed=1)
# MCResult(price=5.836741644704711, stderr=0.00017060969419454346, n=65536)

mc.arithmetic_asian(100, 100, 1.0, 0.05, 0.2, n_fix=252, n_paths=100_000, seed=1)
# MCResult(price=5.811588487215335, stderr=0.02540952754020339, n=100000)
mc.arithmetic_asian(100, 100, 1.0, 0.05, 0.2, n_fix=252, n_paths=100_000, seed=1, control=True)
# MCResult(price=5.78207751795478, stderr=0.0006990876387212246, n=100000)

# Haug's down-and-out call: S = K = 100, H = 95, rebate 3, r = 8%, q = 4%, sigma = 25%
barrier.price(100, 100, 95, 0.5, 0.08, 0.25, q=0.04, barrier="down-out", rebate=3.0)
# 6.792436575025212
barrier.mc(100, 100, 95, 0.5, 0.08, 0.25, q=0.04, barrier="down-out", rebate=3.0,
           n_steps=16, n_paths=100_000, bridge=True, control=True, seed=1)
# MCResult(price=6.776688527550556, stderr=0.01678058543404469, n=100000)

# the same option monitored on 126 daily closes, no rebate
barrier.discrete(100, 100, 95, 0.5, 0.08, 0.25, q=0.04, barrier="down-out", n_mon=126)
# 5.0485465180935485
barrier.pde(100, 100, 95, 0.5, 0.08, 0.25, q=0.04, barrier="down-out", n_mon=126,
            nx=3200, nt=4032)
# PDEResult(price=5.0487723333268795, delta=0.8448709466106965, gamma=-0.002438268618998717)

# Linetsky's first case, a continuously averaged Asian call worth 0.0559860415
asian.vecer(2.0, 2.0, 1.0, 0.02, 0.1)
# PDEResult(price=0.05598593003306837, delta=0.5720959316950248, gamma=3.353181027130185)

# double knock-out call, K = 110, barriers 80 and 130, r = 5%, sigma = 25%, six months
from vollab import double_barrier as db
db.price(100, 110, 80, 130, 0.5, 0.05, 0.25)
# 1.1073228065207559
db.price(100, 110, 80, 130, 0.5, 0.05, 0.25, curv=(-0.05, 0.05))  # 80e^{-0.05t}, 130e^{0.05t}
# 1.4548102005424148
db.pde(100, 110, 80, 130, 0.5, 0.05, 0.25, n_mon=126, nt=504)  # on 126 closes
# PDEResult(price=1.2472402995017642, delta=0.05002585425180215, gamma=-0.004040400402236232)
db.no_touch(100, 90, 110, 0.25, 0.05, 0.2)  # pays 1 if 90 < S < 110 until expiry
# 0.36589301045701716
```

Real chains:

```python
from vollab import chains, rates, surface

chain = chains.fetch_cboe("SPY")  # cached under data/cboe/, refreshed after 15 min
curve = rates.bill_curve(chain.time.date())  # Treasury bill curve, cached under data/treasury/
smiles = surface.surface(chain, rate=curve)  # one Smile per expiry at least 7 days out
```

De-Americanized smiles and fitted surfaces:

```python
from vollab import localvol, ssvi, svi

smiles = surface.surface(chain, rate=curve, american=True)  # tree-implied European quotes
fits = [svi.fit_smile(s, no_butterfly=True) for s in smiles]  # raw SVI, g(k) >= 0 on [-8, 8]
surf = ssvi.fit(smiles, fits)  # one (rho, eta, gamma) for the whole surface
surf.w(k=-0.1, T=0.5)  # total implied variance
localvol.local_variance(surf.w, k=-0.1, T=0.5)  # Dupire, through Gatheral's formula
```

eSSVI and Heston:

```python
from vollab import calib, essvi, heston
from vollab.heston import Heston

ext = essvi.fit(smiles, fits)  # (theta, psi, rho) per expiry, free of static arbitrage
ext.w(k=-0.1, T=0.5)

h = Heston(v0=0.0175, kappa=1.5768, theta=0.0398, xi=0.5751, rho=-0.5711)
h.price(100.0, [90.0, 100.0, 110.0], T=1.0)  # COS, undiscounted calls on F = 100
# array([12.70953177,  5.78515543,  1.787135  ])
calib.model_vols(h, 100.0, [90.0, 100.0, 110.0], T=1.0)
# array([0.17258899, 0.14513964, 0.1283755 ])
heston.calibrate(smiles)  # one Heston for every expiry, fitted between 5 and 95 delta
```

Heston Monte Carlo and SABR:

```python
from vollab import heston_mc, sabr
from vollab.sabr import SABR

h = Heston(v0=0.04, kappa=0.5, theta=0.04, xi=1.0, rho=-0.9)  # Andersen's case I
h.price(100.0, 100.0, T=10.0)  # array([13.08467013])
heston_mc.european(h, 100.0, 100.0, T=10.0, n_steps=40, n_paths=200_000, seed=1, control=True)
# MCResult(price=13.08757900825045, stderr=0.019169523780282277, n=200000)
ST, vT = heston_mc.terminal(h, 100.0, T=10.0, n_steps=40, n_paths=200_000)  # QE-M

p = SABR(alpha=0.2, beta=1.0, rho=-0.5, nu=0.6)
p.vol(100.0, [80.0, 100.0, 125.0], T=1.0)  # Hagan, or formula="obloj"
# array([0.24020629, 0.20075   , 0.18069712])
sabr.calibrate(smiles[0], beta=1.0)  # (rho, nu) by least squares, alpha from the ATM vol
```

Jump models and rough Heston:

```python
from vollab import calib, levy, varswap
from vollab import rough_heston as rh
from vollab import rough_pade as rp
from vollab.xicurve import Exponential

levy.CGMY(C=1.0, G=5.0, M=5.0, Y=1.5).price(100 * np.exp(0.1), 100.0, 1.0, D=np.exp(-0.1))
# array([49.79090547])   Fang and Oosterlee: 49.790905469
levy.Merton(sigma=0.15, lam=0.8, mu=-0.12, delta=0.18).price(100.0, [90.0, 100.0, 110.0], 0.5)
# array([12.68590759,  6.11453273,  2.31105971])
m = rh.RoughHeston(v0=0.02, lam=0.3, theta=0.02, nu=0.3, rho=-0.7, H=0.1)
m.price(100.0, [90.0, 100.0, 110.0], 0.5)  # array([11.10482052,  3.24209072,  0.20588954])
rh.LiftedHeston.from_rough(m, n=20).price(100.0, [90.0, 100.0, 110.0], 0.5)
# array([11.1061482 ,  3.32734358,  0.22285714])
rh.LiftedHeston.from_rough(m, n=4, T=2.0).price(100.0, [90.0, 100.0, 110.0], 0.5)
# array([11.10722203,  3.27088207,  0.21105366])   L2-optimal kernel on [0, 2]
xi = varswap.ForwardVariance([0.1, 0.25, 0.5], [0.004, 0.011, 0.021])  # T, total variance
r = rh.RoughHestonXi(xi, lam=1.0, nu=0.5, rho=-0.7, H=0.1)
r.price(100.0, [90.0, 100.0, 110.0], 0.5)  # array([12.12855569,  4.78731142,  0.85270156])
levy.Jumps(r, lam=0.2, mu=-0.25, delta=0.25).price(100.0, [90.0, 100.0, 110.0], 0.5)
# array([13.11588512,  5.88247201,  1.39878182])
rh.calibrate_xi(smiles, jumps=(0.3, -0.2, 0.2))  # lam, nu, rho, H, jumps and one xi per expiry
rp.RoughHestonPade(xi, lam=1.0, nu=0.5, rho=-0.7, H=0.1).price(100.0, [90.0, 100.0, 110.0], 0.5)
# array([12.12858778,  4.78734562,  0.85257384])   Adams with 1600 steps: 12.12858759, ...
rp.RoughHestonPade(Exponential(xi0=0.03, xi_inf=0.045, kappa=4.0), 1.0, 0.5, -0.7, 0.1)
rp.calibrate(smiles, "exponential")  # 7 parameters: lam, nu, rho, H, xi0, xi_inf, kappa
calib.fit(lambda x: levy.Bates(*x), x0, (lower, upper), smiles)  # any model with .price
```

Heston with Hull-White rates for long-dated options:

```python
from vollab.hhw import HHW, HullWhite

rates = HullWhite(lam=0.01, eta=0.01)
P = rates.vasicek(r0=0.02, theta=0.02)  # discount curve, any callable t -> P(0, t) works
m = HHW(Heston(v0=0.05, kappa=0.3, theta=0.05, xi=0.6, rho=-0.3), rates, rho_xr=0.6)
m.implied_vol(100.0, [80.0, 100.0, 120.0], 10.0, float(P(10.0)))  # H1-HW by COS
# array([0.20997276, 0.19836194, 0.19208018])
m.mc_price(100.0, [100.0], 10.0, P, n_steps=200, n_paths=100_000, seed=1)  # full model
# [MCResult(price=31.201656834575083, stderr=0.06399733697636659, n=100000)]
m.implied_vol(100.0, [80.0, 100.0, 120.0], 10.0, float(P(10.0)), approx="h2")
# array([0.20908527, 0.19214203, 0.181747  ])   MC: 20.74, 19.26, 18.44

from vollab.hcir import CIR, HCIR

m = HCIR(Heston(0.05, 0.3, 0.05, 0.6, -0.3), CIR(r0=0.04, lam=0.3, theta=0.05, eta=0.1), rho_xr=-0.3)
m.implied_vol(100.0, [80.0, 100.0, 120.0], 10.0)  # H2-CIR, six-state Riccati
# array([0.21387257, 0.19256046, 0.17614637])
```

Arbitrage-free SABR and delta hedging:

```python
from vollab import hedging, sabr_pde

p = SABR(alpha=0.026, beta=0.5, rho=-0.1, nu=0.4)
sabr.arbitrage_strike(p, 0.0488, T=10.0)  # Hagan's density is negative below this strike
# 0.008994766545912794
d = sabr_pde.solve(p, 0.0488, T=10.0)  # density on 400 nodes, mass absorbed at F = 0
d.m[0]  # 0.04431070265055113
d.vol([0.005, 0.0488, 0.1])  # array([0.3972691 , 0.13107409, 0.16007343])
p.vol(0.0488, [0.005, 0.0488, 0.1], T=10.0)  # array([0.46082521, 0.13263115, 0.17263872])

S = hedging.gbm(100.0, 0.05, 0.25, T=1.0, n_steps=252, n_paths=10_000, seed=1)
h = hedging.hedge(S, K=100.0, T=1.0, r=0.0, sigma_price=0.2)  # long call bought at 20% vol
h.pnl.mean(), h.pnl.std()  # (1.9866865190018064, 0.9955183867024189)
hedging.leland_vol(0.2, cost=0.001, dt=1 / 252)  # 0.21228850627100307, for a short option
```

Vanna-volga, Heston Greeks on many states at once, and hedging with options:

```python
from vollab import heston, heston_mc, vegahedge
from vollab import vannavolga as vv

pillars, vols = [94.0, 100.0, 104.0], [0.1922, 0.1443, 0.1224]  # 25d put, ATM, 25d call
vv.implied(100.0, [90.0, 97.0, 102.0], 0.25, pillars, vols)  # array([0.21588402, 0.16700009, 0.13232779])
vv.second_order(100.0, [90.0, 97.0, 102.0], 0.25, pillars, vols)  # [0.2142685, 0.16737334, 0.13222523]
vv.weights(100.0, 97.0, 0.25, pillars, 0.1443)  # array([ 0.45540698,  0.81266748, -0.24714844])

h = Heston(v0=0.0276, kappa=3.55, theta=0.0505, xi=1.48, rho=-0.67)
g = heston.state_greeks(h, [90.0, 100.0, 110.0], [0.02, 0.04, 0.08], K=100.0, T=0.25, kind="put")
g.price, g.delta, g.dv  # [10.1035, 3.2561, 2.1995], [-0.9692, -0.3372, -0.1315], [4.043, 29.58, 18.41]

S, v = heston_mc.paths(h, 100.0, 0.25, n_steps=63, n_paths=2000, seed=1)
opts = [vegahedge.Option(90.0, 0.25, "put"), vegahedge.Option(100.0, 0.5)]
b = vegahedge.book(h, S, v, np.linspace(0.0, 0.25, 64), opts)  # Heston marks on every path
vegahedge.pnl(b, "model_vega", hedges=(1,))  # short the put, hedge with the 6m call and stock
```

The C++ backend and rough Bergomi:

```python
import numpy as np

from vollab import core, rbergomi, varswap
from vollab.rbergomi import RoughBergomi

pde.price(50, 50, 5 / 12, 0.1, 0.4, kind="put", american=True, nx=800, nt=800, backend="cpp")
# PDEResult(price=4.284110934882667, delta=-0.4139710802644474, gamma=0.03336178465419837)
h = Heston(v0=0.04, kappa=0.5, theta=0.04, xi=1.0, rho=-0.9)
heston_mc.european(
    h, 100.0, 100.0, T=10.0, n_steps=40, n_paths=200_000, seed=1, control=True, backend="cpp"
)
# MCResult(price=13.082627431101287, stderr=0.019205570130650128, n=200000)
core.heston_qe(h, 100.0, 10.0, 40, 1_000_000, seed=1, threads=4)  # (S_T, v_T) arrays

m = RoughBergomi(xi=0.235**2, eta=1.9, H=0.07, rho=-0.9)
r = rbergomi.smile(m, np.exp([-0.2, 0.0, 0.2]), T=1.0, n_steps=256, n_paths=200_000, seed=1)
r.iv  # array([0.25272755, 0.19836382, 0.15385971]), strikes relative to S0 = 1
r = rbergomi.smile(
    m, np.exp([-0.2, 0.0, 0.2]), T=0.25, n_steps=312, n_paths=100_000, seed=1,
    estimator="mixed", antithetic=True, backend="cpp",
)
r.iv, r.iv_stderr  # [0.3074, 0.2069, 0.1472] +- [0.0007, 0.0004, 0.0005]
g = rbergomi.greeks(m, np.exp([-0.2, 0.0, 0.2]), T=1.0, n_steps=64, n_paths=200_000, seed=1)
g.grad, g.dxi  # dP/d(H, eta, rho) per strike, and dP/dxi for each of the 64 steps

fv = varswap.ForwardVariance(T=[0.1, 0.5], W=[0.003, 0.019])  # variance swap total variances
fv.xi  # array([0.03, 0.04]), piecewise-constant forward variance
rbergomi.calibrate(smiles, xi=fv, backend="cpp")  # fits H, eta and rho with xi held fixed
fit = rbergomi.calibrate_curve(smiles)  # H, eta, rho and one xi per expiry, exact Jacobian
fit.model.xi.xi, fit.rmse  # fitted forward variance steps, weighted vol RMSE per expiry

from vollab import bergomi

k2 = bergomi.TwoFactor(eta=0.62, H=-0.09, eta_l=2.86)  # fast and slow exponential kernels
m = bergomi.Bergomi(xi=0.04, rho=-0.7, kernel=k2)
r = bergomi.smile(m, np.exp([-0.2, 0.0, 0.2]), T=0.25, n_steps=128, n_paths=200_000, seed=1)
r.iv, r.iv_stderr  # [0.2827, 0.156, 0.1464] +- [0.0003, 0.0001, 0.0001]
bergomi.atm_skew(k2, -0.7, [7 / 365, 0.25, 1.0])  # first order: [-1.526, -0.750, -0.372]
bergomi.calibrate(smiles, fv, start=k2, rho=-0.7, backend="cpp")  # eta, H, eta_l and rho

from vollab import history, scalp

dates, spx, vix = history.align(history.fetch_history("SPX"), history.fetch_history("VIX"))
S = scalp.windows(spx, 21)  # 22 closes per column, one column per entry date
s = scalp.scalp(S, vix[: S.shape[1]] / 100)  # long ATM straddle priced at VIX, hedged daily
(s.pnl / s.vega).mean()  # -0.0417, in vol points
scalp.scalp(S, 0.79 * vix[: S.shape[1]] / 100, cost=2e-4, risk_aversion=100 / S[0])

import json
from vollab import vix, vixopt

spx = vix.strips(json.loads(chains.snapshots("_SPX")[-1].read_text()))
v = vix.vol_index(spx, close, rate=curve, name="VIX")  # 25.643 on the 2026-11-06 close
v.near.F, v.near.K0, v.expiries  # forward, the strike below it, Dec 4 and Dec 11 SPXW
vixopt.second_moment(t)  # E[VIX_T^2] from a VIX option strip, t = vix.term(...)

from vollab.heston import HestonTerm

h = Heston(v0=0.04, kappa=1.5, theta=0.04, xi=0.9, rho=-0.7)
term = HestonTerm.buckets(h, [0.03, 0.05, 0.04, 0.06], T=1.0)  # theta per quarter
term.price(100.0, [90.0, 100.0, 110.0], 1.0)  # array([13.3488, 6.1109, 1.7219]), exact CF
g = heston_mc.greeks(term, 100.0, [90.0, 100.0, 110.0], 1.0, n_steps=64, n_paths=200_000,
                     mixed=True, seed=1)  # adjoint Greeks of every input, all strikes
g.names  # ('F', 'v0', 'kappa', 'xi', 'rho', 'theta1', 'theta2', 'theta3', 'theta4')
g.grad[1]  # ATM: [0.677, 43.616, 0.736, -2.22, 1.225, 16.181, 15.46, 13.337, 6.56]
g = heston_mc.greeks(term, 100.0, [90.0, 100.0, 110.0], 1.0, n_steps=64, n_paths=200_000,
                     mixed=True, second="F", seed=1)  # adds the F row of the Hessian
g.hess[:, 0]  # gammas: array([0.00981, 0.02847, 0.04218])

from vollab import deephedge as dh
from vollab import dml, dmldata

s = dmldata.call(4096, seed=0)  # spots, payoffs, pathwise deltas
model = dml.fit(s.x, s.y, s.dydx, seed=0)  # twin network, value and derivative loss
dml.predict(model, [1.0, 1.2])  # ([0.0467, 0.1514], [[0.3616], [0.6912]])
# Black-Scholes: prices 0.0429, 0.1501, deltas 0.3533, 0.7037
dmldata.down_out_price([0.9, 1.0], K=0.8)  # barrier 0.85 at T/2: (0.1151, 0.2056), deltas

mkt = dh.Market(cost=0.002)  # short ATM call, 63 rebalances, 20 bp per trade
S = dh.paths(mkt, 20_000, seed=1)
dh.stats(S, dh.whalley_wilmott(S, mkt, 1.0), mkt, 1.0).price  # 4.548, entropic lambda 1
hedger = dh.train(mkt, 1.0, "band", seed=1)  # no-transaction band network, a few minutes

from vollab import neuralcal as nc

data = nc.clean(nc.labels(nc.sample(32768, seed=0), seed=1, backend="cpp"))  # 6.5 minutes
net = nc.fit(data, seed=0)  # (log xi T, eta T^H, rho, H, k / sqrt(xi T)) -> vol / sqrt(xi)
fit = nc.calibrate(net, k, T, iv)  # flat xi, eta, rho and H from quotes, about 6 ms
fit = nc.calibrate(net, k, T, iv, term=True)  # one xi per expiry
fit.model, fit.rmse  # a RoughBergomi that rbergomi.smile can reprice

from dataclasses import replace

from vollab import lsv

h = Heston(0.04, 1.5, 0.04, 0.8, -0.7)
h.local_variance([-0.1, 0.0, 0.1], T=0.5)  # E[V_T | x_T = k] = [0.0609, 0.0206, 0.0106]
half = replace(h, xi=0.4)  # mixing fraction 0.5
t = lsv.time_grid(1.0, 1008)  # four steps a day
lev = lsv.calibrate(half, lambda t, k: h.local_variance(k, t), t, 200_000)  # leverage L(t, x)
x = lsv.paths(half, lev, 100_000, every=4)  # log(F_t / F_0) at the daily fixings
```

`python examples/spy_smile.py`, `python examples/convergence.py`,
`python examples/spy_svi.py`, `python examples/spy_essvi.py`,
`python examples/spy_heston.py`, `python examples/heston_qe.py` and
`python examples/spy_sabr.py`, `python examples/sabr_arbfree.py` and
`python examples/delta_hedging.py`, `python examples/rbergomi_smile.py`,
`python examples/spy_rbergomi.py`, `python examples/bench_core.py`,
`python examples/spy_bergomi.py` and `python examples/spy_bergomi_term.py` (each takes an
optional cached snapshot path and runs 10 to 20 minutes, mostly calibration),
`python examples/gamma_scalping.py`,
`python examples/spy_vannavolga.py` and `python examples/vega_hedging.py` (three minutes,
most of it marking four options on 2,000 paths at 253 dates) redraw the charts,
and `python examples/rbergomi_turbo.py` prints the estimator comparison below.
`python examples/spx_har.py` and `python examples/spx_vrp.py` download daily SPX bars from
Yahoo (cached under `data/yahoo`), print the tables below and draw `docs/spx_har.png` and
`docs/spx_vrp.png` in under a minute.
`python examples/dml.py` (about 10 minutes, 300 network fits) and
`python examples/deep_hedging.py` (about half an hour, four trainings) print the tables
below and draw `docs/dml.png` and `docs/deep_hedging.png`.
`python examples/neural_calibration.py` needs the C++ core and a cached SPY snapshot. The
first run simulates the training and test smiles (15 minutes, kept under `data/`); after
that it trains for 5 minutes, runs the calibrations and draws `docs/neural_calibration.png`,
about 8 minutes in all.
`python examples/lsv_mixing.py` (about 7 minutes) and `python examples/spy_lsv.py`
(about 10 minutes, a cached SPY snapshot) print the LSV tables below and draw
`docs/lsv_mixing.png` and `docs/spy_lsv.png`.
`python examples/spy_lsv_fast.py` needs the C++ core and the 7 November SPY snapshot; it
times the calibration, prices the barrier over 66 calibrations and draws
`docs/spy_lsv_fast.png` (about 10 minutes).
`python examples/spy_rough_lsv.py` (same snapshot, C++ core, about 5 minutes) compares LSV on
Heston and rough Bergomi bases and draws `docs/spy_rough_lsv.png`.
`python examples/spy_lsv_touch.py` (same snapshot, C++ core, about 10 minutes) fits the
mixing fraction to vanna-volga one-touches, times barrier Greeks with and without common
seeds and draws `docs/spy_lsv_touch.png`; `python examples/lsv_floor.py` (about a minute)
prints the floor comparison.
`python examples/implied_dividends.py` (about 2.5 minutes) fetches XOM and KO chains,
their dividend history and the bill curve, prints the per-expiry carry table and draws
`docs/dividends.png`; other tickers go on the command line.
`python examples/carry_term.py` (77 seconds with the C++ core, 41 minutes without it)
works from the cached 13 and 17 Nov snapshots: SPX box rates, joint carry fits on eight
dividend payers and SPY, and `docs/carry.png`. It fetches dividend histories from Yahoo
for names not already under `data/yahoo`.
`python examples/lattice_speed.py` times the dividend lattice and the borrow inversion on
both backends. `python examples/spy_discount.py` (about 2.5 minutes with the C++ core, the
cached 18 Nov SPX and SPY snapshots) prints the table in "Discounting SPY at box rates" and
draws `docs/spy_discount.png`.
`python examples/aad_greeks.py` needs the C++ core, prints the Greek tables below and
draws `docs/aad_greeks.png` in a few minutes.
`python examples/vix_term.py` needs cached `_SPX` and `_VIX` snapshots
(`chains.fetch_cboe("_SPX")`), downloads the five index closes and the day's VX
settlements, prints the tables below and draws `docs/vix_term.png`.
`python examples/spx_vix_joint.py` uses the same cached snapshots, fits four models and
draws `docs/spx_vix_joint.png` in about 4.5 minutes with the C++ core.
`python examples/spx_vix_rough2.py` fits rough Bergomi and the two-factor rough Bergomi to
SPX and VIX on every close where both chains are cached and draws `docs/spx_vix_rough2.png`
in about 35 minutes. `python examples/spx_vix_markov.py` puts classical one- and two-factor
Bergomi, the two mixtures and the two-factor rough model on the same closes and draws
`docs/spx_vix_markov.png` in about 90 minutes. `python examples/spx_vix_fast.py` adds a
fast skew factor to the OU mixture and draws `docs/spx_vix_fast.png` in about 40 minutes.
`python examples/spx_ssr.py` measures the skew-stickiness ratio of SPX and of the fitted
models and draws `docs/spx_ssr.png` in about 35 minutes; `python examples/spx_vix_k0.py`
profiles the fast factor's rate in about 40 minutes. `python examples/spx_ssr_rough.py` does
the same for rough Heston and rough Bergomi and draws `docs/spx_ssr_rough.png` in about 12
minutes.
`python examples/spy_rbergomi_vix.py` adds the VIX smiles to the SPY
curve fit on 6 November and draws `docs/spy_rbergomi_vix.png` in about 2 minutes. The SPY
ones take 50 to 80 seconds each, most of it de-Americanizing 5,000 strikes three times
(bid, mid, ask).

## Notes

**Implied vol.** The solver works in Jaeckel's normalized coordinates: with
x = ln(F/K) and total vol s = sigma*sqrt(T), the undiscounted call over sqrt(FK) is
b(x, s) = e^{x/2} N(x/s + s/2) - e^{-x/2} N(x/s - s/2). Puts and in-the-money calls
map to an out-of-the-money call by parity, so there is one equation to solve. b is
convex in s below s_c = sqrt(-2x) and concave above it. Above s_c, Newton from s_c
climbs to the root without overshooting. Below it, the solver runs Newton on ln b,
written with `erfcx` so it never underflows, which inverts prices as small as 1e-246.
Over a 60 x 60 grid of moneyness and vol it needs 11 iterations at most (median 5) and
takes about 0.4 microseconds per option, vectorized. The tests check it against
50-digit mpmath prices.

**Trees.** CRR's error oscillates as the strike moves between terminal nodes.
Leisen-Reimer picks the up-probability by Peizer-Pratt inversion so the tree
reproduces N(d1) and N(d2), and converges at O(1/n^2) for European options:

![convergence](docs/convergence.png)

The CRR tree for an American call with rates (r, q) maps node by node onto the tree
for the put with (q, r), so McDonald-Schroder put-call symmetry holds there to 1e-12.

**Crank-Nicolson.** The grid is uniform in ln S, so one tridiagonal matrix serves
every step. Starting values are cell averages of the payoff, and the first two
Crank-Nicolson steps are replaced by four implicit Euler half steps (Rannacher).
Without those half steps, with 25 time steps on a 1000-node grid, gamma at the money
comes out 3.0 off when the true value is 0.039. With them it is within 1.3e-5.
American exercise uses Brennan-Schwartz. For a put, elimination runs from the top of
the grid down and back-substitution runs back up, applying the exercise floor as it
goes. The American put above matches the 1001-step Leisen-Reimer tree to 6e-5.

**Fast American pricing.** `alo` is Andersen, Lake and Offengenden's (2015) method. Kim's
representation writes the American put as the European put plus an early exercise premium,
an integral over the exercise boundary B(u). Value matching at S = B(tau) rearranges into a
fixed point

    B(tau) = K exp(-(r - q) tau) N(tau, B) / D(tau, B)
    N = Phi(d-(tau, B/K)) + r int_0^tau exp(r u) Phi(d-(tau - u, B(tau)/B(u))) du
    D = Phi(d+(tau, B/K)) + q int_0^tau exp(q u) Phi(d+(tau - u, B(tau)/B(u))) du

which is the paper's FP-A. Smooth pasting gives FP-B (`scheme="B"`): the same kind of
equation with densities in place of the normal CDFs, after adding the identity
B exp(-q tau) phi(d+) = K exp(-r tau) phi(d-) to both sides. The boundary lives on n + 1
Chebyshev nodes in sqrt(tau), stored as H = ln(B/X)^2 with X = K min(1, r/q), which flattens
the sqrt(tau ln tau) shape near expiry. Calls go through put-call symmetry (swap S with K and
r with q), and prices scale with the strike, so one boundary solved for a unit strike prices
a whole strike strip.

Two things changed from my first version. Gauss-Legendre with the paper's z = sqrt(tau - u)
substitution converged only algebraically: on a 1-year ATM put with K = 100 the error was
1.4e-5 with 16 quadrature nodes, 2.5e-7 with 64 and 1e-8 with 256, while going from 16 to
128 Chebyshev nodes changed nothing. B(u) has a sqrt(u ln u) singularity at u = 0 that the
substitution leaves alone. Tanh-sinh quadrature on u handles both endpoints, and with it the
price converges to 1e-10 at n = 16. Second, FP-B takes fewer iterations when it converges,
but with sigma = 5% and r = 10% it wanders off to a boundary below the perpetual one, while
FP-A converges (0.0045443 per unit strike against 0.0045433 from a 4001-step tree). Andersen's
own slides say FP-A is the more robust of the two when drift dominates, so it is the default. A
Jacobi-Newton step built from the derivative with B(u) frozen did not cut the iteration
count in any case I tried, so it is not in the code.

Andersen publishes 0.10695270275 as the premium for S = K = 100, r = q = 5%, sigma = 0.25,
T = 1, computed with 1024 quadrature nodes. `alo` gives 0.10695270275 with n = 32 and
0.10695270247 with the defaults. At the boundary node the value matches K - B(T) to 4e-15,
and the one-sided delta is -1 within 2e-4. A boundary solved over 200 years ends within 0.2%
of the perpetual boundary K lambda / (lambda - 1).

![American pricing](docs/american_alo.png)

On 394 random puts (T from 0.05 to 3 years, r up to 10%, q up to 10%, sigma from 10% to
60%, spot within 20% of the strike), against a converged ALO price:

| method | settings | RMSE | microseconds per option |
|---|---|---|---|
| ALO | n = 6, h = 0.5, 6 iterations | 6.8e-5 | 556 |
| ALO | n = 12, h = 0.25, 12 iterations | 4.9e-7 | 1396 |
| ALO | n = 16, h = 0.25, up to 64 iterations | 1.5e-7 | 5178 |
| Leisen-Reimer tree | 1001 steps | 8.1e-4 | 2751 |
| Leisen-Reimer tree | 10001 steps | 7.9e-5 | 583279 |

Both are numpy, the tree vectorized over 20 options at a time. The paper reports about
100,000 options a second in C++; most of the 0.5 ms here is Python overhead per call, not
arithmetic.

**Longstaff-Schwartz with a dual upper bound.** `lsm.fit` simulates paths, walks back over
the exercise dates and regresses the realized discounted cash flow on a small basis, using
in-the-money paths only (Longstaff and Schwartz 2001). Under GBM the basis is 1, m, m^2, m^3
with m = S/K; under Heston (`lsm.HestonQE`, Andersen's QE steps) it adds v, v^2 and m v.
`lsm.lower` runs the fitted rule on fresh paths, so its estimate is the value of one
feasible exercise policy and a true lower bound, without the optimism of reusing the
regression paths.

`lsm.gap` is Andersen and Broadie's (2004) primal-dual bound. For any martingale M with
M_0 = 0, V_0 <= E[max_t (h_t - M_t)]. The martingale comes from the policy's own value
process L_t, with increments L_{t+1} - E_t[L_{t+1}] estimated by nested simulation from
every outer path. If D_t is the sum, over earlier dates where the rule exercised, of
continuation minus payoff, the term inside the max telescopes to L_0 + h_t - L_t + D_t. So
continuation values are only needed on in-the-money dates (Broadie and Cao 2008), the
per-path gap is never negative, and the upper bound is the lower bound plus the mean gap.
The 95% interval runs from the lower bound minus 1.96 se to the upper bound plus 1.96 se.

Both estimators use the discounted European price stopped at the exercise date,
e^{-r tau} P(tau, S_tau, v_tau), as a control: it is a martingale, so its mean is P(0)
(Rasmussen 2005). Under GBM P is Black-Scholes. Under Heston the characteristic function
is exp(C(u, tau) + D(u, tau) v), so one set of COS coefficients prices every path at once
with a matrix of exp(D v) terms. Paths are grouped into bands where v changes by at most a
factor of two, each with its own truncation interval: one interval over the whole v range
needed 256 terms for 1.3e-4 accuracy at tau = 0.005, the bands reach 2.2e-7 with 128.
Inside the nested simulations the control enters with coefficient 1, which keeps each
continuation estimate unbiased.

The Longstaff-Schwartz put (S = 36, K = 40, r = 6%, sigma = 20%, T = 1, 50 dates) is a
Bermudan, and a 20,000-step binomial tree that only allows exercise on the 50 dates gives
4.4778. That is the "finite difference" 4.478 in their Table 1; the American price is
4.4867. Twenty thousand paths and 200 x 100 nested paths bracket 4.4778 in intervals 0.021
to 0.025 wide.

Under Heston, the American put of Ikonen and Toivanen (K = 10, T = 0.25, r = 10%,
kappa = 5, theta = 0.16, xi = 0.9, rho = 0.1), with 50 exercise dates, 200,000 regression
and pricing paths and 1,000 x 200 nested paths:

| v0 | S | Ikonen-Toivanen | lower (se) | upper (se) |
|---|---|---|---|---|
| 0.0625 | 9 | 1.107629 | 1.104920 (6.5e-5) | 1.108064 (2.0e-4) |
| 0.0625 | 10 | 0.520038 | 0.518234 (3.5e-5) | 0.519898 (1.6e-4) |
| 0.0625 | 11 | 0.213681 | 0.212834 (1.9e-5) | 0.213598 (1.4e-4) |
| 0.0625 | 12 | 0.082046 | 0.081745 (1.0e-5) | 0.081936 (4.6e-5) |
| 0.25 | 9 | 1.333640 | 1.330881 (6.0e-5) | 1.333709 (2.3e-4) |
| 0.25 | 10 | 0.795983 | 0.793625 (4.2e-5) | 0.795860 (1.6e-4) |
| 0.25 | 11 | 0.448277 | 0.447011 (2.9e-5) | 0.447968 (1.2e-4) |
| 0.25 | 12 | 0.242813 | 0.241975 (2.1e-5) | 0.242789 (1.6e-4) |

The reference prices are American, the bounds are for a Bermudan with 50 dates, so upper
bounds a little below the reference (0.519898 against 0.520038) are expected; Haentjens
and in 't Hout's table lists the same references to four digits. Six of the eight 95%
intervals contain the American price and the other two end 2e-5 and 7e-5 below it. The
widths run from 3e-4 to 3.7e-3, almost all of it on the lower side, where the regression
policy gives away a little value.

![Longstaff-Schwartz and Andersen-Broadie](docs/american_lsm.png)

The right panel is the part that makes the dual bound usable. With plain inner paths the
gap is mostly noise in the continuation estimates (a max of noisy terms is biased up): it
falls from 0.154 with 10 inner paths to 0.0080 with 500, roughly as n^-0.76. With the
stopped European control it is 0.0025 at 10 inner paths and flat at about 1.4e-3 from 50
on. What is left is the real duality gap of the regression policy, not simulation noise.

**Monte Carlo.** Antithetic pairs are averaged before computing the standard error.
Treating 2n correlated draws as independent would misstate it, and a test checks the
reported error against the spread of 400 independent runs. The arithmetic Asian uses
the geometric Asian as a control (Kemna and Vorst), since it has a closed form. On
the example above the control cuts the standard error by 36x.

**Variance reduction, side by side.** `examples/variance_reduction.py` runs every Monte
Carlo pricer in the repo with and without its variance reduction, at the same path count
(2^16, or 2^20 for the European), three seeds each. The variance ratio is plain variance
over reduced variance; the efficiency gain also charges for time, plain variance x time
over reduced variance x time, so a trick that doubles the cost has to more than halve the
variance to win.

| case | technique | price | stderr | ms | variance ratio | efficiency |
|---|---|---|---|---|---|---|
| European call | plain | 10.4706 | 1.4e-2 | 23.2 | 1.0 | 1.0 |
| European call | antithetic | 10.4630 | 1.0e-2 | 21.7 | 2.0 | 2.1 |
| European call | stock control | 10.4565 | 5.5e-3 | 30.4 | 6.9 | 5.3 |
| European call | both | 10.4519 | 2.7e-3 | 25.4 | 28.5 | 26.0 |
| Asian call, 64 fixings | plain | 8.0357 | 4.8e-2 | 44.7 | 1.0 | 1.0 |
| Asian call, 64 fixings | antithetic | 7.9692 | 3.5e-2 | 30.1 | 1.8 | 2.7 |
| Asian call, 64 fixings | geometric control | 8.0465 | 2.0e-3 | 43.9 | 584 | 596 |
| Asian call, 64 fixings | RQMC, forward | 8.0532 | 9.4e-3 | 126.6 | 25.6 | 9.1 |
| Asian call, 64 fixings | RQMC, bridge | 8.0468 | 1.8e-3 | 139.7 | 719 | 230 |
| Asian call, 64 fixings | RQMC, bridge + control | 8.0447 | 3.2e-4 | 139.4 | 22,933 | 7,359 |
| Down-and-out call | plain | 9.0047 | 6.9e-2 | 67.0 | 1.0 | 1.0 |
| Down-and-out call | antithetic | 8.9728 | 5.8e-2 | 53.6 | 1.4 | 1.7 |
| Down-and-out call | vanilla control | 9.0778 | 3.2e-2 | 67.6 | 4.6 | 4.6 |
| Down-and-out call | both | 9.0681 | 3.1e-2 | 57.8 | 4.8 | 5.6 |
| Heston call, 5 years | plain | 33.8162 | 2.2e-1 | 201.7 | 1.0 | 1.0 |
| Heston call, 5 years | antithetic | 33.5968 | 2.0e-1 | 170.5 | 1.3 | 1.5 |
| Heston call, 5 years | forward control | 33.5212 | 6.2e-2 | 174.7 | 12.9 | 14.9 |
| Heston call, 5 years | both | 33.5685 | 5.9e-2 | 161.0 | 14.2 | 17.7 |
| Bermudan put, LSM lower bound | plain | 4.4738 | 1.1e-2 | 53.0 | 1.0 | 1.0 |
| Bermudan put, LSM lower bound | stopped European control | 4.4746 | 7.9e-4 | 58.0 | 205 | 188 |
| Bermudan put, duality gap | plain | 0.1965 | 7.9e-3 | 670.4 | 1.0 | 1.0 |
| Bermudan put, duality gap | inner European control | 0.0107 | 8.1e-4 | 769.4 | 95.7 | 83.4 |

![variance reduction](docs/variance_reduction.png)

Notes on the table:

- A control works as well as its correlation with the payoff, and the variance ratio is
  1 / (1 - corr^2). The geometric Asian is almost the same payoff as the arithmetic one
  (ratio 584); the stock is a weak control for an ATM call (6.9) and so is the vanilla for a
  knock-out (4.6).
- Antithetics help when the payoff is close to monotone in the normals and do nothing for
  the rest. On the European they double the variance ratio, and with the stock control on top
  it reaches 28.5. On the knock-out and on Heston they barely move.
- `qmc.asian` is randomized quasi-Monte Carlo: 16 independent Owen-scrambled Sobol sets of
  4,096 points, with the standard error taken from the spread of the 16 estimates (a test
  checks it against 60 independent runs). With the forward construction (one dimension per
  fixing) Sobol gains only 26x, because most of the variance sits in the last, badly
  stratified dimensions. With a Brownian bridge the first dimension sets W_T, the next
  W_{T/2}, and so on, so the low, well-stratified Sobol coordinates carry the large-scale
  moves (Caflisch, Morokoff and Owen's effective dimension). That makes it 719x, and the
  geometric control on top brings the standard error of the 64-fixing Asian down to 3.2e-4
  with 65,536 paths. Scrambled Sobol plus the bridge costs about 3x per path in numpy.
- The duality gap row is the most important one. Its "price" is the gap itself, and the
  control does not just shrink the error bar: it removes the upward bias of a max over
  noisy continuation estimates, so the gap drops from 0.197 to 0.011.

**Forwards and rates.** For European options, a straight-line fit of C - P = D(F - K)
gives both F and D. On SPY the same fit returned D > 1, a negative rate. In-the-money
American puts carry early-exercise value, which tilts the C - P line. So
`surface` takes the rate from the Treasury bill curve and the forward from the
strikes where |C - P| is smallest, as in the VIX methodology. Near the money, the
vols then agree with CBOE's own to about 0.2 vol points.

**Arbitrage checks.** `butterfly_violations` and `call_spread_violations` take bid
and ask (as undiscounted call prices) and flag only what could actually be traded:
a butterfly bought at the asks for a credit, or a call spread outside [0, width]. On
the SPY snapshot, the mid curve breaks convexity at 552 of 5004 strikes, nearly all
in the far put wing where quotes sit at the one-cent tick. At executable prices
there are none.

**De-Americanization.** An American quote is turned into the European price with
the same volatility. For a quote A, the fixed point E = A - (tree_amer(s) -
tree_euro(s)), with s the Black-Scholes implied vol of E, gives an s at which
A = tree_amer(s) + (BS(s) - tree_euro(s)). That is Hull's control-variate tree:
the American and European prices come from the same Leisen-Reimer tree, so most of
the discretization error cancels. The tree is vectorized across strikes and runs
the American and European rollbacks side by side. On American prices from the
Crank-Nicolson solver it recovers the true vol to 1e-4 (5e-5 against a 2001-step
tree). Skipping it overstates a two-year put's vol by more than a vol point. The
forward needs the same treatment: the VIX-style forward from American mids is
biased low, because ITM puts carry early-exercise value. `american_forward`
iterates de-Americanize, re-estimate F, until F stops moving, and on a synthetic
American chain it lands within 0.01 of the true forward where plain parity is off
by 1.2.

The check on real data is whether calls and puts at the same strike agree on the
vol, which they must for European options. On SPY they disagree by 0.7 to 5.7 vol
points when the quotes are treated as European, growing with maturity. After
de-Americanizing, the gap is 0.07 to 2.0:

![call/put gap](docs/deamerican.png)

What's left grows with maturity too, which points at the inputs rather than the
tree. The rate comes from Treasury bills, the financing rate implied by the options
is probably higher, and SPY's dividends are discrete while the tree uses a
continuous yield. The forwards come out with an implied dividend yield near zero
on the long expiries. Estimating the rate jointly from de-Americanized parity was
unstable on SPY (it ran off to 20%), so the bill rate stays.

**SVI.** Raw SVI is w(k) = a + b(rho(k - m) + sqrt((k - m)^2 + sigma^2)) in total
variance. For fixed (m, sigma) it is linear in the other three parameters
(Zeliade's quasi-explicit method). Rotating them to u = b sigma (1 + rho) and
v = b sigma (1 - rho) turns the constraints b >= 0, |rho| <= 1 and Roger Lee's
wing bound b(1 + |rho|) <= 2 into the box 0 <= u, v <= 2 sigma, so the inner step
is a three-variable bounded least squares. A coarse grid plus Nelder-Mead handles
(m, sigma). Residuals are weighted by one over the bid/ask spread in total
variance.

Butterfly arbitrage is checked with Gatheral and Jacquier's g(k), which is the
risk-neutral density divided by a positive factor. The tests check g against a
Breeden-Litzenberger second difference of call prices, and that the implied
density integrates to 1 with mean F. Axel Vogt's parameters, their example of an
SVI slice with arbitrage, give g down to -0.033 on k in [0.64, 1.26]. On SPY, 20 of 27
unconstrained fits have g < 0, always in the right wing past the last quoted
strike. `no_butterfly=True` then runs SLSQP on g >= 1e-4 over a wide grid, in
coordinates where the minimum variance stays positive and Lee's bound holds
automatically. It starts from both the unconstrained fit and an SSVI-shaped slice,
which is butterfly-free by construction, so it always has a feasible point. Every
constrained SPY fit has g > 0 on [-8, 8]. The vol RMSE over all strikes has a
median of 0.38 vol points (0.05 to 1.5, including puts down to k = -2.8). SPY's
quotes are 0.06 vol points wide at the median, and the fits land inside the spread
at 7 to 41% of strikes (94% on the longest expiry, where quotes are wide).

![SVI and SSVI fits](docs/spy_svi.png)

**SSVI.** w(k, theta) = theta/2 (1 + rho phi k + sqrt((phi k + rho)^2 + 1 - rho^2))
with phi(theta) = eta / (theta^gamma (1 + theta)^(1 - gamma)). theta_t is the ATM
total variance from each SVI fit, made non-decreasing with pool-adjacent-violators.
With eta(1 + |rho|) <= 2 and gamma <= 1/2 the surface has no butterfly arbitrage
(Gatheral and Jacquier 2014), and with theta non-decreasing it has no calendar
arbitrage, because d(theta phi)/d theta = (1 - gamma) phi / (1 + theta) stays inside
their calendar bounds. The fit maps (rho, eta, gamma) through tanh and
sigmoids so every candidate is admissible. Tests check both properties on a dense
(k, T) grid. On SPY the fit sits at the boundary (rho = -0.60, eta(1 + |rho|) = 2,
gamma = 1/2): one rho can't produce the steep short-dated put skew and the flatter
long-dated one at once. Near the money it is within 0.35 to 0.66 vol points past
two months, and 0.7 to 2.1 on the weeklies.

**Local vol.** In total-variance coordinates Dupire's formula is
sigma_loc^2(k, T) = (dw/dT) / g(k), with the same g as the butterfly check.
`local_variance` takes any w(k, T) and uses finite differences. The tests compare
it with Dupire's formula in call prices, 2 dC/dT / (K^2 d2C/dK^2), to 1e-4, and run
a Monte Carlo of dY = -v/2 dt + sqrt(v) dW under the extracted local variance: it
reprices the input SSVI smile within the Monte Carlo error. On the SPY surface the
local-vol skew at the money is 1.8 to 2.3 times the implied skew, close to the
short-maturity rule of two.

**eSSVI.** SSVI has one rho for the whole surface. Hendriks and Martini let rho
depend on the expiry and write each slice in terms of theta, psi = theta phi and rho:
w(k) = (theta + rho psi k + sqrt((psi k + theta rho)^2 + theta^2 (1 - rho^2))) / 2.
A slice has no butterfly arbitrage when psi (1 + |rho|) <= 4 and
psi^2 (1 + |rho|) <= 4 theta (Gatheral and Jacquier). Two consecutive slices have no
calendar arbitrage when psi_i >= p psi_{i-1}, with
p = max((1 + rho_{i-1}) / (1 + rho_i), (1 - rho_{i-1}) / (1 - rho_i)), and
psi_i / theta_i <= psi_{i-1} / theta_{i-1}. Mingone turned those conditions into a
box. The free coordinates are rho_i in (-1, 1), theta_1 > 0,
a_i = theta_i - p_i theta_{i-1} >= 0 and c_i in [0, 1], where c_i puts psi_i between
its lower bound and an upper bound that also looks ahead, so later slices always have
room. `essvi.build` maps a point of the box to a surface and `to_free` maps back, so
the fit is one bounded least squares over all 3N coordinates. Between expiries theta,
psi and rho psi are interpolated linearly in T. Before the first expiry the first
slice is scaled down towards zero, and after the last one theta grows at the last ATM
vol with psi and rho frozen. The tests draw random points of the box and check
g(k) >= 0 and dw/dT >= 0 on a dense grid, between the knots as well as on them.

The fit minimizes the vol error weighted by one over the bid/ask spread in vol, and
starts from the SSVI fit, which is a point of the box. On SPY's closing quotes on
2026-10-22 it brings the median per-expiry error from 1.83 to 1.30 vol points and
does better on 24 of 28 expiries. The four it loses all stop at k >= -0.41 while their
neighbours are quoted down to k = -1.1 to -2.4, and the calendar conditions tie them
to those neighbours. I expected rho to get more negative at the short end, and it
didn't: fitted rho stays between -0.48 and -0.64 with no clear trend. The extra skew
comes from phi instead, 9 to 30% above the SSVI power law. The steep put wing on
8 to 30 day expiries is still beyond what this family can draw.

![SSVI and eSSVI](docs/spy_essvi.png)

**Risk-neutral density and moments.** Breeden and Litzenberger: the density of S_T is
d^2C/dK^2 divided by the discount factor. `rnd.from_calls` takes the second difference of
listed call prices on any strike grid. `rnd.density` takes a smile w(k) and works in log
strike, where the density of x = ln(S_T/F) is exp(-x) (c'' - c') for the normalized call c;
it matches SVI's closed form through Gatheral's g(k) to 5e-5.

Moments come from Carr and Madan's spanning formula around the forward. With
H(S) = ln(S/F)^j, a payoff of x^j is a strip of out-of-the-money options with weights
H''(K), so

    E[x^j] = int (j (j - 1) x^(j-2) - j x^(j-1)) exp(-x) p(x) dx

with p the OTM price over F. These are Bakshi, Kapadia and Madan's (2003) volatility, cubic
and quartic contracts, except that the mean comes exactly from the log contract (j = 1)
instead of their fourth-order expansion of mu. `rnd.log_moments` integrates quotes on any
strike grid with the trapezoid rule, and `rnd.smile_moments` integrates a smile out to 12 ATM
standard deviations. On Heston (v0 = 0.04, kappa = 1.5, theta = 0.05, xi = 0.6, rho = -0.7,
six months) the spanned moments match the cumulants of the characteristic function: mean
and variance to 1e-5 relative, skewness (-1.74) to 1e-4, kurtosis (8.35) to 1e-3. The
cumulants come from `fourier.cumulants`, which takes Cauchy's integral of the cumulant
generating function ln E[exp(z x)] around a circle of radius 0.25 with 64 points.

![SPY density](docs/spy_density.png)

On the 2026-11-07 SPY chain the moments read off the quoted strikes alone form a sawtooth.
The 10 to 12 day weeklies have puts only down to k = -0.08 and give skewness between -0.81
and -1.05 and kurtosis near 3. The 13 day expiry has puts down to k = -0.73 and gives
skewness -4.54 and kurtosis 46.7. The same SVI fit integrated over each expiry's quoted range
reproduces the quoted numbers (within 0.1 of skewness on most expiries), so the jumps come
from where the strikes stop, not from noisy quotes: the truncation bias Jiang and Tian
(2007) measured for the VIX. Integrated out to 8 ATM standard deviations on every expiry
the skewness sits between -3.4 and -2.5 beyond two weeks and the kurtosis between 12.6 and
20.6. That smoother curve is the SVI wing talking, though. Widening the cut on the 27 day
expiry from 12 to 20 standard deviations moved its skewness from -3.86 to -4.25: with linear
wings the left tail of x is exponential, and the far wing is extrapolated, not quoted.

**Heston and Fourier pricing.** With X = ln(F_T / F), Heston's characteristic
function is exp(C + D v0) with closed-form C and D. The textbook form takes a complex
log whose argument winds around the origin. For Fang and Oosterlee's parameters at
T = 10 it first jumps at u = 0.76, by up to 1.6. `Heston.cf` uses the equivalent form
from Albrecher et al. ("the little Heston trap"), which stays on the principal
branch, and a test checks both. `fourier` has three pricers that take any
characteristic function:

- `lewis`: one integral per strike along Im u = -1/2, with adaptive quadrature. It
  takes 1.4 ms per strike and serves as the reference.
- `carr_madan`: the damped call price on an FFT grid of 4096 log-strikes, Simpson
  weights, cubic interpolation. 1000 strikes take 0.9 ms, accurate to about 3e-7. The
  damping alpha = 1.5 needs E[S_T^2.5] to be finite. Heston moments explode at a
  finite time, and with xi = 1, rho = 0.3 and T = 5 they already have, so the price
  comes out 13 off.
- `cos`: Fang and Oosterlee's cosine expansion of the density on [a, b]. Puts are
  priced directly and calls by parity, so the payoff coefficients stay bounded. The
  error falls exponentially in N.

Fang and Oosterlee size [a, b] from the cumulants: c1 +- L sqrt(c2 + sqrt(c4)) with
L = 12. I derived c2 myself, as Var(I)/4 + E[I] - Cov(I, M) with I the integrated
variance and M the martingale part of X, because the expression I first copied went
negative for some parameters. The tests check c1 and c2 against finite differences
of log cf. c4 comes from a fourth difference of log cf. It matters: without it the
range at T = 1 is about +-2.1, too narrow for Heston's exponential left tail, and the
ATM price is off by 4e-5 no matter how large N gets. With it, `Heston.price` gives
5.7851554340 and 22.3189457912 for Fang and Oosterlee's T = 1 and T = 10 cases
(published: 5.785155450 and 22.318945791475) and matches NAG's 7.2743 with r = 2.5%.
The same rule makes the range very wide for long, high vol-of-vol cases: +-43 in log
space for Andersen's case I below, where N = 512 is 0.08 off and N = 2048 still
1.5e-5 off. So unless N is given, `price` doubles it from 128 until two passes agree
to 1e-11 F. 1000 strikes at T = 1 take 57 ms that way, 16 ms with N = 512 fixed. COS also agrees with Lewis to 1e-9 at N = 2048 for
four parameter sets, including rho = -0.95 and xi = 1. A 100k-path Euler simulation
lands within four standard errors. As xi goes to zero the price tends to
Black-Scholes at the average variance, and the gap halves each time xi does.

**Heston on SPY.** `heston.calibrate` fits (v0, kappa, theta, xi, rho) to every
expiry at once by bounded least squares on the vol error, again weighted by one over
the spread, using only quotes between 5 and 95 delta. Model vols come from COS prices
of the out-of-the-money option, inverted with the same normalized solver as `iv`. On
the 2026-10-22 close it takes 2.1 seconds and gives v0 = 0.0276, kappa = 3.55,
theta = 0.0505, xi = 1.48 and rho = -0.67. That makes 2 kappa theta - xi^2 = -1.83,
far from the Feller condition, which is usual for an index. On an earlier snapshot
the same day, five different starting points ended within 0.02% of the same cost,
with kappa between 3.74 and 3.79 and xi moving with it: the flat valley Heston fits
are known for. Inside the band the per-expiry error is 0.17 to 0.87 vol points.
Outside it the model gives up. At the lowest 8-day strike, 31% below the forward,
it has 42% vol where the market has 83%. One diffusive variance factor can't build
that much skew in a week, which is the usual argument for jumps or rough
volatility. On
synthetic Heston smiles the calibration recovers the parameters to 1e-4, and still
does with every vol outside the band halved.

![Heston on SPY](docs/spy_heston.png)

**Heston Monte Carlo.** Euler with full truncation (negative variance floored at
zero in the drift and diffusion) is the usual baseline. Its bias is first order in
the step and large: on Andersen's case I (kappa = 0.5, xi = 1, rho = -0.9, T = 10) a
yearly step overprices the ATM call by 6.4 out of 13.08. The variance has an atom
near zero and a long right tail, and a Gaussian step fits that badly. Andersen's QE
scheme samples the next variance from a distribution that matches the exact
conditional mean m and variance s^2 of the CIR transition (a scaled noncentral
chi-square). When psi = s^2 / m^2 is at most 1.5 it draws a(b + Z)^2. Above that it
uses a mass p at zero plus an exponential tail, sampled by inverting the CDF at one
uniform. The log price follows the exact relation
ln S_{t+dt} = ln S_t + (rho / xi)(v_{t+dt} - v_t - kappa theta dt) + ..., with the
integrated variance replaced by the trapezoid. The martingale correction (QE-M)
swaps the constant K0 for -ln E[exp(A v_{t+dt})] - (K1 + K3/2) v_t, which has a
closed form in both branches, so E[S_{t+dt} | S_t] is exactly S_t. For rho > 0 that
expectation can be infinite at large steps, and `terminal` raises instead of
returning nonsense.

The tests check m and s^2 against scipy's noncentral chi-square, check that QE
samples hit them in both branches, and reproduce Andersen's Table 2: with a yearly
step and 1M paths, the biases at K = 70, 100 and 140 land within four combined
standard errors of his for Euler, QE and QE-M. `examples/heston_qe.py` reruns his
convergence study for the ATM call:

| 1/dt | Euler | QE | QE-M | Andersen's QE-M |
|---:|---:|---:|---:|---:|
| 1 | -6.362 | -1.033 | -0.245 | -0.233 |
| 2 | -3.708 | -0.355 | -0.142 | -0.133 |
| 4 | -2.031 | -0.052 | -0.006 | -0.002 |
| 8 | -1.094 | -0.000 | 0.007 | 0.006 |
| 16 | -0.533 | 0.006 | 0.006 | 0.005 |
| 32 | -0.280 | 0.019 | 0.019 | -0.009 |

Bias is exact minus Monte Carlo (Andersen's sign). The standard error is 0.013 for
QE and 0.014 to 0.029 for Euler. QE-M is unbiased within the noise from four steps
a year and plain QE from eight, while Euler at 32 steps is still 20 standard errors
out. In numpy a QE step
costs 1.8 Euler steps (42 s against 23 s for all six rows), mostly the `ndtri` call.
Antithetic pairs (U and 1 - U for the variance, Z and -Z for the price) only cut the
error by about 10% on these cases. The forward as a control variate does better, 4x
on a deep in-the-money call, and it makes put-call parity hold exactly, which a test
checks.

![QE bias](docs/heston_qe.png)

**SABR.** dF = sigma F^beta dW, dsigma = nu sigma dZ, d<W, Z> = rho dt. Hagan's 2002
formula gives the Black vol as a leading term times
1 + T [(1 - beta)^2 alpha^2 / (24 (FK)^(1 - beta)) + rho beta nu alpha /
(4 (FK)^((1 - beta)/2)) + (2 - 3 rho^2) nu^2 / 24]. The leading term contains
z / x(z), with z = (nu / alpha)(FK)^((1 - beta)/2) ln(F/K) and
x(z) = ln((sqrt(1 - 2 rho z + z^2) + z - rho) / (1 - rho)). At the money that is
0/0, so below |z| = 1e-7 the code uses the series 1 - rho z / 2 + (2 - 3 rho^2) z^2 / 12.
For z well below rho with rho near 1 the log's argument cancels, and there x is
computed as ln((1 + rho) / (sqrt(...) - z + rho)), the same number because the two
arguments multiply to (1 + rho) / (1 - rho). Obloj (2008) replaces the leading term
with nu ln(F/K) / x(zeta), zeta = (nu / alpha)(F^(1 - beta) - K^(1 - beta)) / (1 - beta),
which is the correct short-maturity limit. Writing F^(1 - beta) - K^(1 - beta) as
K^(1 - beta) expm1((1 - beta) ln(F/K)) gives one expression that holds at the money
and at beta = 1, where it reduces to Hagan's.

Hagan's vols match QuantLib's `sabrVolatility` to 1e-13 on four parameter sets,
beta = 0 included. That checks the transcription, not the approximation, so there
are two numerical references as well. For beta = 1, the log forward is Gaussian
given the vol path, so a call is the average of Black-Scholes prices over simulated
(sigma_T, integrated variance) pairs (Romano and Touzi's mixing). With the forward as
a control, 100k paths pin vols to about 1 bp near the money. At nu = 0.3, T = 1
Hagan is within 7 bp from 67% to 135% of the forward. At nu = 0.6 it is 6.5 bp off at
the money and 48 bp at 67%: the formula is an expansion in nu^2 T. For beta = 1/2
the reference is QuantLib's finite-difference SABR engine, converged to 1e-4 in price.
Hagan is 1.1 bp off at the money and 14 bp at 60% of the forward. Obloj does no better
there (15 bp).

Both formulas share a known flaw. With F = 4.88%, alpha = 0.026, beta = 1/2,
rho = -0.1, nu = 0.4 and T = 10 (a rates-like smile), the density implied by the vols
(second difference of call prices) goes negative for strikes below about 0.9%, down
to -41 for Hagan and -111 for Obloj. `sabr.arbitrage_strike` finds the highest strike
below the forward where that happens. The fix comes after the SPY charts.

`sabr.calibrate` fixes beta, takes the ATM vol from a quadratic through the three
nearest strikes, and solves the cubic in alpha that makes the model hit it (West's
method), so the least squares only runs over (rho, nu), from three starting points.
On SPY's 2026-10-23 02:06 UTC snapshot, 56 fits (28 expiries, beta = 1 and 1/2) take
0.6 s. With beta = 1, rho sits between -0.60 and -0.71 on every expiry and nu falls
like 1/sqrt(T): nu sqrt(T) stays between 0.83 and 1.01 from 8 days to two years
(an expiry with only 23 strikes gives 0.74), the same square-root
skew decay that SSVI builds in. The spread-weighted vol RMSE is 0.05 to 0.50 vol
points past one month, close to SVI's 0.01 to 0.56 with two free parameters against
five. On the weeklies it is 1.0 to 1.5 against SVI's 0.2 to 0.3. At the lowest 8-day
strike, 31% below the forward, SABR has 75% vol where the market has 83% (Heston: 42%).
Per-expiry parameters buy a lot of skew, but not all of it.
beta = 1/2 fits the short end slightly better and the long end worse, and its rho and
nu sqrt(T) drift with maturity instead of staying flat, so beta = 1 is the default.

![SABR on SPY](docs/spy_sabr.png)

![SABR parameters](docs/spy_sabr_terms.png)

**Arbitrage-free SABR.** Hagan, Kumar, Lesniewski and Woodward (2014) write down a
one-dimensional forward equation whose solution matches the SABR expansion to the
order the formula is good for, but is a genuine density:

```
dQ/dT = d^2/dF^2 ( 1/2 D(F)^2 E(T, F) Q )
z = (F^(1 - beta) - f^(1 - beta)) / (1 - beta)
D(F) = sqrt(alpha^2 + 2 alpha rho nu z + nu^2 z^2) F^beta
E(T, F) = exp(rho nu alpha Gamma(F) T),  Gamma(F) = (F^beta - f^beta) / (F - f)
```

with absorbing boundaries that collect probability mass at F = 0 and at the top of
the grid. The E term is what lines up the ATM vol: at F = f, sqrt(E) averaged over
time gives the rho beta nu alpha T / 4 term in Hagan's formula. The grid is uniform
in y = int dz / sqrt(alpha^2 + 2 alpha rho nu z + nu^2 z^2), in which the forward has
roughly unit local vol, and z(y) has a closed form,
(alpha / nu)(sinh(nu y) + rho (cosh(nu y) - 1)). For beta < 1 the left edge is the y
of F = 0 when that lies within five standard deviations.

`sabr_pde.solve` discretizes in finite-volume form: each node carries the mass of
its cell and the flux between cells is the difference of M Q over the gap. The
matrix is tridiagonal with the two boundary masses as extra unknowns, and its
columns sum to zero against both (1, w_j, 1) and (F_0, w_j F_j, F_n), so any linear
time step conserves total mass and the forward exactly: both come out at 1e-14 on
every test case, T = 10 included. Time stepping is TR-BDF2 (a trapezoid stage to
t + 0.59 dt, then BDF2), which Le Floc'h and Kennedy single out for this problem.
Plain Crank-Nicolson rings on the initial delta: with 10 steps over 10 years it
leaves node masses as low as -0.2, where TR-BDF2 stays positive at every step count
I tried. The delta is split between the two nodes around f so that mass and mean
are exact from the start. Calls are sums over the node masses, so prices are convex
and decreasing by construction, and linear between nodes. On a lognormal case that
interpolation costs under 0.1 bp of vol at 800 nodes.

Checks: with nu = 0 the equation is CEV with absorption, which has a closed form
(non-central chi-square, Schroder 1989). Prices converge to it at second order
(error 1.4e-4, 3.5e-5, 8.6e-6 of the forward at 100, 200, 400 nodes), and the mass
absorbed at zero converges to the incomplete gamma formula, 0.209612 against
0.209611 at T = 8. With beta = 1 and nu = 0 it is Black-Scholes to 0.07 bp. At
T = 0.5 it agrees with Hagan's formula to 0.14 bp at the money and 1.7 bp one
standard deviation out. The 400 x 100 solve takes 10 ms.

![Arbitrage-free SABR](docs/sabr_arbfree.png)

On the rates-like example above, Hagan's density reaches -65 near zero and the PDE
density stays positive, with 4.4% of the mass absorbed at F = 0. Neither is exact
SABR, so the green points are a direct simulation (Euler for F with absorption,
exact lognormal steps for sigma, 2000 steps, 200k paths). At 10% of the forward the
simulation gives 37.7% vol, the PDE 40.0% and Hagan 46.4%; at the money 12.5%, 13.1%
and 13.3%. The PDE is closer at every strike, but both sit above the simulation:
nu sqrt(T) = 1.26 is far outside where the expansion is accurate, and the
simulation absorbs less mass (3.0%). With alpha = 0.0873, beta = 0.7, rho = -0.48,
nu = 0.47, f = 3.25% the picture is the same: simulation 21.5% at the money, PDE
24.3%, Hagan 25.1%.

On the 2026-10-23 20:00 UTC SPY fits, none of the 27 expiries has a negative Hagan
density within six standard deviations below the forward, with beta = 1 or 1/2. The
problem needs a forward that is close to zero relative to its vol, as with low
rates. An equity forward sits many standard deviations above zero.

**Delta hedging.** `hedging.hedge` buys (or sells) an option at one vol, holds
-delta shares computed at a hedge vol, rebalances at every step of the given paths,
finances everything at r and charges a proportional cost on each trade (the initial
hedge included, the final unwind not). It returns the discounted P&L per path, the
cost paid, and the gamma P&L, the sum of 1/2 gamma S^2 (R^2 - sigma_h^2 dt) with R
the discounted return over each step.

![Delta hedging](docs/delta_hedging.png)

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

**Heston Greeks on many states.** A hedging simulation needs the model price, delta and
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

**Vanna-volga.** Castagna and Mercurio price an option off three quotes (25 delta put, ATM,
25 delta call) as its Black-Scholes price at the ATM vol plus the smile cost of the three
options that match its vega, vanna and volga. With every Greek at the ATM vol, vanna is
-vega d2 / (S sigma sqrt(T)) and volga is vega d1 d2 / sigma, and d1 d2 = d2^2 + sigma
sqrt(T) d2. Writing y_i = x_i vega_i / vega, the three conditions become sum y_i p(d2_i) =
p(d2) for p = 1, d2 and d2^2, which is quadratic interpolation in d2, and d2 is linear in
ln K. So the weights are the Lagrange basis in ln K times a vega ratio, which is the closed
form in `vannavolga.weights`; a test checks it against a 3 x 3 solve to 1e-11.
`second_order` is their second-order vol approximation, rewritten as sigma_2 + q /
(sigma_2 + sqrt(sigma_2^2 + d1 d2 q)) so that it has no 0/0 at the money.

![SPY vanna-volga](docs/spy_vannavolga.png)

On SPY (2026-10-29 01:31 UTC quotes, pillars at the quotes nearest 25 delta put, the
forward and 25 delta call) the method reprices every quote between the pillars to 0.01 to
0.04 vol points, and the second-order formula is as good. Between 10 and 90 delta it is off
by 0.32 to 0.76 vol points RMSE against 0.03 to 0.13 for a butterfly-free SVI fit. Below
the put pillar the vanna-volga smile turns over and falls while the quotes keep rising:
three quotes and a quadratic in ln K cannot carry an equity put wing. The method was built
for FX smiles, which are closer to symmetric.

**Vega, vanna and volga hedging.** `vegahedge` sells a 3 month 90 put under the Heston
parameters calibrated to SPY earlier (v0 = 0.0276, kappa = 3.55, theta = 0.0505, xi = 1.48,
rho = -0.67) and hedges it on 2,000 QE paths. Every option is marked with the Heston price
on every path, so the market is the model and the trader's Greeks are what change. The
strategies: stock at the Black-Scholes delta (at the option's own implied vol), at the
Heston delta, and at the minimum-variance delta; stock plus a 6 month ATM call against vega,
with Black-Scholes or Heston ratios; and stock plus 6 month 90, 100 and 110 strike options
matching Black-Scholes vega, vanna and volga. The P&L is the sum of holdings times price
changes, so with r = 0 every strategy has mean zero under the pricing measure, and every
simulated mean is within 0.6 standard errors of it.

![Vega hedging](docs/vega_hedging.png)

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

**Vanna-volga hedging under SABR.** Heston has one mean-reverting variance factor, and the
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

![Vanna-volga under SABR](docs/sabr_hedging.png)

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

**Gamma scalping on SPX.** `scalp.scalp` buys a 21 trading day ATM straddle on every
close from 1990-01-02 to 2026-10-02 (9,252 of them), prices it with Black-Scholes at an
entry vol, and hedges it on the closes until expiry. The data is CBOE's daily SPX and VIX
history. Rates and dividends are set to zero. P&L is quoted in vol points: dollars divided
by the straddle's vega at entry, so a 1990 straddle on SPX at 350 and a 2026 one at 7,500
are on the same scale.

![Gamma scalping](docs/gamma_scalping.png)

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

**Barrier options.** `barrier.price` is Reiner and Rubinstein's closed form in Haug's
notation: two vanilla legs struck at K and at H, their images reflected in the barrier,
and a rebate term, combined with different signs in each of the 16 cases (down or up, in
or out, call or put, K above or below H). The table of signs is `_TERMS`. Knock-in
rebates are paid at expiry and knock-out rebates when the barrier is hit. The tests
reproduce all 36 entries of Haug's table for sigma = 25% and NAG's worked down-and-in put
(7.7988) to four decimals, and in plus out equals the vanilla to 1e-12 in 16 cases.

Listed barriers are monitored on closes. Broadie, Glasserman and Kou (1997) showed that a
price with m monitoring dates is, to o(1/sqrt(m)), the continuous price with the barrier
moved away from the spot by a factor exp(beta sigma sqrt(T/m)), where
beta = -zeta(1/2) / sqrt(2 pi) = 0.5826 and zeta is the Riemann zeta function.
`barrier.discrete` applies that shift. To check it, `barrier.pde` runs Crank-Nicolson in
ln S. With continuous monitoring the grid stops at the barrier, which gets the rebate as
a Dirichlet condition. With discrete monitoring the grid runs past the barrier, the
solution is reset to the rebate beyond it on every monitoring date, and Rannacher's
implicit half steps restart after each reset, since the reset puts a jump back into the
solution. My first version kept the barrier on a grid node and converged at first order:
a down-and-out call with H = 90, sigma = 30% and 125 dates came out 7.470, 7.501 and
7.519 on 500, 1000 and 2000 nodes, for a limit of 7.5373. With the barrier halfway
between two nodes it gives 7.546, 7.539 and 7.538.

![barrier options](docs/barrier.png)

On the left (`examples/exotics.py`), the shifted barrier is within 0.003 of the PDE from
32 dates on, while the continuous price is still 0.36 too low at 504 dates. With 4 dates
the expansion is not good enough yet (0.22 off). The correction is weaker when the payoff
is in the money at the barrier: on 125 dates it misses an up-and-out call (K = 100,
H = 115) by 1.3% and a down-and-out put (H = 90) by 2.0%, against less than 0.001% for
the down-and-out call and the up-and-out put with the same barriers.

A Monte Carlo that only checks the barrier at its time steps prices a discrete barrier,
so with 256 steps the continuous down-and-out call still comes out 0.49 too high (right
panel). Between two simulated points ln S is a Brownian bridge, and the chance that it
touched the barrier in between is exp(-2 d0 d1 / (sigma^2 dt)), with d0 and d1 the log
distances to the barrier at both ends. `barrier.mc` multiplies the survival probabilities
1 - p along each path instead of drawing a uniform per step, which keeps that noise out.
ln S is exactly a Brownian motion with drift and the bridge does not depend on the drift,
so the estimate has no monitoring bias at any step count: with 2 steps it is 0.002 off,
a third of a standard error. A vanilla option is the control variate. The C++ test checks
the survival rate of 4-step paths against the closed-form first passage probability.
Rebates are paid at the end of the step in which the barrier is hit, which is the
contract under discrete monitoring and an O(dt) approximation with the bridge.

**Double barriers.** A knock-out with barriers L < S < U has no single reflection: the
image of the starting point in L must itself be reflected in U, and so on. Kunitomo and
Ikeda (1992) sum the images, which sit at shifts of 2n ln(U/L) in log space, and get a
series of Reiner-Rubinstein-like terms for n from minus to plus infinity. The barriers
may also curve as L e^{d_l t} and U e^{d_u t}. `double_barrier.price` writes every
payoff as an asset leg and a cash leg over a strike window [A, B] inside the band, so a
call is the window [max(K, L), U], a put [L, min(K, U)] and the double no-touch the
whole band paying cash. Each term is computed as exp(log weight + log(N(a) - N(b))) with
`log_ndtr`, because the image weights (U/L)^{n mu} overflow for small sigma while the
normal differences underflow, and only their product is finite. The sum stops when a
pair of terms is under 1e-16. MathWorks documents a flat and a curved double knock-out
call (1.1073 and 1.4548), and both match to the four digits printed.

The images converge fast when sigma^2 T is small next to ln(U/L)^2. The opposite case
suits the other classic solution: the killed process has a discrete spectrum on the
band, so its transition density is a sine series
(2/l) sum sin(n pi xi/l) sin(n pi eta/l) e^{-sigma^2 n^2 pi^2 T / (2 l^2)}, times a
Girsanov factor for the drift, with l = ln(U/L). Integrating e^{a eta} sin(omega eta)
against a call or put payoff has a closed form, so `method="eigen"` is a vectorized sum
over n with no quadrature. The two derivations share nothing but the answer, and the
tests hold them to 1e-8 over short and long, narrow and wide cases. Pushing U to 1e6
gives the single down-and-out closed form back to 1e-12. A random sweep of 200
contracts checks that the double knock-out is never above either single knock-out and
that the two singles minus the double never exceed the vanilla. On my machine one price
costs 0.24 ms with the images and 0.03 ms with the sine series.

`double_barrier.pde` is the same Crank-Nicolson as the single barrier solver, with the
grid between the barriers for continuous monitoring and the barriers halfway between two
nodes for discrete monitoring (the cell-averaged payoff never straddles them). Spot
generally falls between nodes, so price, delta and gamma come from the cubic through the
four nearest nodes. On the MathWorks case the error falls by a factor of 4 per doubling,
and on 800 x 800 it is within 2e-6 relative of the series. With 12 fixings the PDE is
1.2 standard errors from a 400k path Monte Carlo. Broadie-Glasserman-Kou on both
barriers shifts L down and U up by e^{0.5826 sigma sqrt(dt)}. On 50 fixings of the
MathWorks call it gives 1.3419 against 1.3215 from the PDE and 1.3149 +/- 0.0055 from
Monte Carlo, the same failure as the single up-and-out call: the payoff is large at
the upper barrier.

The volatility can also be a function sigma(S, t), evaluated at the middle of each time
step. `localvol.spot_vol` turns a total variance surface w(k, T) into Dupire's local vol
in spot terms, and on the SSVI test surface the PDE with far barriers reprices puts at
three strikes to within 5e-4 relative of the surface's own Black-Scholes prices.

**Vanna-volga for barriers.** FX desks price barrier options off three quotes the same
way as vanillas: hedge the exotic's vega, vanna and volga with the 25 delta put, the
ATM and the 25 delta call, and add the cost of that hedge at market vols over its cost
at the ATM vol. `vannavolga.exotic` takes any pricer f(S, sigma), bumps it for the three
Greeks and solves the 3 x 3 system. On a vanilla it reproduces Castagna and Mercurio's
closed form to 1e-7, as it should: their weights are the unique solution of the same
system. Bossens et al. (2010) point out that near a barrier vanna is large while the
survival probability is small, so desks multiply the correction by something like the
no-touch probability, and `survival` does that.

![SPY barriers](docs/spy_barriers.png)

`examples/spy_barriers.py` prices two families on the 27-day SPY expiry with daily
fixings, quotes from 2026-11-07, spot 735.29: a double no-touch on S(1 -/+ w) and an
ATM up-and-out call. Black-Scholes and vanna-volga use the shifted series. Local vol is
the eSSVI surface fitted to every expiry under six months, run through the discrete
PDE. Heston is calibrated to this expiry alone and simulated with QE on four steps a day,
400k paths. Heston fits the pillars to 0.6 vol points. eSSVI cannot bend to this
expiry and is 1.6 points rich at the 25 delta put, which flatters local vol on the lower
barrier.

| contract | BS | VV | VV x survival | local vol | Heston |
|---|---|---|---|---|---|
| double no-touch, 4% | 0.248 | 0.249 | 0.248 | 0.326 | 0.355 |
| double no-touch, 6% | 0.566 | 0.526 | 0.543 | 0.647 | 0.659 |
| double no-touch, 12% | 0.956 | 0.958 | 0.958 | 0.897 | 0.908 |
| up-and-out, 3% | 0.86 | 0.71 | 0.79 | 1.83 | 2.14 |
| up-and-out, 5% | 3.31 | 4.81 | 4.34 | 8.65 | 8.83 |
| up-and-out, 10% | 12.30 | 20.00 | 19.50 | 16.86 | 17.08 |

Local vol and Heston agree with each other far better than either agrees with
vanna-volga. SPY's skew is steep and spot and vol move against each other: Heston starts
at 13.3% vol with rho = -0.8, so the paths that rally do it at even lower vol and a 5% up
barrier survives far more often than the 19.9% ATM vol says,
and the up-and-out call is worth 2.6 times its Black-Scholes price. Vanna-volga only sees
the three pillars through second-order Greeks at the ATM vol. Near the barrier it moves
the price the wrong way (the 3% up-and-out drops from 0.86 to 0.71 when both models say
1.8 to 2.1), and far from it the correction overshoots past the vanilla itself (20.00
against 17.98 on the market smile), an arbitrage that desks clamp away. Survival
weighting softens both errors without fixing them. On the wide double no-touch the
opposite happens: the 12% band is mostly a bet on the left tail beyond the 25 delta
put, which the pillars cannot see, and both smile models value it 5 to 6 cents lower
per dollar.

**Local vol from SVI slices.** The eSSVI miss above is a shape problem: one rho and a
power law in theta for the whole surface cannot follow a 27-day smile whose put wing is
steeper than its neighbours'. `slices.SliceSurface` keeps one raw SVI slice per expiry and
builds the surface between them the way Gatheral and Jacquier (2014) suggest, by
interpolating call prices at fixed forward log-moneyness,
c(k, T) = a c(k, w_i(k)) + (1 - a) c(k, w_(i+1)(k)) with a linear in T, and scaling total
variance in proportion to T before the first slice and after the last. If the slices are
butterfly-free and ordered (w_i <= w_(i+1) everywhere), every interpolated slice is a
mixture of arbitrage-free prices and dc/dT >= 0, so Dupire's local variance is
non-negative. It is computed in closed form instead of by differences, because the
finite-difference version is 0/0 in the wings the PDE grid reaches:

    sigma_loc^2 = 2 (c_(i+1) - c_i) / (T_(i+1) - T_i) / (e^k (a p_i + (1 - a) p_(i+1))),

with p_i the SVI density in log-moneyness, so the denominator never cancels; the OTM Black
price uses erfcx and e^k phi(d2) = phi(d1) so it keeps full relative precision 30
standard deviations out. Before the first slice it reduces to Gatheral's
(dw/dT) / g(k, w). The analytic form matches finite differences to 5e-4 relative, and the
local vol PDE reprices the interpolated surface to 1e-3 at 80, 100 and 120 strikes between
and on slices out to a year.

Ordering is the hard part. Fitted one at a time, 13 of the 19 consecutive SPY pairs cross,
all of them in the wings beyond the quotes: the 10-day expiry only has strikes within 7% of
the forward, so its extrapolated wings are arbitrary. Fitting forward with a floor at the
previous slice dragged those wings into later expiries (up to 12 vol points RMSE at 12 and
13 days in the first run). `slices.fit` goes the other way, since longer expiries have the
wider strike ranges (down to a third of the forward from 132 days on): the longest expiry
is fitted freely, and each shorter one is capped by the slice after it on |k| <= 3
(`svi.fit(..., below=...)`). The cap is a penalty fit (least squares on
the quotes plus a hinge on cap violations and on g < 1e-4) with the penalty weight raised
from 1e-4 to 1e6 times the largest quote weight. Starting stiff converges to a poor
local minimum (cost 4,496 against 7.2 on the 12-day slice). SLSQP with the cap as 1,601
inequality constraints stalled at the start point.

![SPY local vol from SVI slices](docs/spy_slice_barriers.png)

`examples/spy_slice_barriers.py` fits both surfaces to the 20 SPY expiries under six
months (2026-11-07). The slices fit inside 0.07 to 0.79 vol points RMSE between 5 and 95
delta, eSSVI 0.79 to 2.29, and the smallest gap between consecutive slices is -6e-8 in total
variance. Run through the local vol PDE, the 27-day vanillas come out at:

| strike | call delta | market | eSSVI local vol | slice local vol |
|---|---|---|---|---|
| 660 | 0.90 | 33.00 | 35.57 | 33.34 |
| 705 | 0.75 | 25.48 | 27.19 | 25.03 |
| 739 | 0.50 | 19.87 | 19.76 | 19.50 |
| 762 | 0.25 | 16.26 | 15.42 | 16.51 |

The slice local vol reprices its own slice to 0.002 points on a finer grid, so the 0.37 at
the money is the SVI slice missing the mid there, inside its 0.34 RMSE. Across expiries,
with daily fixings (undiscounted probabilities):

| days | DNT 5%, BS | eSSVI | slices | down one-touch 95%, BS | eSSVI | slices |
|---|---|---|---|---|---|---|
| 9 | 0.825 | 0.831 | 0.834 | 0.075 | 0.131 | 0.136 |
| 20 | 0.536 | 0.618 | 0.578 | 0.209 | 0.232 | 0.227 |
| 27 | 0.414 | 0.516 | 0.457 | 0.269 | 0.265 | 0.268 |
| 47 | 0.203 | 0.292 | 0.246 | 0.393 | 0.337 | 0.353 |
| 69 | 0.099 | 0.139 | 0.128 | 0.465 | 0.395 | 0.405 |
| 104 | 0.032 | 0.050 | 0.041 | 0.535 | 0.438 | 0.468 |

eSSVI puts the 5% double no-touch 4 to 6 cents on the dollar above the slices from 20 to
47 days. Its local vol is higher on the put side but dips just above spot (13.0%
against 15.1% at k = 0.03 on 27 days, top right in the chart), so the upper barrier is hit
less often. The one-touch differences between the two surfaces are at most 3 cents.
Black-Scholes at the ATM vol is off by up to 7 cents in both directions: it underprices the
touch at 9 days, where the implied vol at the 95% strike is far above ATM, and overprices
it from 47 days on.

**Calibrated vanna-volga weights.** The market shortcut above scales the whole smile cost by
the survival probability. Bossens, Rayee, Skantzos and Deelstra (2010) split it. The
pillars give a market price per unit of each Greek, Omega = G^-1 c, where G holds the vega,
vanna and volga of the three pillar options at the ATM vol and c is what each pillar costs
on the smile over the ATM vol. Any three options spanning the same space (25 delta put,
ATM, 25 delta call, or ATM, risk reversal and butterfly) give the same Omega. The exotic
then gets

    X = X_BS + p_vanna X_vanna Omega_vanna + p_volga X_volga Omega_volga,
    p_vanna = a gamma,    p_volga = b + c gamma,

with the vega term dropped and gamma either the survival probability or the expected first
exit time over T, each averaged over the money-market and share measures (drift r - q and
r - q + sigma^2, the domestic and foreign measures in their FX setting). `firstexit.py`
has both: survival in closed form for one barrier and through the image series for two,
and E[min(tau, T)] / T as Gauss-Legendre over the survival curve. The tests check it
against the reflection principle, the driftless double-barrier exit time
ln(U/S) ln(S/L) / sigma^2, ln(S/L) / |nu| with drift towards the barrier, a Brownian
bridge Monte Carlo, and the asset-or-nothing knock-out for the share measure. Since a, b
and c enter linearly, `vannavolga.fit_weights` is one least-squares solve.

![Calibrated vanna-volga weights on SPY](docs/spy_vv_weights.png)

`examples/spy_vv_weights.py` prices 144 contracts on six expiries (9 to 104 days, daily
fixings) through the slice local vol PDE and uses that as the market: down and up
one-touches 2 to 10% away, double no-touches 3 to 10% wide and up-and-out calls struck at
spot. The weights are fitted to 18 one-touches (20, 27 and 47 days; barriers 3, 5 and 8%)
and scored everywhere else. RMSE in cents per 1 of payout, with contracts whose price is
outside 1 to 99 cents left out:

| | train | OT, other barriers | OT, other expiries | DNT | up-and-out call |
|---|---|---|---|---|---|
| contracts | 18 | 23 | 39 | 33 | 24 |
| Black-Scholes at ATM vol | 5.32 | 5.88 | 6.01 | 2.04 | 392 |
| vanna-volga, full | 4.95 | 6.22 | 9.18 | 5.51 | 127 |
| vanna-volga x survival | 2.22 | 2.30 | 2.69 | 2.78 | 171 |
| market weights, survival (1, 0.5, 0.5) | 2.58 | 2.67 | 3.56 | 3.81 | 157 |
| market weights, exit time (1, 0, 1) | 3.01 | 2.97 | 3.93 | 3.19 | 139 |
| fitted a, b, c on survival | 1.68 | 1.97 | 2.40 | 7.91 | 198 |
| fitted a, b, c on exit time | 1.50 | 1.55 | 2.14 | 7.58 | 196 |
| fitted a = c, b = 0 on exit time | 1.90 | 1.93 | 2.64 | 2.48 | 193 |

The up-and-out call column is in cents per share on a 735 spot.

The free fit is the best on one-touches and the worst on double no-touches. On exit time
it lands at a = 0.70, b = -2.54, c = 3.63, so p_volga goes negative below gamma = 0.70.
The training one-touches all have gamma between 0.6 and 1, and the narrow double
no-touches sit below that, where the line extrapolates into nonsense. With one parameter
(a = c = 0.68, b = 0, the form Bossens et al. settle on, at 0.42 for USDCHF and 0.60 for
USDJPY) the one-touch error is 2 to 16% below the survival shortcut and the double
no-touch error is the lowest of the vanna-volga variants. Black-Scholes at the ATM vol does
better there (2.04), but only because its errors change sign across band widths. The
one-parameter fit also holds up on other dates. Fitted on
2026-11-07 and applied to the 27 to 30 day one-touches and double no-touches of earlier
snapshots:

| date | contracts | BS | VV x survival | market, exit time | fitted a = c |
|---|---|---|---|---|---|
| 2026-10-19 | 20 | 3.91 | 2.23 | 2.57 | 1.71 |
| 2026-10-21 | 19 | 3.57 | 1.88 | 2.31 | 1.55 |
| 2026-10-22 | 19 | 3.95 | 2.30 | 3.61 | 2.04 |

None of the weightings fixes the up-and-out call. Its price is mostly vanilla call value
that dies at the barrier, the barrier sits where SPY's call-side local vol is lowest, and
any attenuated vanna-volga adjustment stays $1.3 to $2.0 per share away from local vol.
Wystup points out the same failure for reverse knock-outs in FX. The 22 October date also
showed a slice-surface bug: slices fitted with rho = -1 have a call wing whose total
variance tends to zero, the SVI density underflows, and Dupire was 0/0 there. Local
variance is now 0 wherever the density is exactly 0.

**Interactive surface.** `docs/spy_surface.html` is one self-contained page (1.4 MB of data
plus plotly.js from a CDN) written by `examples/spy_surface_page.py` through `viewer.py`. A
session picker runs over every cached SPY snapshot, the last one per trading session (eight
between 19 Oct and 17 Nov 2026). Each session shows a 3D surface with the mid quotes on it,
switchable between the SVI slices, one eSSVI surface fitted to all expiries, and Dupire
local vol on the slices, plus a smile panel with a slider over expiries (bid/ask band, mid,
SVI slice and eSSVI dashed). The slider keeps its tenor when the session changes. The grid
stops at the 5 and 95 delta quotes of each expiry, interpolated in T, since past the last
quote the short slices are extrapolation: on the 9-day slice the call wing local vol reached
10,000% before the mask. The largest gap between the slice and eSSVI surfaces inside the
quotes is 2.5 to 2.8 vol points in October and 4.4 on 6 November, after the 4.4% drop. Local
vol has ridges at every slice expiry, which is what price interpolation linear in T between
slices does: dC/dT jumps at each knot, so local variance is piecewise smooth in T, not
smooth. Building the page takes 50 to 100 s per session. Clone the repo and open the file in a browser.

**Asian options.** Vecer (2001) replicates the average. Holding
Delta_t = (e^{-q(T-t)} - e^{-r(T-t)}) / ((r - q) T) shares, financed in cash, turns
X_0 = Delta_0 S - e^{-rT} K into X_T = A_T - K. With the stock as numeraire,
z = X_t / (S_t e^{-q(T-t)}) follows dz = sigma (phi_t - z) dW, where
phi_t = (1 - e^{-(r-q)(T-t)}) / ((r - q) T), and the call is S e^{-qT} u(0, z_0) with

    u_t + sigma^2 (phi_t - z)^2 u_zz / 2 = 0,    u(T, z) = max(z, 0).

That is one space dimension with no drift and no discounting. A discrete average only
changes phi_t, which becomes a step function that drops by e^{-(r-q)(T - t_i)} / n at
each fixing t_i, so `asian.vecer` takes `n_fix` and lines its time steps up with the
fixings. Delta and gamma come from u by the chain rule, and gamma is
e^{-qT} u_zz (K e^{-(r-q)T})^2 / S^3. The call minus the put is z itself, a linear
function the scheme reproduces exactly, so put-call parity holds to 1e-11.

z - phi_t is roughly lognormal, so the grid reaches down to
phi_0 - (K/S) e^{-(r-q)T} e^{n_sd sigma sqrt(T)}. With n_sd = 6 the long, volatile case
below was 7e-5 off on 800 nodes, worse than on 400, because the grid was mostly empty
space. n_sd = 4 gives at most 4e-6 over Linetsky's seven cases on 800 nodes and 1e-6 on
1600. On 1600 x 800 (about 50 ms each), against Linetsky's (2004) spectral expansion:

| S | r | sigma | T | Linetsky | Vecer error | lognormal error |
|---:|---:|---:|---:|---:|---:|---:|
| 2.0 | 0.02 | 0.10 | 1 | 0.0559860415 | -2.4e-8 | 6.8e-5 |
| 2.0 | 0.18 | 0.30 | 1 | 0.2183875466 | -1.5e-7 | 1.44e-3 |
| 2.0 | 0.0125 | 0.25 | 2 | 0.1722687410 | 3.9e-8 | 1.22e-3 |
| 1.9 | 0.05 | 0.50 | 1 | 0.1931737903 | 9.9e-7 | 2.21e-3 |
| 2.0 | 0.05 | 0.50 | 1 | 0.2464156905 | 1.5e-7 | 3.38e-3 |
| 2.1 | 0.05 | 0.50 | 1 | 0.3062203648 | -4.3e-7 | 4.43e-3 |
| 2.0 | 0.05 | 0.50 | 2 | 0.3500952190 | 8.9e-7 | 9.11e-3 |

The errors fall by about four on each doubling of the grid. The discrete version agrees
with the Kemna-Vorst controlled Monte Carlo within four standard errors at 12 and 52
fixings, and its delta with the pathwise Monte Carlo delta. `asian.lognormal` is the
Levy (continuous) and Turnbull-Wakeman (discrete) approximation: a lognormal with the
average's first two moments. E[A^2] for the continuous average is
(2 S^2 / T^2) int_0^T e^{gu} u exprel((g + sigma^2) u) du with g = r - q, done with
32-point Gauss-Legendre, so r = q needs no special case. It overprices every case, by
0.1% at 10% vol and 2.6% at 50% vol over two years.

**C++ core.** `cpp/` has seven kernels behind a C ABI (`vl_heston_qe`,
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

![C++ speedups](docs/core_speed.png)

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

**Rough Bergomi.** The variance is V_t = xi exp(eta Y_t - eta^2 var(Y_t) / 2), with
Y_t = sqrt(2H) int_0^t (t - s)^(H - 1/2) dW_s, and the log price follows
d ln S = sqrt(V) dZ - V dt / 2 with Z = rho W + sqrt(1 - rho^2) W'. Y is a Volterra
integral with a singular kernel, so a plain Riemann sum gets it badly wrong for small
H. The hybrid scheme of Bennedsen, Lunde and Pakkanen (2017) with kappa = 1 treats
the most recent step exactly: the pair (dW_i, integral over the step of
(t_{i+1} - s)^(H - 1/2) dW_s) is Gaussian with a closed-form 2 x 2 covariance. Older
steps use the kernel evaluated at b*_k, the point where the kernel equals its own
average over cell k, and that sum is a convolution done with an FFT. The `exact`
scheme simulates the same grid by Cholesky on the 2n x 2n covariance of (Y, W). Its
Y-Y block uses Cov(Y_s, Y_t) = 2H s^(2H) x^(H - 1/2) 2F1(1, 1/2 - H; H + 3/2; 1/x) /
(H + 1/2) with x = t/s, which follows from Euler's integral for 2F1 and matches
quadrature to 1e-14.

Under the hybrid scheme Var(Y_t) comes out up to 0.08% below t^(2H) for H = 0.07.
The compensator uses the scheme's own variance, so E[V_t] = xi holds exactly on the
grid, and a test checks it at three dates for both schemes. With BLP's parameters
(xi = 0.235^2, eta = 1.9, H = 0.07, rho = -0.9, from Bayer, Friz and Gatheral) the
two schemes give the same smiles, as in BLP's Figure 4. Over 1M paths each, the
largest gap is 1.5 standard errors on the 15-day expiry. At T = 1 the hybrid smile
sits 0.07 vol points above the exact one between k = 0 and 0.2, 2.0 to 2.3 standard
errors; a 400k-path run with other seeds had it below there, so I read it as noise
(T = 1: 34.94% exact and 34.90% hybrid at k = -0.6, 19.76% and 19.83% at the money).

![rough Bergomi](docs/rbergomi.png)

The right panel is the point of the model. The ATM skew follows a power law in T from
one day to one year, with a fitted slope of -0.461 where the short-time theory says
H - 1/2 = -0.430. The dashed line is the leading-order limit of Bayer, Friz,
Gulisashvili, Horvath and Stemper, rho eta sqrt(2H) / (2 (H + 1/2)(H + 3/2))
T^(H - 1/2). The simulation sits 10% under it at T = 0.002 and 26% under at T = 1,
which is not surprising with a vol of vol as large as eta = 1.9. With eta = 0.5 and
H = 0.1 the fitted slope is -0.39 to -0.42 across seeds against -0.40, and that is
the case the tests use. Heston's skew, by contrast, tends to a constant as T goes to
zero, which is part of why it could not fit the 8-day SPY smile above.

**Turbocharged pricing.** Conditional on the Brownian motion W that drives the variance,
the log price is Gaussian (Romano and Touzi). With S1 = exp(rho int sqrt(V) dW -
rho^2 Q / 2) and the integrated variance Q = int V dt,
ln S_T given W is N(ln S1 - (1 - rho^2) Q / 2, (1 - rho^2) Q). So the payoff can be
replaced by its conditional expectation X = BS(S1, K, (1 - rho^2) Q), a Black-Scholes
price with none of the W' noise left in it. The control variate is
Y = BS(S1, K, rho^2 (Qmax - Q)), with Qmax the largest Q in the sample. Y is the time-T
value of a timer option on S1 that expires once S1 has accumulated rho^2 Qmax of
variance, so its mean is the known BS(1, K, rho^2 Qmax). The estimate is the mean of
X + alpha Y minus alpha E[Y], with alpha fitted by regression, on antithetic pairs of
(W, W'). At rho = 0 the control is a constant and only the conditioning helps; at
rho = -1 the conditioning does nothing and Y carries it. `mixed_otm` has a numpy and a
C++ version, which agree to 1e-11 on the same paths. Because the simulated grid is
conditionally lognormal too (the scheme freezes V over each step), the estimator is
unbiased for the discretized model, and a test checks it against plain payoffs on the
same paths.

With McCrickerd and Pakkanen's parameters (xi = 0.235^2, eta = 1.9, H = 0.07,
T = 0.25, 312 steps) the mixed estimator reproduces their Table 2 to 0.05 vol points.
`examples/rbergomi_turbo.py` repeats their variance experiment: 200 estimates of the 10
delta put, ATM and 10 delta call vols from 2,000 paths each, RMSE against Table 2 in
vol points, on one thread:

| rho | estimator | 10P | ATM | 10C | ms per estimate |
|---|---|---:|---:|---:|---:|
| -0.9 | plain | 0.84 | 0.50 | 0.36 | 18.4 |
| -0.9 | antithetic | 0.86 | 0.50 | 0.36 | 10.7 |
| -0.9 | mixed | 0.35 | 0.23 | 0.18 | 10.9 |
| 0 | plain | 0.63 | 0.84 | 0.86 | 18.4 |
| 0 | antithetic | 0.64 | 0.78 | 0.89 | 10.6 |
| 0 | mixed | 0.18 | 0.10 | 0.19 | 10.8 |

Runtime times mean squared error, the cost of a confidence interval of a given width,
drops 8.8 times at rho = -0.9 and 41 times at rho = 0 (the paper has 13 and 34).
Antithetics alone only save time (two price paths per Volterra path); at a fixed path
count the error does not move. For a fixed seed the mixed estimate is also smooth in the
parameters, which is what makes least squares on simulated vols work.

**Rough Bergomi on SPY.** The model takes a whole forward variance curve xi(t), and the
market quotes one: E[int_0^T V dt] is the variance swap, which a log contract replicates
with 2 int OTM(K) / K^2 dK. `varswap.total_variance` integrates that over a smile on
(-inf, 0) and (0, inf), written with `log_ndtr` so the put times e^(-k) never
overflows. On a flat smile it returns the input to rounding, on an SVI smile it agrees
with Fukasawa's z-space formula, int w(k(z)) phi(z) dz with z = -d2, to 2e-16, and on a
Heston smile it gives E[int v dt] to 2e-7. Differencing the total variances of
consecutive expiries gives a piecewise-constant xi(t), so `calibrate` only has to find
H, eta and rho. It runs bounded least squares on spread-weighted vol errors between 5
and 95 delta, pricing each expiry with the mixed estimator on fixed seeds. On synthetic
smiles made with the same seeds it recovers the parameters to 5e-7. Against smiles from
400k independent paths, a 20k-path calibration returned H = 0.1008, eta = 1.498 and
rho = -0.7995 (truth 0.1, 1.5 and -0.8).

On the 2026-10-27 snapshot, with 7 expiries from 7 to 94 days, 40k paths and 128 steps,
it takes 6.7 seconds and gives H = 0.178, eta = 2.95 and rho = -0.647. Heston on the
same quotes gives v0 = 0.0202, kappa = 5.16, theta = 0.0514, xi = 1.51, rho = -0.626.
Inside the band the two are close: spread-weighted vol RMSE of 0.31 to 0.68 points for
rough Bergomi and 0.33 to 0.64 for Heston, each better on some expiries. Outside it they
are not. On the puts beyond 5 delta rough Bergomi is off by 0.7 to 2.8 vol points and
Heston by 2.0 to 7.3. At the lowest 7-day strike, 21% below the forward, the market has
about 57% vol, rough Bergomi 47% and Heston 34%.

![rough Bergomi on SPY](docs/spy_rbergomi.png)

The skew panel measures all three the same way, as the slope at k = 0 of a quadratic
through the 25 to 75 delta vols. The market's ATM skew falls like T^-0.36 from 7 days to
5 months, rough Bergomi's like T^-0.41 and Heston's like T^-0.43. Between 7 and 17 days
rough Bergomi overshoots it by 12 to 21% and Heston by 21 to 24%. Abi Jaber and Li
(2024) found the same on SPX: rough Bergomi's skew is too steep at a week and then
decays too fast. The fitted H = 0.18 is a compromise between the steep wings and the
gentler ATM slope, not a measurement of roughness.

Bergomi models without roughness:

Abi Jaber and Li (2024) argue that SPX smiles do not need a rough kernel. They write
every model as V_t = xi_0(t) exp(X_t - Var(X_t) / 2) with X_t = int_0^t K(t - s) dW_s and
change only K: rough Bergomi has eta sqrt(2H) t^(H - 1/2), the one-factor model
eta eps^(H - 1/2) exp(-(1/2 - H) t / eps), the path-dependent model eta (t + eps)^(H - 1/2),
and the two-factor model adds a second exponential with H_l = 0.45 driven by the same
Brownian motion. eps is one week and H can be negative, so H is a shape parameter here.
`bergomi.py` has the three new kernels.

All three are bounded, which allows one simulator that is exact on the time grid for any
of them. On a uniform grid the vector (dW_1, ..., dW_n, X_t0, ..., X_t(n-1)) is Gaussian
with covariances that depend only on lags: Cov(X_ti, dW_j) is the integral of K over one
step at lag i - j, and Cov(X_ti, X_tk) adds one per-step term G[i - j, k - j] for every
step j below both. Eight Gauss-Legendre nodes per step give G and the lag integrals in
one matrix product, and the covariance builds up along diagonals. The dW block is
diagonal, so X = dW B^T / dt + R^(1/2) z, where R is what is left of Cov(X) once the dW
part is removed. R^(1/2) is the symmetric square root, not a Cholesky factor or a raw
eigenvector matrix, because calibration reuses the same normals for every parameter
value and needs the paths to move smoothly with the parameters. Each path costs two
matrix products. Pricing uses the same conditional (mixed) estimator as rough Bergomi.

Checks: the grid covariance matches the closed form for one and two exponentials to
1e-13 and the path-dependent variance and Cov(X_t, W_t) to 1e-12; E[S_T], E[S1_T] and
the realized variance are unbiased within four standard errors on a stepped xi curve; with
eta = 0 the smile is flat at the grid variance with zero standard error; and the
one-factor model agrees with an exact Ornstein-Uhlenbeck recursion, a different
algorithm, within four standard errors on 200k paths. `atm_skew` is the first-order
expansion rho / (2 T^2) int_0^T (T - u) K(u) du. It reproduces the published rough
Bergomi power law and the one-factor limit rho eta eps^(H - 1/2) / 4 as T goes to 0.
With eta divided by 10 the simulated skew matches it within 0.4% on six seeds, once the
1/n that left-point freezing of V removes on an n-step grid is accounted for.

![four Bergomi kernels on SPY](docs/spy_bergomi.png)

On the same 2026-10-27 quotes and 7 expiries from 7 to 94 days as above, rough Bergomi
comes back unchanged (H = 0.178, eta = 2.95, rho = -0.647). The one-factor model gives
eta = 3.77, H = 0.251, rho = -0.620, a 28 day mean reversion, and the path-dependent one
eta = 0.620, H = -0.261, rho = -0.616. The two-factor fit sends eta_l to 1.6e-9 and
lands on the one-factor model: within three months the slow factor has nothing to add.
Inside 5 to 95 delta the one-factor model has the lowest vol RMSE on 6 of 7 expiries
(0.17 to 0.44 points, rough Bergomi 0.31 to 0.68). Rough Bergomi still has the best
7 day put wing (1.44 against 1.61 and 1.96) and the worst 24 to 38 day wing. On the ATM skew from
7 to 17 days the one-factor model is off by 3.2% on average, path-dependent by 8.7% and
rough Bergomi by 16.0%. Beyond 17 days all three are off by about 7%. Log-log skew
slopes: market -0.362, one-factor -0.370, path-dependent -0.383, rough Bergomi -0.405.

![rough, one-factor and two-factor Bergomi from 7 days to 2 years](docs/spy_bergomi_term.png)

The second fit covers 10 expiries from 7 to 780 days with 256 steps. Rough Bergomi moves
to H = 0.087, eta = 2.40, rho = -0.815, so its H depends on which maturities it is asked
to fit. The one-factor model has to carry the long end with one decay rate and picks
H = 0.383 (a mean reversion of 60 days), which flattens its skew below a month. The
two-factor model splits the work: a fast factor with eta = 0.620, H = -0.091 (12 days)
and a slow one with eta_l = 2.86 (0.38 years), rho = -0.685. Mean vol RMSE over the 10
expiries is 0.33 points for two-factor, 0.50 for one-factor and 0.53 for rough
Bergomi, and two-factor is best on 8 of them. On the skew, rough Bergomi is the best
fit past six months (1.4% off) and the worst under a month (30.9%); two-factor is off by
11.2% and 4.2%. Every model overshoots the 30 to 180 day skew, so what the two-factor
model gets wrong is the middle of the term structure.

VIX from the SPX strip:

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

VIX options and futures:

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

![VIX term structure and smiles](docs/vix_term.png)

### The joint SPX/VIX calibration problem

A VIX option expiring at T pays on VIX_T^2 = (1/D) int_T^{T+D} xi_T(u) du with D = 30
days, so pricing it under a model needs the law of the forward variance curve at T, not a
path simulation. `vixmodel.py` gets that law exactly for each model family here.

- Heston: E_T[v_u] is affine in v_T, so VIX_T^2 = theta + (v_T - theta)(1 - e^{-kappa D})/(kappa D),
  and v_T is a scaled noncentral chi-square. The law uses 4,000 equal-probability bins with
  each node at the bin's conditional mean, from the identity
  E[X; X <= x] = k F_{k+2}(x) + lambda F_{k+4}(x). That keeps E[VIX^2] exact. Futures and
  calls match direct integration against the density to 2e-6.
- Bergomi with any kernel K (one or two exponential factors, rough, path-dependent):
  log xi_T(u) - log xi_0(u) = int_0^T K(u - s) dW_s minus half its variance, a Gaussian
  process in u. On 16 Gauss-Legendre nodes per piece of the window (split where the
  stepped forward variance curve jumps) its covariance comes from one vector quadrature.
  Exponential kernels give rank one or two, which gets a tensor Gauss-Hermite rule. The
  rough kernel is full rank and gets scrambled Sobol with antithetics. Covariances match
  the exponential closed forms to 1e-10 and the rough diagonal eta^2((a+T)^{2H} - a^{2H})
  to 1e-8, and the one-factor law matches an exact OU sample within Monte Carlo error.
- Quintic OU: vol is sqrt(xi_0(t)) p(X_t) / sqrt(E p(X_t)^2) with
  p(x) = a0 + a1 x + a3 x^3 + a5 x^5 and X an OU process with mean reversion
  (1/2 - H)/eps and vol eps^{H - 1/2}. Conditional on X_T, X_u is Gaussian, so VIX_T^2 is a
  degree 10 polynomial in X_T. Eight Gauss-Hermite nodes do the inner expectation exactly
  and 400 do the outer one. A test checks it against the paper's binomial expansion to 1e-10.

Every law reproduces E[VIX_T^2] = (1/D) int xi_0 to 1e-10 (1e-3 for rough Bergomi under
QMC), and Heston's VIX smile slopes down, as it should for a square-root process.

On the 6 November 2026 close, Heston, rough Bergomi and two-factor Bergomi were calibrated
to SPX alone (monthlies at 14, 42, 70 and 105 days, inside 5 to 95 delta, forward variance
from the monthly SPX strip), and the quintic OU to both markets: the same four SPX slices,
the VIX smiles for 18 November, 16 December and 20 January between 0.8 and 2.5 times the
forward, and the VIX futures. Its free parameters are rho, H, a0, a3 and a5 (a1 = 1, eps =
1/52), plus a multiplicative factor on each forward variance knot under the VIX windows.
SPX goes through the paper's turbocharged Monte Carlo: exact OU steps jointly drawn with
the Brownian increment, then the mixed estimator conditional on W.

| | Heston | rough Bergomi | two-factor Bergomi | quintic OU, joint |
|---|---|---|---|---|
| SPX vol RMSE, 14 / 42 / 70 / 105 days | 0.75 / 0.39 / 0.21 / 0.29 | 1.15 / 0.49 / 0.37 / 0.42 | 0.97 / 0.40 / 0.33 / 0.29 | 2.77 / 2.72 / 2.69 / 2.73 |
| VIX future 18 Nov (market 23.76) | 21.02 | 23.12 | 23.08 | 23.47 |
| VIX future 16 Dec (market 22.16) | 19.56 | 19.57 | 20.55 | 22.73 |
| VIX future 20 Jan (market 22.05) | 19.20 | 17.94 | 19.88 | 21.68 |
| VIX smile RMSE, three expiries | 91 / 44 / 22 | 60 / 71 / 67 | 55 / 45 / 36 | 8.1 / 3.9 / 4.8 |

All RMSEs are in vol points. The three SPX-only models fit SPX to within half a point past
two weeks and miss the VIX market the way Guyon describes. Their VIX at-the-money vol is far
too high (rough Bergomi prices the December VIX smile at 193% to 198% across strikes
against 106% at the money in the market), so their VIX futures sit 0.6 to 4 points under the market for the
same E[VIX^2]. Rough Bergomi's VIX is close to lognormal and its smile has almost no slope.
Heston's slopes the wrong way. The quintic OU gets the upward VIX smile, its level and the
futures to within 0.6, but it pays on SPX: its at-the-money SPX vol sits about 3 points
under the market from 42 days on. Raising the forward variance would fix that and push
its VIX futures further above the market. The fitted model has rho = -0.815, H = 0.174,
a = (1.04, 1, 0, 0.88), with knot factors 1.12, 0.99, 1.16, 1.05. In an earlier setup
that also freed the knot past the last VIX window, three different starts (the two
parameter sets in the paper and a third) landed on the same minimum to three decimals. eps cannot be
freed alongside the a's: rescaling X by c and a_k by c^{-k} gives the same model, so only
the mean reversion (1/2 - H)/eps is identified, which is why the paper fixes eps. A test
checks that the two parameterizations give identical VIX laws and identical paths.

![SPX and VIX smiles under four models](docs/spx_vix_joint.png)

### Jumps and rough Heston on the short end

Every model here hands `fourier.cos` a characteristic function of X = ln(F_T / F). For the
Levy models (`levy.py`) that is exp(T (psi(u) - i u psi(-i))), where psi is the Levy
exponent and the second term is the martingale correction, so each model only writes psi:
Merton's normal jumps, Kou's double exponential, variance gamma and CGMY. Bates multiplies
the Heston characteristic function by the Merton jump factor. `fourier.cos_price` takes the
COS interval from the first, second and fourth cumulants, which it reads off the Taylor
coefficients of ln E[e^(zX)] on a small circle (a 64-point FFT), so no model needs its
cumulants written out.

The checks do not reuse the pricing path: Merton against its Poisson mixture of
Black-Scholes prices to 1e-10, Kou against 400,000 exact compound-Poisson paths, cumulants
against the closed forms, Bates against Heston with no jumps and Merton with frozen
variance, and CGMY (Y = 0.5, 1.5 and 1.98) and variance gamma (T = 0.1 and 1) against Fang
and Oosterlee's reference prices to 1e-8. Variance gamma at T = 0.1 needed the default
L = 12; at their L = 10 the truncated tail costs 7.6e-8.

**Rough Heston.** El Euch and Rosenbaum show that the rough Heston characteristic function
is exp(lam theta I^1 h + v0 I^(1-alpha) h), where alpha = H + 1/2 and h solves the
fractional Riccati equation D^alpha h = -(u^2 + iu)/2 + (i u rho nu - lam) h + nu^2 h^2 / 2.
Since h = I^alpha F(h), the second term is just the ordinary integral of F(h), so both
pieces are trapezoid sums over the grid the solver already has. The usual solver is the
fractional Adams predictor-corrector of Diethelm, Ford and Freed. Its explicit predictor
is unstable at the frequencies COS needs: the linearized equation has a rate of order
nu |u| sqrt(1 - rho^2) and the step enters as dt^alpha, which shrinks slowly when alpha is
0.6. With 200 steps on T = 1 it returns NaN from u = 150 on, and below that it adds 1e-3
of noise to an out-of-the-money call (Boyarchenko and Levendorskii make the same point
about Adams in their 2024 paper). The version here keeps the Adams weights but makes the
corrector implicit. The equation for h_{k+1} is then a quadratic, solved in closed form
with the root that stays continuous with h_k, and it is stable at any u.

The checks: at H = 1/2 the scheme is the trapezoid rule and reproduces Heston with errors
2.8e-5, 6.9e-6 and 1.7e-6 at 100, 200 and 400 steps (order two exactly). E[int V dt],
read off the first cumulant, matches theta T + (v0 - theta) T E_(alpha,2)(-lam T^alpha)
with E the Mittag-Leffler function. The short-maturity ATM skew matches the leading-order
formula rho nu / (2 sqrt v0) T^(H - 1/2) / Gamma(H + 5/2): the ratio of the two is 0.946,
0.973, 0.988 and 0.994 at T = 1e-3, 1e-4, 1e-5 and 1e-6, so the skew blows up like
T^(-0.4) where Heston's stays flat at rho xi / (4 sqrt v0). One price takes 63 ms with 512
COS terms and 200 time steps.

**Lifted Heston.** Abi Jaber's lift writes the kernel t^(alpha-1) / Gamma(alpha) as a sum
of n exponentials, with weights c_i and speeds x_i from a geometric partition of its
Laplace measure, and gets an n-factor Markov model. Its Riccati system
psi_i' = -x_i psi_i + F(sum c_j psi_j) is stiff (x_i reaches 137 at n = 20), so it is
stepped with the exponential integrator ETD2RK, which is exact on the linear part. One
factor at speed zero is Heston, and a test checks that to 1.7e-5 with 800 steps. The
lift has a simulator, the implicit Euler scheme from the paper, and its prices converge to
the Fourier ones as the step shrinks. With v0 = theta = 0.02, lam = 0.3, nu = 0.3,
rho = -0.7 and H = 0.1, the largest vol gap to the Adams solution between 1.5 ATM standard
deviations below the forward and 1 above, in vol points:

| expiry | n = 10 | n = 20 | n = 40 | n = 160 |
|---|---:|---:|---:|---:|
| 1 month | 1.04 | 0.55 | 0.30 | 0.11 |
| 6 months | 0.62 | 0.35 | 0.21 | 0.09 |
| 2 years | 0.65 | 0.38 | 0.23 | 0.11 |

With the paper's partition (r_n = 1 + 10 n^(-0.9)) the 20-factor kernel is only 85% to
93% of the true one between 0.01 and 1 year, and the error falls slowly with n.

**Fit to the SPY short end.** `examples/spy_jumps.py` fits Heston, Bates, Kou and rough
Heston to eight expiries from 9 to 104 days (6 November close), with the same
spread-weighted vol errors between 5 and 95 delta as the other calibrations:

| days | quotes | Heston | Bates | Kou | rough Heston |
|---:|---:|---:|---:|---:|---:|
| 9 | 74 | 0.89 | 0.62 | 3.41 | 0.79 |
| 13 | 86 | 0.95 | 0.79 | 3.44 | 0.93 |
| 20 | 66 | 0.54 | 0.27 | 1.16 | 0.50 |
| 27 | 76 | 0.45 | 0.11 | 0.87 | 0.43 |
| 34 | 85 | 0.44 | 0.31 | 1.02 | 0.34 |
| 47 | 75 | 0.31 | 0.22 | 1.76 | 0.25 |
| 69 | 50 | 0.31 | 0.14 | 2.35 | 0.34 |
| 104 | 58 | 0.40 | 0.39 | 3.13 | 0.29 |

Bates wins on every expiry but the last. Its jumps are rare and large: 0.21 a year with a
mean log jump of -0.26 and a standard deviation of 0.27, on top of a Heston part with
v0 = 0.056, kappa = 20 (at its bound) and rho = -0.78. A start at half a jump a year
found a worse minimum with 20 tiny jumps a year, so the example runs three starts and keeps
the cheapest. Kou, with a constant diffusion vol, has nothing to carry the ATM term
structure and puts all its jumps on the downside (p = 6e-11). Rough Heston chose H = 0.32,
lam = 3.6 and nu = 1.19 and barely beats Heston: with a flat theta it spends its
parameters on the ATM level term structure instead of the skew.

The ATM skew (minus the slope of a quadratic fit between 25 and 75 delta) says the same.
The market's goes from 1.54 at 9 days to 0.52 at 160, a log-log slope of -0.40. Heston
and rough Heston start at 1.84 and 1.92, about 0.3 too steep through 20 days, and Bates
starts at 1.535. The 104 day smile shows what none of them does: more than about 30%
under the forward the market's put wing keeps rising in a straight line, and Heston,
Bates and rough Heston end 6 to 7 vol points under it at the last quote.

![jumps and rough Heston on SPY](docs/spy_jumps.png)

### Few-factor lifts: an L2-optimal kernel

The geometric partition above needs 160 factors to get within 0.1 vol points of rough
Heston. Bayer and Breneis (2023) choose the nodes instead: pick weights c_i and speeds x_i
to minimize the L2 distance between t^(H-1/2) / Gamma(H+1/2) and sum c_i e^(-x_i t) on
[0, T]. That distance has a closed form. The kernel's own squared norm is
T^(2H) / (2H Gamma(H+1/2)^2), its inner product with e^(-x t) is
x^(-H-1/2) P(H+1/2, x T) with P the regularized lower incomplete gamma function, and two
exponentials give (1 - e^(-(x_i+x_j) T)) / (x_i + x_j). `rough_heston.kernel_error` is
that formula (a test checks it against adaptive quadrature to 1e-9), and
`rough_heston.kernel_fit` minimizes it over log c and log x with BFGS. It grows the set
one node at a time: the n-node start is the (n-1)-node optimum with the new node tried in
every gap, below the smallest speed and above the largest, plus the old nodes re-spread
over n points. A plain warm start that only appended a faster node stalled at 8 and 10
nodes; with every slot tried the error falls at each step, and at three nodes the result
matches the best of 30 random starts.

The relative error depends only on n and H, since rescaling t rescales every speed. For
H = 0.1 (`examples/lift_kernel.py`):

| n | L2-optimal | partition | optimal speeds |
|---:|---:|---:|---|
| 1 | 0.552 | 0.790 | 1.08 |
| 2 | 0.374 | 0.688 | 0.81, 180 |
| 3 | 0.269 | 0.626 | 0.67, 57, 9.5e3 |
| 4 | 0.201 | 0.584 | 0.58, 30, 1.8e3, 3.0e5 |
| 6 | 0.120 | 0.530 | 0.46 to 1.1e8 |
| 8 | 0.076 | 0.497 | 0.40 to 1.8e10 |

The log error is close to linear in sqrt(n), with slope -1.10 between n = 1 and 10, the
exp(-c sqrt(n)) shape of the bound in the paper. The optimal speeds spread over ten decades: they spend nodes on the
singularity at zero, where the L2 norm puts its weight. The ETD2RK Riccati step is exact
on the linear part, so a speed of 1e10 costs nothing.

Prices tell the same story more strongly. With the kernel fitted once on [0, 2y] and the
parameters of the lifted Heston table above, the largest vol gap to the Adams solution
between 1.5 ATM standard deviations below the forward and 1 above, in vol points:

| kernel | n | 1 month | 6 months | 2 years |
|---|---:|---:|---:|---:|
| L2-optimal | 1 | 1.864 | 0.248 | 0.066 |
| L2-optimal | 2 | 0.689 | 0.157 | 0.044 |
| L2-optimal | 3 | 0.126 | 0.131 | 0.030 |
| L2-optimal | 4 | 0.055 | 0.113 | 0.021 |
| L2-optimal | 8 | 0.024 | 0.021 | 0.007 |
| partition | 20 | 0.554 | 0.364 | 0.392 |
| partition | 160 | 0.116 | 0.093 | 0.114 |

Four fitted factors beat 160 partition factors at every expiry. At one month the gap stops
falling near 0.02 from six factors on, which is the size of the time-stepping error of
the two solvers rather than the kernel.

![L2-optimal lift](docs/lift_kernel.png)

### L1 or L2: which kernel error the lift should minimise

The L2 fit above is a natural first choice, but Bayer and Breneis (2023, Weak Markovian
approximations of rough Heston) prove that for rough Heston the weak error of the lift is
bounded by the L1 error of the kernel, int_0^T |K(t) - sum c_i exp(-x_i t)| dt, and that
nodes chosen for L1 converge much faster. `rough_heston.kernel_l1` computes that error
exactly: it finds the sign changes of K minus the exponential sum by bisection on a
log-spaced grid, then sums the absolute increments of the closed-form antiderivative
t^alpha / Gamma(alpha + 1) - sum c_i (1 - exp(-x_i t)) / x_i between them. Moving a node
moves the crossings, but the integrand is zero there, so the gradient only needs the signs
of the pieces and is exact too. `kernel_fit(H, n, T, "l1")` runs BFGS on that value and
gradient in log coordinates, growing one node at a time from the n - 1 solution with
the same multistart as the L2 fit. The L1 problem is scale free (the fit on [0, T] is the
fit on [0, 1] with c scaled by T^(H - 1/2) and x by 1/T), so the fit runs on the unit
interval. Ten nodes take 7.5 s. The tests check the error against adaptive quadrature to
1e-9, the gradient against differences, and the 3-node fit against 8 random starts.

On the setup of their Table 3 (H = 0.1, v0 = 0.02, lam = 0.3, nu = 0.3, rho = -0.7,
T = 0.01, 301 log-strikes in [-1, 0.5] sqrt(T), nodes fitted on [0, T]) the largest
relative vol error against the Adams solution at 2000 steps (2.5e-6 relative from the
1000-step one) reproduces their numbers (`examples/lift_norms.py`, a few minutes, prints
every table in this section and draws the chart):

| n | L1, here | L1, paper | L2, here | L2, paper |
|---|---|---|---|---|
| 1 | 7.308% | 7.348% | 0.894% | 0.894% |
| 2 | 2.035 | 2.050 | 0.647 | 0.650 |
| 3 | 0.732 | 0.738 | 0.552 | 0.553 |
| 4 | 0.304 | 0.306 | 0.427 | 0.427 |
| 6 | 0.068 | 0.069 | 0.236 | 0.236 |
| 8 | 0.019 | 0.019 | 0.128 | 0.128 |
| 10 | 0.006 | 0.004 | 0.070 | 0.070 |

The L2 column agrees to the third digit and L1 to 1% up to six nodes. At 7, 9 and 10
nodes our L1 fit is a little worse than theirs; they find the nodes with a different
algorithm and the L1 landscape has several local minima there. With one to three nodes
the L2 fit is better, from four on L1 wins and keeps a convergence rate the L2 fit lacks.
Over a whole surface (25 expiries from 0.04 to 1 year, nodes fitted on [0, 1]) the
crossover moves to six nodes: 2.04% against 1.63% at four, 0.44% against 0.63% at six,
0.12% against 0.29% at eight.

The argument is specific to affine models, where the characteristic function solves a
Riccati equation that is linear in the kernel. Rough Bergomi is not affine: its variance
is exp(eta Y - eta^2 Var(Y) / 2) with Y a Gaussian Volterra process, so its law depends
on int K^2, which is the L2 error. To see whether that matters, the same experiment runs
on rough Bergomi (Bayer, Friz and Gatheral's xi = 0.235^2, eta = 1.9, H = 0.07,
rho = -0.9) with daily monitored barriers at three months. The reference simulates
(Y, W) on the 63 dates exactly by a Cholesky factor of their joint covariance; the lifts
use `rlsv.lifted`, which steps the n OU factors exactly too. Both use the same Euler step
for the log price, so the only difference is the kernel. One million paths each:

| lift minus exact, bp of spot (gap / se) | down-and-out put 85 | up-and-out call 110 |
|---|---|---|
| L1, 2 factors | -13.5 (-36) | -0.5 (-1) |
| L1, 4 factors | -13.0 (-35) | 8.4 (21) |
| L1, 8 factors | -7.6 (-20) | 5.1 (13) |
| L2, 2 factors | -9.6 (-25) | 8.8 (22) |
| L2, 4 factors | -3.1 (-8) | 2.0 (5) |
| L2, 8 factors | -0.6 (-1.7) | 0.5 (1.3) |

Here the order flips: eight L1 factors are still 20 standard errors off on the
down-and-out put, while eight L2 factors are within two. The L1 nodes buy their accuracy
near t = 0 with very fast factors (up to 1.9 x 10^5 per year at eight nodes), and fit K in
L1 rather than K^2: at eight nodes the lifted Var(Y_T) is 15.9% short of T^(2H), against
2.0% for the L2 fit. So the right norm follows the model: L1 for rough Heston, L2 for
rough Bergomi.

![L1 and L2 lifts](docs/lift_norms.png)

The lifted Monte Carlo in `LiftedHeston.simulate` used an implicit Euler step for the
factors, which damps the fast ones: a factor with x dt = a keeps 2 / (a + 2) of its
stationary variance, so 1/26 at a = 50. With `scheme="exact"` it steps the factors as OU
processes given the variance at the start of the step, drawing the factor increments and
the Brownian increment together from their joint Gaussian law (covariance (1 - exp(-(x_i +
x_j) dt)) / (x_i + x_j), and (1 - exp(-x_i dt)) / x_i with dW). With a low vol of vol (nu
= 0.05, where the variance floor rarely binds) and six L1 nodes, 12 steps a year price
calls within 0.5 standard errors of the Fourier value with 400k paths, where the implicit
step is 4.6 standard errors rich. With the Table 3 parameters at one year both schemes are
4 to 60 standard errors rich (more for higher strikes), and the cause is the floor at
zero: at 200 steps the lifted variance is negative on 41% of path-steps, and max(V, 0)
averages 16% above theta. A positivity-preserving weak scheme (Bayer and Breneis, 2024) is
the fix for that, not a smaller step; it is the next section.

### A weak scheme for the lift, and nodes that suit it

`LiftedHeston.simulate(..., scheme="weak")` is the scheme of Bayer and Breneis (2024,
Efficient option pricing in the rough Heston model using weak simulation schemes). Write
the factors as Z with V = v0 + c.Z, so dZ_i = (-x_i Z_i + lam (theta - V)) dt +
nu sqrt(V) dW, the same Brownian increment for every factor. The generator splits in two.
The drift part is linear, dZ = (A Z + b) dt with A = -diag(x) - lam 1 c^T, and is solved
exactly: `drift_flow(h)` takes the matrix exponential of the bordered matrix [[A, b], [0, 0]],
which needs no inverse of A and works when a node is zero. The noise part moves every factor
by the same amount, so V alone follows dV = nu (sum c) sqrt(V) dW, a squared Bessel process
of dimension zero. Its step is the three-point law of Lileika and Mackevicius:
with z = nu^2 (sum c)^2 h and A = (6 + sqrt 3) / 4, the nodes are V + A z -+ sqrt((3V +
A^2 z) z) and V + (A - 3/4) z, and the weights solve the moment equations. The nodes are
never negative, so V stays at or above zero without any floor. The vol step is half a
drift flow, a three-point draw, and another half drift flow. The log price uses
int sqrt(V) dW = (dZ_j + x_j int Z_j - lam theta h + lam int V) / nu for the slowest
factor j, trapezoid integrals, and a Black-Scholes step for the part orthogonal to W, done
before or after the vol step with probability one half each.

The tests check the three-point law against the moments of the zero-dimension squared
Bessel process (exact to the fourth, the fifth off by O(z^3)), the drift flow against
`solve_ivp`, and the one-factor lift with x = 0 against Heston Fourier prices with the
Feller condition violated (8 steps a year, 400k paths, within 3 se, and the mean of V_T
exact). The paper's Table 2 setup (lam = nu = 0.3, theta lam = V0 = 0.02, rho = -0.7,
H = 0.1, T = 1, 16 log-strikes in [-0.1, 0.05], their BL2 nodes) reproduces almost to the
digit. The errors here are against the lift's own Fourier price; the paper's include the
lift's own error of about 0.01%, which is why its smallest entries sit a little higher:

| M | weak N=2 | paper | weak N=3 | paper | Euler N=2 | paper |
|---|---|---|---|---|---|---|
| 1 | 25.02% | 25.10% | 32.32% | 32.36% | 17.88% | 17.95% |
| 4 | 7.25 | 7.16 | 16.53 | 16.58 | 17.35 | 13.92 |
| 8 | 2.66 | 2.40 | 8.85 | 8.81 | 14.51 | 12.14 |
| 16 | 0.68 | 0.67 | 3.53 | 3.54 | 11.00 | 9.67 |
| 32 | 0.19 | 0.18 | 0.96 | 1.07 | 7.39 | 6.77 |
| 64 | 0.03 | 0.05 | 0.35 | 0.28 | 4.50 | 4.16 |

Our Euler column is the implicit factor step from before, not quite the paper's
fully drift-implicit one, so it agrees only roughly. With two factors the weak scheme is under 1% somewhere between 8 and 16 steps a year,
where Euler is still at 2.4% after 128, and the weak scheme never produces a negative
variance. The three-factor nodes converge more slowly because the fastest one
(46.8 a year) is stiffer.

That last point decides which lift to simulate. With six L1 nodes fitted on three months the
fastest factor runs at 18,000 a year, and a daily step then gives the three-point draw
z = 1.4 against V = 0.02: nearly all the noise lands in one step and the drift flow has
to undo it. ATM put bias against each lift's own Fourier price, one million paths
(`examples/rough_heston_weak.py` prints every table here and draws the chart):

| L1 factors | fastest node | 1 step a day | 4 | 16 | 64 |
|---|---|---|---|---|---|
| 2 | 61 | -0.90 bp (-1.6 se) | -0.80 (-1.5) | -0.59 (-1.1) | 0.00 (0.0) |
| 3 | 344 | -0.95 (-1.7) | -0.78 (-1.4) | -0.88 (-1.6) | -0.32 (-0.6) |
| 4 | 1494 | -2.84 (-5.2) | -0.87 (-1.6) | -1.00 (-1.8) | 0.00 (0.0) |
| 6 | 18061 | -9.13 (-16.8) | -2.91 (-5.3) | -0.93 (-1.7) | -0.47 (-0.9) |

(Every column uses the same seed, so the noise is correlated along a row.) The same holds
for daily monitored barriers at three months, 2M paths for the weak scheme:

| bp of spot (se) | put 95 | down-and-out put 100/85 | up-and-out call 100/110 |
|---|---|---|---|
| weak, 3 factors, 1 step a day | 127.95 (0.29) | 124.47 (0.19) | 216.86 (0.18) |
| weak, 3 factors, 32 a day | 128.79 (0.29) | 124.67 (0.19) | 217.85 (0.18) |
| weak, 6 factors, 1 a day | 117.97 (0.29) | 129.13 (0.18) | 199.38 (0.18) |
| weak, 6 factors, 32 a day | 128.62 (0.29) | 124.34 (0.19) | 217.70 (0.18) |
| Euler, 6 factors, 16 a day | 132.24 (0.42) | 125.39 (0.26) | 219.99 (0.26) |

Fourier gives 128.36 and 128.40 bp for the put on the two lifts. The three-factor lift is
done at one step a day; the six-factor lift needs 16 or more, and Euler on it is still 4 bp
rich on the put at 16 a day because of its floor. Converged, the two lifts agree on the
barriers to 0.3 bp, so this is a rough Heston barrier price, and the first one this repo
could produce: the earlier Euler and exact-OU steps both broke on the variance floor.

![weak scheme](docs/rough_heston_weak.png)

Bayer and Breneis pick nodes for simulation with a penalised L2 fit (their BL2) that keeps
the fast nodes slow. I did not reproduce that fit. The simpler version of the same idea
is `kernel_fit(..., x_max=cap)`, the L1 or L2 fit with the nodes bounded by L-BFGS-B. A
cap tight enough to bind costs kernel error and pulls the other nodes down with it; at 200
a year, six nodes collapse onto four distinct ones, three of them at the cap. Against the rough model itself
(Adams at 4000 steps, T = 0.25, 11 strikes from 0.86 to 1.11, 4M paths,
`examples/lift_caps.py`, with the C++ backend):

| L1 factors | cap | fastest | L1 error | lift alone | weak, 1 step a day | 4 a day |
|---|---|---|---|---|---|---|
| 3 | none | 344 | 0.024 | 0.55% | 0.93% | 0.57% |
| 3 | 200 | 200 | 0.026 | 0.78 | 0.92 | 0.77 |
| 4 | none | 1494 | 0.011 | 0.23 | 2.15 | 0.37 |
| 4 | 500 | 500 | 0.015 | 0.46 | 1.04 | 0.49 |
| 6 | none | 18061 | 0.003 | 0.05 | 5.18 | 1.27 |
| 6 | 2000 | 2000 | 0.006 | 0.20 | 2.15 | 0.36 |
| 6 | 500 | 500 | 0.014 | 0.47 | 1.03 | 0.50 |

The cap does what it should for the six-factor lift (5.2% down to 1.0% at a step a day),
but at one step a day nothing gets below about 0.9%, whichever nodes are used. That floor
is the scheme's own error in the slow part of the model, not the kernel. At four steps a
day the best choices are four free nodes or six capped at 2000 (0.37% and 0.36%), so the
cap buys an extra two factors' worth of kernel accuracy at the same step.

`LiftedHeston.monitored(T, n_steps, n_paths, every, backend="cpp")` returns the terminal
log price, the running minimum and maximum over every `every`-th step, and V_T. The C++
version (`vl::lifted_weak`, one path at a time in chunks of 4096 with a Xoshiro stream per
chunk) gives the same numbers on any thread count. For 200k paths over 252 steps with
six factors it takes 2.9 s on one thread and 0.31 s on 16, against 8.7 s for the numpy
path.

### The lift as a pricer inside the SPY fit

`LiftedHestonXi` is the lift on a forward variance curve: since the lifted h is also the
kernel convolved with F(h), the same identity as for `RoughHestonXi` gives
ln E[e^(iuX_T)] = int_0^T (F(h) + lam h)(T - s) xi(s) ds, so it reuses the lift's
exponential Runge-Kutta Riccati step and the cumulative integral read off at the curve's
knots. With a flat curve it matches `LiftedHeston` to 3e-6 at 200 steps (the two integrate
different but equivalent forms), and with six L1 nodes it is within 1e-4 vol of the Adams
solution on a stepped curve.

A calibration changes H at every step, and refitting the nodes each time would cost more
than the pricing. `kernel_table(n, norm)` fits the unit-interval nodes once on 40 values
of H in [0.01, 0.4] and interpolates log c and log x with a cubic spline. The nodes move
smoothly in H on that range (past 0.43 the slowest node runs to zero speed and the fit
degenerates, which is why H is capped at 0.4), and the interpolated kernels are within
1e-10 of the L1 optimum between grid points. `rough_pade.calibrate(..., lift=n)` then
fits (lam, nu, rho, H) and the exponential xi curve with the lift in place of the rational
approximation; on synthetic smiles from a 3-factor lift it recovers all seven parameters
to 2e-3.

On the cached 18 Nov SPY snapshot (the 17 Nov close), 8 expiries from 10 to 101 days
(`examples/spy_rough_lift.py`, about three minutes):

| pricer | fit (s) | ms per cf | lam | nu | H | vol RMSE | rough model at the lift's parameters |
|---|---|---|---|---|---|---|---|
| Pade | 11.9 | 4.4 | 2.52 | 0.922 | 0.280 | 0.55 | |
| lift 2, L1 | 26.8 | 5.6 | 1.92 | 0.793 | 0.221 | 0.56 | 0.61 RMSE, 0.87 pts worst gap |
| lift 3, L1 | 16.2 | 5.4 | 2.28 | 0.872 | 0.261 | 0.55 | 0.56, 0.21 |
| lift 3, L2 | 39.1 | 5.4 | 0.393 | 0.431 | 0.060 | 0.57 | 0.71, 0.97 |
| lift 4, L1 | 20.7 | 7.5 | 2.47 | 0.910 | 0.275 | 0.55 | 0.55, 0.07 |

Every lift fits the smiles about as well as the rough model, so the fit error alone says
nothing about the kernel. The last column does: reprice the rough model at the lift's
parameters and see how far it lands from the lift. With L1 nodes the parameters walk
toward the Pade fit as factors are added, and at four factors the two models agree to 0.07
vol points. The 3-factor L2 lift absorbs its kernel error into the parameters instead
(H = 0.06, lam = 0.39), and the rough model at those parameters misses by a vol point. The
lift is not faster than the rational form here (100 Riccati steps against 24 quadrature
nodes); what it adds is a Markov model with the calibrated parameters that can be
simulated, which the rational approximation does not give.

### Rough Heston on a forward variance curve

With a flat theta, rough Heston has to spend v0, lam and theta on the ATM term structure,
and on SPY that is most of what it fits. El Euch and Rosenbaum (2018, Perfect hedging in
rough Heston models) let theta depend on time and write the characteristic function in
terms of the forward variance curve xi(t) = E[V_t] instead:

ln E[e^(iuX_T)] = int_0^T chi(u, T - s) xi(s) ds,
chi(u, r) = -(u^2 + iu)/2 + i u rho nu h(u, r) + nu^2 h(u, r)^2 / 2,

with h the same fractional Riccati solution as before. Since D^alpha h = F(h) and
F(h) = chi - lam h, chi is just f + lam h on the solver's grid, so the new model reuses
the Adams solver unchanged. Linearizing at u = 0 gives chi = -iu/2 exactly, so the first
cumulant is -int xi / 2 for any lam, and the model reprices any variance swap curve by
construction. `RoughHestonXi` takes a piecewise flat `varswap.ForwardVariance`; it
integrates chi cumulatively by trapezoids and reads the integral off at the curve's knots,
so the jumps in xi cost no accuracy.

Checks: with xi set to the flat-theta model's own mean curve, the two agree to 8e-6 at 800
steps, with errors falling by a factor of about 3 per halving of the step (the order
1 + alpha the h ~ r^alpha behavior near zero allows). At H = 1/2 with lam = 0 and a flat
curve it is Heston without mean reversion, with order-two convergence. The first cumulant
equals int xi to 1e-9 at maturities inside and past the last knot, and a fit to synthetic
smiles recovers nu, rho and H to 2e-3 and the curve to 1e-4.

`rough_heston.calibrate_xi` fits (lam, nu, rho, H) together with one xi level per expiry,
started from the ATM total variances, and with `jumps` adds an independent Merton jump
part (`levy.Jumps`) started from the jump-free fit. `examples/spy_rough_xi.py` runs it on
the same eight SPY expiries as above (6 November close), next to Bates, flat-theta rough
Heston and rough Heston on the variance swap curve read off the eSSVI surface:

| days | quotes | Bates | rough, flat theta | rough, strip xi | rough xi | rough xi + jumps |
|---:|---:|---:|---:|---:|---:|---:|
| 9 | 74 | 0.62 | 0.79 | 1.93 | 0.68 | 0.25 |
| 13 | 86 | 0.79 | 0.93 | 2.34 | 0.54 | 0.39 |
| 20 | 66 | 0.27 | 0.50 | 1.43 | 0.46 | 0.15 |
| 27 | 76 | 0.11 | 0.43 | 0.96 | 0.39 | 0.05 |
| 34 | 85 | 0.31 | 0.34 | 0.81 | 0.32 | 0.08 |
| 47 | 75 | 0.22 | 0.25 | 0.64 | 0.24 | 0.12 |
| 69 | 50 | 0.14 | 0.34 | 1.65 | 0.34 | 0.07 |
| 104 | 58 | 0.39 | 0.29 | 0.60 | 0.30 | 0.10 |

Rough Heston on a fitted curve with Merton jumps beats Bates on all eight expiries, by a
factor of two to five past 20 days. Its parameters: H = 0.34, nu = 1.0, rho = -0.82,
lam = 13.7, and 0.21 jumps a year with a mean log size of -0.27 and a standard deviation
of 0.30, almost exactly Bates' jumps (0.21, -0.26, 0.27). Without jumps rough Heston on a
fitted curve takes H = 0.27 and clearly beats the flat-theta version only at 9 and 13
days, then ties it: the free curve fixes the ATM level, but a diffusion still cannot make
the 9 day put wing, which the bottom left panel shows near 68% vol at ln(K/F) = -0.25.

The model-free curve is the surprise. The variance swap strip is the log contract, so it
includes all the variance in the far wings; interval by interval it runs 2 to 13 vol
points above the ATM curve and is bumpy (36% between 9 and 13 days, 18% between 13 and 20), because each expiry's wing
extrapolation moves it. A diffusion on that curve has to produce the ATM level with too
much variance, so the fit pushes H to its bound of 0.01 and is the worst model in the
table. The fitted curves sit between ATM and the strip. The jump model's curve plus its
jump variance 2 lam_J (e^(mu + delta^2/2) - 1 - mu) comes within 1.3 vol points of the
strip on every interval past 20 days except 47 to 69, where the strip jumps to 27%.

The ATM skew term structure (25 to 75 delta quadratic fit) separates the models at the
front: the market has 1.54 at 9 days and 0.64 at 104. Bates gives 1.535 and 0.630, rough
Heston with jumps 1.676 and 0.630, and both rough Heston fits without jumps start at 1.92
to 1.96. Rough volatility alone overshoots the front of the skew here; the jumps carry it.

![rough Heston on a forward variance curve](docs/spy_rough_xi.png)

`examples/spy_rough_dates.py` repeats the fit on the seven SPY sessions cached between
19 October and 6 November, with the same eight target expiries. Mean spread-weighted
RMSE over the expiries, in vol points:

| quotes (UTC) | Bates | rough xi | rough xi + jumps |
|---|---:|---:|---:|
| 2026-10-19 20:37 | 0.26 | 0.38 | 0.14 |
| 2026-10-21 03:56 | 0.25 | 0.38 | 0.14 |
| 2026-10-23 02:06 | 0.23 | 0.36 | 0.09 |
| 2026-10-23 20:00 | 0.26 | 0.40 | 0.16 |
| 2026-10-27 19:08 | 0.26 | 0.36 | 0.15 |
| 2026-10-29 01:31 | 0.28 | 0.40 | 0.16 |
| 2026-11-07 13:42 | 0.36 | 0.41 | 0.15 |

The ranking holds on every session: rough Heston with jumps first, Bates second, and rough
Heston without jumps last. The fit quality is stable, the parameters are not. With jumps,
H ranges from 0.14 to 0.47 and lam from 0.2 to 13.7, on two sessions the mean log jump
sits at its bound of -0.6 with only 0.04 jumps a year (the fit wants a rare crash it can
barely see in strikes down to 5 delta), and on 21 October the jump size spread is at its
floor of 0.01. Without jumps H ranges from 0.24
to 0.47. The surface pins down the combination of roughness, mean reversion and jumps
much better than any one of them.

### Rough Heston by rational approximation

The Adams scheme costs O(n^2) per characteristic function and was most of the 30 seconds
the SPY calibration above takes. Gatheral and Radoicic (2019, extended to lam > 0 in 2023)
approximate the solution h(t; a) of the fractional Riccati equation

    D^alpha h = -a(a + i)/2 + (i rho nu a - lam) h + nu^2 h^2 / 2

by a rational function of y = nu t^alpha that matches both of its expansions. For small t,
h = sum_k b_k t^(k alpha) with b_1 = -a(a + i) / (2 Gamma(1 + alpha)) and

    b_k = Gamma(1 + (k-1) alpha) / Gamma(1 + k alpha) * (-lam~ nu b_(k-1) + nu^2/2 sum_(i+j=k-1) b_i b_j),

lam~ = lam/nu - i rho a. For large t, h tends to the stable root r_- / nu of the right-hand
side, r_-+ = lam~ -+ A with A = sqrt(a(a + i) + lam~^2), and the corrections go in powers
of t^(-alpha):

    g_k = -1/(A nu) * (Gamma(1 - (k-1) alpha) / Gamma(1 - k alpha) g_(k-1) - nu^2/2 sum_(i+j=k) g_i g_j).

Writing h = P(y)/Q(y) with deg P = deg Q = n and Q(0) = 1 leaves 2n unknowns, and matching
coefficients of both series gives a 2n x 2n linear system per a (`rough_pade.pade`, batched
over all a with one `np.linalg.solve`). The Gamma ratio is `scipy.special.poch`, which stays
finite where 1 - k alpha hits a pole of Gamma, so H = 1/2 needs no special case. The
characteristic function is then exp of the integral of xi(T - t) (D^alpha h + lam h) over
[0, T] by Gauss-Legendre, with t = t_1 s^3 on the first segment to absorb the t^alpha cusp,
one segment per knot of a step curve, and D^alpha h read off the Riccati right-hand side.

Two things came up that the papers do not dwell on. The coefficients grow like powers of
|a|, so for the u ~ 1000 that COS reaches on a 9-day option the linear system is singular in
double precision. Rescaling y by c = |g_0 / b_1| (where the short and long expansions
cross) and dividing everything by |g_0| makes every coefficient O(1), and the solve is then
fine at any a. The second is accuracy. D^alpha h is a difference of large terms near the
stable root, so a 0.4% error in h turned into a 30% error in phi at u = 100 for an 11-day
expiry, and the diagonal approximants stopped improving after n = 4. The long-time series is
asymptotic (its coefficients grow like Gamma functions) while the short-time one converges,
so matching more short terms and only three long ones works much better:

| approximant | worst vol error, 7 to 120 days (points) | ms per cf, 256 points |
|---|---|---|
| (3,3), 3 long terms, Gatheral-Radoicic | 0.185 | 0.72 |
| (4,4), 4 long | 0.052 | 0.94 |
| (5,5), 5 long | 0.024 | 1.13 |
| (6,6), 3 long | 0.013 | 1.35 |
| (8,8), 3 long | 0.0052 | 2.09 |
| (10,10), 3 long (default) | 0.0003 | 3.07 |
| Adams, 100 steps | 0.0012 | 13.5 |
| Adams, 200 steps | 0.0003 | 26.3 |
| Adams, 800 steps | 0.00003 | 110.1 |

The errors are against Adams with 3,200 steps at the parameters fitted to SPY below (H =
0.32, nu = 1.21, lam = 3.7), which are rougher on the approximation than the papers' test
case because nu is large. At equal accuracy (0.0003 vol points) the rational form is 8.6
times faster. Over 40 random parameter sets with nu up to 2 and lam up to 8, (10,10) is never
worse than 0.0026 vol points, while (8,8) has outliers up to 0.076.

Checks in `tests/test_rough_pade.py`: at alpha = 1 the short series is the Taylor series of
Heston's D(t) to 1e-12 and the (10,10) prices match Heston's closed form to 2e-5 vol points
out to two years (the diagonal (4,4) is 0.09 off); on Gatheral and Radoicic's case (H = 0.05,
nu = 0.4, rho = -0.65, lam = 1, a = 3 - i/2) D^alpha h agrees with a 2,000-step Adams run to
9e-5 on t in [0.5, 8] (|D^alpha h| reaches 2.0 there), where (3,3) is off by 6e-3;
prices on a step curve match a 800-step Adams run within 0.003 vol points at 11 days, 2.4
months and 8.4 months; phi(-i) = 1 and the first cumulant is -W(T)/2 to 1e-9 on every
curve; and a 7-parameter calibration recovers its own parameters to 0.2%.

![rough Heston by rational approximation on SPY](docs/spy_rough_pade.png)

`examples/spy_rough_pade.py` refits the eight SPY expiries from 9 to 104 days (quotes of
2026-11-07) four ways. With one forward variance level per expiry the rational pricer
lands on the Adams fit (H = 0.27, nu = 1.0, rho = -0.76, same RMSE to two decimals) in 16
seconds instead of 30; the step curve evaluates the rational on every segment, so the cf is
4.8 ms there against 3.1 ms on one segment, and the speedup is smaller than the table
suggests. Replacing the twelve parameters with the exponential curve
xi(t) = xi_inf + (xi_0 - xi_inf) e^(-kappa t) takes 6.8 seconds and gives 0.54 vol points RMSE
against 0.43. All of the difference is the 9 and 13 day expiries: the step fit puts a
27% forward vol between them, a spike no smooth curve can follow.
Beyond 20 days the two fits are within 0.05 points. Baschetti, Bormetti and Rossi's
five-parameter generalized Nelson-Siegel curve (2024),
b0 + b1 e^(-t/tau1) + b2 (t/tau2) e^(-t/tau2), ends up on nearly the same curve (the two
lines overlap in the chart) and adds nothing on this date.

### Adjoint Greeks for the QE simulator

`cpp/include/vl/aad.hpp` is a small reverse-mode tape built on expression templates.
Arithmetic on `aad::Number` returns a lightweight expression object that holds its operands
and its value; nothing reaches the tape until the expression is assigned to a `Number`.
At that point the expression tree is walked once, at compile-time-known shape, and one node
is written with an edge (parent index, partial) for every non-constant leaf, the partials
multiplied down the tree. Nodes have variable arity, stored as offsets into flat arrays of
parent indices and partials. The backward sweep walks the nodes from the top, adding
`partial * adjoint` into each parent, and takes N outputs at once (an array of N adjoints per
node). Constants carry index 0 and leave no edge. Each thread has its own tape. Per Monte Carlo block the inputs and the QE step
constants are recorded once, the tape position is marked, and every path rewinds to the
mark, so the tape never grows past one path. `dual.hpp` is forward mode with N tangents per
number.

The QE step (`qe.hpp`) is a template on the number type, so the plain simulator, the tape
and the duals all run the same code. The refactored double version gives bit-identical
paths to the old one. Theta is passed to each step, which turns the model into Heston with
a piecewise-constant mean-reversion level. Only the C term of the characteristic function
depends on theta, and since C(T) = kappa int theta(s) D(T - s) ds, a piecewise theta gives
C = kappa sum_j theta_j (J(T - t_j) - J(T - t_(j+1))) with J the theta-free Heston integral of
D. `HestonTerm` prices with that, checked against a direct ODE solve of the Riccati system
to 1e-9.

The Greeks of an ATM call with four quarterly theta buckets, 64 steps and a million paths,
against central differences of the COS price:

| input | COS | pathwise AAD (se) | mixed AAD (se) |
|---|---|---|---|
| F | 0.6762 | 0.6764 (0.0005) | 0.6763 (0.0003) |
| v0 | 44.0560 | 48.5376 (4.2612) | 43.8271 (0.1765) |
| kappa | 0.7362 | 0.7604 (0.0200) | 0.7383 (0.0035) |
| xi | -2.2690 | -2.8042 (0.4752) | -2.2555 (0.0241) |
| rho | 1.2352 | 1.2113 (0.0192) | 1.2363 (0.0087) |
| theta1 | 16.3023 | 17.5932 (1.3972) | 16.3005 (0.0841) |
| theta2 | 15.4893 | 15.5133 (0.2121) | 15.5014 (0.0618) |
| theta3 | 13.3487 | 13.6481 (0.2059) | 13.3909 (0.0631) |
| theta4 | 6.5042 | 6.6258 (0.0562) | 6.5403 (0.0252) |

The pathwise column is right on average but its errors are wild: the v0 standard error at
a million paths (4.26) is larger than at 200,000 paths (0.89), and over six seeds at
200,000 paths it ranged from 0.73 to 21.1. Chan, Joshi and Zhu (First and second order
Greeks in the Heston model) saw the same fat tails in QE sensitivities. The cause is in the log-price step. When the exponential branch
puts v at exactly zero and the next draw lands just above the atom, the term
sqrt(K3 (v + v')) Z has derivative proportional to 1 / sqrt(v'), and v' is close to linear
in the uniform near the atom, so the squared derivative integrates like 1 / u: the
per-path Greek has infinite variance.

The fix is to condition on the variance path. QE draws Z independently of the variance
uniforms, so given the variance path log S_T is Gaussian with mean sum(K0 + K1 v + K2 v')
and variance W = sum K3 (v + v'), and the call is a Black-Scholes price in those two
numbers (Willard's mixing estimator, the same idea as `vl_mixed_otm` for rough Bergomi).
The tape then differentiates two smooth outputs and the payoff is chained on afterwards,
with one backward sweep carrying two adjoint lanes whatever the number of strikes. That is the
mixed column: every Greek within 1.5 standard errors of COS and standard errors 1.7 to
24 times smaller. It is not fully tamed either: over the same six seeds its v0 standard error
ranged from 0.16 to 0.69.

![AAD cost and bump noise](docs/aad_greeks.png)

Cost, single thread, 20,000 paths of 64 steps, relative to pricing alone (about 36 ms; the
mixed columns are relative to the mixed pricing):

| inputs | tape | tape, steps preaccumulated | forward | central bumps | tape, mixed | preaccumulated, mixed |
|---|---|---|---|---|---|---|
| 6 | 4.66 | 2.58 | 1.86 | 9.98 | 5.32 | 3.31 |
| 9 | 4.66 | 2.60 | 3.55 | 14.58 | 5.20 | 3.27 |
| 21 | 4.70 | 2.56 | 5.31 | 32.11 | 5.25 | 3.31 |
| 69 | 4.92 | 2.73 | 14.96 | 102.74 | 5.26 | 3.35 |

The first version of the tape wrote one 24-byte node per operation, two parents each, and
cost 7.2 to 7.4 pricings (9.3 to 9.6 for the mixed estimator, which swept the tape twice),
measured on the same machine before the changes below. Three things brought it down.

Expression templates (Savine, Modern Computational Finance, chapter 15). One QE step in the
quadratic branch used to record 43 nodes; it now records 14 nodes with 42 edges, since a
statement like `m = theta + (v - theta) * e` becomes one node with three edges instead of
three nodes. That took the tape from 7.3 to 4.8 pricings. The mixed estimator also gained
the two-lane sweep: one pass over the tape for both outputs instead of two passes, 9.4 to
5.2.

Preaccumulation. A QE step is a small function of five inputs (v, the step's theta, kappa,
xi, rho) to at most three outputs (v', the log-price increment, the integrated variance).
`StepPath` runs the step in forward mode with five tangents, seeded on those inputs (kappa,
xi and rho are seeded once per path in the step constants), and writes the local Jacobian
to the tape as one node per output through `aad::Local`, an expression leaf that carries a
value with its precomputed partials. A step is then 2 nodes and 11 edges (3 and 16 for the
mixed estimator). Gradients agree with the full tape to 1e-11. That gave 3.6 pricings (4.5
mixed).

Inlining. Templating the dual number over its scalar (for the second-order work below)
pushed the tape back up to 5.9 pricings without touching its code: dropping `noexcept` on
the dual operators added exception-handling paths to the translation unit, and the extra
instantiations crossed GCC's inlining budget, so the expression templates stopped being
inlined into the path loop. Restoring `noexcept` got back to 5.2, and `[[gnu::flatten]]` on
the two path functions forces everything they call inline: tape 4.7, preaccumulated 2.6,
and forward mode went from 3.3 to 1.9 at six inputs as a side effect. Forward mode is now
the cheapest up to about 7 inputs; past that, the preaccumulated tape stays near 2.6
pricings out to 69 inputs, against 103 for bumps.

The right panel is the other reason not to bump QE. With common random numbers, a bump
that moves a path across the psi_c switch between the quadratic and exponential branches
moves S_T by a finite amount, and that path contributes jump / 2h to the estimate. The
chance of a switch is proportional to h, so the variance grows like 1 / h: at xi = 0.9 the
pathwise bump goes from 0.25 at h = 1e-2 to 5.9 at h = 1e-6, and conditioning does not help
because the switch is in the variance path. At xi = 0.25, where paths stay in the quadratic
branch, the bump and the tape agree to three decimals for h from 1e-6 to 1e-4.

Checks: the tape and the duals agree to 1e-11 on every Greek and strike (they run the same
template, but along opposite directions); a single QE step's tape gradient matches central
differences to 1e-6 in both branches, with and without the martingale correction; with K = 0
the payoff is S_T itself, so E[S_T] = F gives a Greek of 1 for F and 0 for every other input,
and both estimators pass that within 4 standard errors at 100,000 to 200,000 paths; four
equal theta buckets give Greeks that sum to the flat-theta Greek to 1e-10; results do not
depend on the thread count, since partial sums are kept per block and added in order.

#### Second-order Greeks

Gamma is impossible for the pathwise estimator (the call payoff has zero second derivative
almost everywhere) but comes for free from the mixed one. Per path the price is
c(F, a, b) = BS(G, K, b) with G = F e^(a + b/2), where a is the conditional mean of log
S_T / F and b the integrated variance. Neither a nor b depends on F, so every second
derivative that involves F needs only the first derivatives of a and b, which the tape
already returns:

    d2c/dF2       = G phi(d1) / (F^2 sqrt(b))
    d2c/dF dp_i   = (c_aa a_i + c_ab b_i) / F,   c_aa = G (N(d1) + phi(d1) / sqrt(b))

with c_ab the same idea in b (the payoff code carries all of c_aa, c_ab, c_bb). So the whole
F row of the Hessian (gamma, vanna in v0, and the cross-gammas in kappa, xi, rho and each
theta bucket) costs nothing beyond the gradient, in any of the three AD modes. On the ATM
call above at a million paths, gamma is 0.02846 by AD and 0.02846 from differences of the
COS gradient, and every cross-gamma is within 1.3 standard errors.

Rows in a model input need second derivatives of a and b themselves. `fwd::Dual` is now a
template on its scalar, and `Dual<1, aad::Number>` runs the path in forward mode on top of
the tape: the tangent along input q is itself a tape variable, so one backward sweep from it
gives the q row of the Hessians of a and b (reverse over forward). Four adjoint lanes (a, b
and their two tangents) go back in one sweep, and the row of the price is

    H_iq = c_aa a_i a_q + c_ab (a_i b_q + a_q b_i) + c_bb b_i b_q + c_a a_iq + c_b b_iq

plus the F terms. Rows are symmetric to 1e-9 across inputs, match differences of the AAD
gradient on common random numbers to 1e-5 where no path switches QE branch, and the v0 row
in the Black-Scholes limit (xi = 0.001) gives the closed-form gamma, vanna and volga to within 0.3%.

The rho row is right on the hard case too (xi = 0.9), because rho only enters the log-price
constants and never the variance path. Rows in v0, kappa, xi and theta need two more pieces.

#### The kink term, and where pathwise stops working

The QE map v -> v' is continuous but has a kink in the exponential branch: v' = 0 when the
uniform u is below the atom probability p, and log((1 - p)/(1 - u)) / beta above it. Its
pathwise derivative jumps across u = p, from 0 to -p_q m / (1 - p)^2 (m the conditional mean,
p_q the derivative of p along input q), and the boundary itself moves with the inputs. Splitting
the u integral at p and differentiating the boundary gives the term the pathwise second
derivative misses:

    H_iq += sum over steps k of E[ lambda_k p_i p_q m_k / (1 - p_k)^2 | u_k = p_k ]

where lambda_k is the derivative of the payoff in v'_k with the rest of the path held fixed,
evaluated on the path where step k lands exactly on the atom (v'_k = 0). With `kink=True` (the
default in `heston_mc.greeks`) each path draws one step k uniformly, checks whether it is in
the exponential branch, reruns the rest of the path from v'_k = 0 in forward mode with one
tangent on v'_k to get lambda_k, and pulls the gradient of p_k out of the same backward sweep
through a fifth adjoint lane. Weighted by the number of steps, that is unbiased for the sum, and
it costs about 5% on top of the row.

The cleanest check is one QE step, where the mixed price is a one-dimensional integral over u
(the atom plus an exponential tail) and second differences of Simpson quadrature give
the exact Hessian of the discretized model. At xi = 0.9, v0 = 0.02, T = 0.25, ATM: quadrature
-920.02, kink-corrected -919.61 (0.54), plain pathwise -659.01. At K = 90 the plain estimator
has the wrong sign (+518 against -57).

Over the full path, ATM, 64 steps, 800,000 paths (`examples/v0_volga.py`, flat theta = 0.04):

| xi | COS d2P/dv0^2 | pathwise | pathwise + kink | likelihood ratio |
|---|---|---|---|---|
| 0.3 | -311.60 | -311.44 (0.41) | -311.44 (0.41) | -322.22 (45.48) |
| 0.5 | -264.89 | -234.87 (0.95) | -263.68 (1.42) | -267.99 (12.51) |
| 0.9 | -190.09 | 99,588 (87,921) | 93,191 (87,955) | -189.88 (2.52) |

The kink term fixes xi = 0.5 and does nothing at xi = 0.9, and tracing the bad paths shows
why: there the tangent dv_k/dv0 itself grows to the thousands, flipping sign each time the
variance passes near zero. That is a property of the model, not of QE. Write X = sqrt(v); by
Ito, dX = ((4 kappa theta - xi^2) / (8X) - kappa X / 2) dt + xi/2 dW, so the tangent of X
obeys dX'/X' = (-(4 kappa theta - xi^2) / (8 X^2) - kappa/2) dt. When xi^2 < 4 kappa theta
(Feller ratio above one half) the drift is negative, X' only decays and the pathwise
derivative is bounded by sqrt(v_t / v0) e^(-kappa t / 2). Below that line the coefficient
turns positive where X is small and the tangent is multiplied up on every visit near zero.
QE reproduces this faithfully. Here 4 kappa theta = 0.24, so the line sits at xi = 0.49.

So for v0 there is a second estimator. v0 enters the simulation only through the first QE
step, and that step has a density in closed form: an atom at 0 with mass p plus
(1 - p) beta e^(-beta v') in the exponential branch, a scaled noncentral chi-square with one
degree of freedom, (phi(r - c) + phi(r + c)) / (2 sqrt(a v')) with r = sqrt(v'/a) and
c = sqrt(b^2), in the quadratic one. Differentiating that density instead of the path gives

    d2P/dv0^2 = E[ c (S^2 + S') + 2 c_0 S + c_00 ]

with S = d log q(v1 | v0) / dv0, S' its derivative (both from a dual-of-duals pass over the
log-density) and c_0, c_00 the derivatives of the mixed payoff through the first step's drift
and variance with v1 held fixed. Nothing downstream of v1 is differentiated, so the tangent
blow-up never happens. The raw estimator is noisy (S is of order one over the standard
deviation of v1, about 1/0.02 at xi = 0.9), and the control is the same path rerun with v1 pinned at
its conditional mean: that path depends on u_2, ..., u_n but not on v1, so subtracting its
payoff from c leaves the mean alone and cancels most of the noise. `heston_mc.v0_greeks`
returns dP/dv0, d2P/dv0^2 and d2P/dv0 dF this way for two pricings per path, 0.07 s for
200,000 paths against 1.55 s for the tape row.

![noise of the three v0 estimators](docs/v0_volga.png)

The two estimators fail on opposite sides. Likelihood-ratio noise grows as xi shrinks (the
first step's density gets narrower), pathwise noise explodes once xi passes the half-Feller
line, and they cross at about xi = 0.6. Past 0.6 the pathwise standard errors in the chart are
sample values of an estimator without a finite variance, so they understate the problem. Rows
in F and rho stay pathwise everywhere; rows in kappa, xi and theta still have the tangent
problem below the half-Feller line, which the per-step likelihood ratio further down removes.

#### Preaccumulated Hessian rows

On the tape, a row costs about 37 mixed pricings, because the dual-over-tape records two
nodes for every arithmetic operation of the QE step. `method="preacc"` (the default in
`heston_mc.greeks`) now does for rows what it already did for gradients. Each step runs in a
forward-over-forward jet, `Dual<1, Dual<5>>`: the inner part is the gradient in the step's five
local inputs (v, the theta bucket, kappa, xi, rho), the outer tangent is the direction of the
row. For each step output y (the drift, the variance increment and the next v) that gives the
value, the local gradient J, the tangent y' = J . x' and the gradient of y' in the local
inputs, which is H x' without ever forming the Hessian H. Two nodes go on the tape per output:
y with five edges, and y' with six (the five inputs with weights H x', and the incoming
tangent v' with weight J_v). The tangents of theta, kappa, xi and rho are constants, so only v'
needs an edge. The kink probe reads p and its local gradient off the same jet.

Rows match the tape to 1e-10 in every entry, with and without the kink term, and the cost at
20,000 paths of 64 steps, single thread, relative to a mixed pricing:

| inputs | tape row | preaccumulated row | with kink term | preaccumulated gradient |
|---|---|---|---|---|
| 6 | 37.2 | 7.6 | 8.3 | 3.3 |
| 9 | 37.4 | 7.6 | 8.2 | 3.4 |
| 21 | 45.9 | 9.8 | 8.2 | 3.4 |
| 69 | 37.5 | 7.5 | 10.3 | 4.1 |

Run-to-run noise on this machine is about 10%, which is why the kink column is not monotone.

#### Every row by likelihood ratio

The first-step trick generalizes. Hold the whole variance path fixed and write the price as
an integral against the product of QE transition densities q(v_{k+1} | v_k). Conditional on
that path, the mixed payoff c(a, b) is a smooth function of the inputs through the step
constants (the martingale correction, K1, K2, K3), so

    dP/dx_i = E[ c_i + c S_i ]
    d2P/dx_i dx_q = E[ c_iq + c_i S_q + c_q S_i + c (S_iq + S_i S_q) ]

where S is the sum over steps of log q, and c_i, c_iq are derivatives of the payoff with every
v_k frozen. No derivative ever flows along the path, so the tangent blow-up below the
half-Feller line cannot happen. `method="lr"` (with `mixed=True`) in `heston_mc.greeks` runs
this. Each step is simulated in plain doubles, then rerun in the same `Dual<1, Dual<5>>` jet as
the preaccumulated rows, pinned at the simulated v', and `QEStep::scored` returns the drift,
the variance increment and the log-density from one evaluation of the step's law. The jet is
seeded in v only on the first step (v0 is the only input that is not a constant of every
step), and its five local entries scatter into the global gradient and row of a, b and S.

The raw score terms are noisy, so every c and c_i multiplying a score gets a baseline: a pilot
of n/16 paths on an independent seed estimates E[c] and E[c_i] per strike, and the main pass
uses (c - E[c]) and (c_i - E[c_i]). Because the pilot is independent and E[S] = 0, the mean is
unchanged. At 64 steps and 200,000 paths it cuts the standard errors of the xi gradient and the
xi row by 1.8x at xi = 0.3 and 3.2x at xi = 0.9. Prices are bit-for-bit the price mode's, a
row costs the same as a preaccumulated row (0.30 s for 200,000 paths of 64 steps), rows are
symmetric to 1e-9, and bucket gradients sum to the flat theta gradient to 1e-9.

On one QE step the gradient and the kappa, xi and theta rows match second differences of
Simpson quadrature in all six inputs at three strikes, in both branches. Above the half-Feller
line they agree with the preaccumulated pathwise rows within 4 combined standard errors at
200,000 paths. Both estimators drop the same term: the QE law switches branch where psi
crosses psi_c, and a bump in the inputs moves that boundary, so the derivative of the
discretized price has a boundary piece neither path nor density sees. Moment matching keeps
it small, and the comparisons with COS below are inside the noise.

ATM, 64 steps, 400,000 paths (`examples/qe_lr.py`), kappa = 1.5, theta = v0 = 0.04:

| xi | entry | COS | pathwise + kink | likelihood ratio |
|---|---|---|---|---|
| 0.3 | d2P/dkappa^2 | -0.11 | -0.11 (0.00) | -0.08 (0.04) |
| 0.3 | d2P/dxi^2 | -4.41 | -4.41 (0.09) | 7.33 (18.15) |
| 0.3 | d2P/dtheta^2 | -356.43 | -358.16 (1.31) | -282.19 (80.60) |
| 0.5 | d2P/dkappa^2 | -0.25 | -0.25 (0.01) | -0.30 (0.04) |
| 0.5 | d2P/dxi^2 | -0.39 | -0.47 (0.55) | 2.75 (5.34) |
| 0.5 | d2P/dtheta^2 | -402.51 | -405.99 (15.59) | -450.52 (69.92) |
| 0.9 | d2P/dkappa^2 | -0.35 | 10.67 (11.92) | -0.34 (0.01) |
| 0.9 | d2P/dxi^2 | 1.50 | 2,534 (2,538) | 1.10 (0.81) |
| 0.9 | d2P/dtheta^2 | -369.96 | 24,087 (23,583) | -358.61 (17.87) |

![noise of pathwise and likelihood-ratio rows](docs/qe_lr.png)

The picture from v0 repeats for all three rows, and the crossover sits at xi = 0.55 to 0.6,
just past the half-Feller line at 0.49. The pathwise curves past 0.7 are sample standard
deviations of estimators without a finite variance, which is why they jump around.

The likelihood ratio is not free, though, and the price is paid in the step count. At xi = 0.9
and 200,000 paths:

| steps | d/dkappa | d2/dkappa2 | d/dxi | d2/dxi2 | d/dtheta | d2/dtheta2 |
|---|---|---|---|---|---|---|
| 16 | 0.0047 | 0.006 | 0.0310 | 0.327 | 0.166 | 7.55 |
| 32 | 0.0057 | 0.010 | 0.0425 | 0.606 | 0.206 | 13.73 |
| 64 | 0.0072 | 0.018 | 0.0592 | 1.132 | 0.266 | 25.22 |
| 128 | 0.0094 | 0.034 | 0.0829 | 2.200 | 0.350 | 47.00 |
| 256 | 0.0123 | 0.061 | 0.1163 | 4.320 | 0.458 | 85.29 |

Gradient errors grow like n^0.35 to n^0.5 and Hessian errors like n^0.85 to n^0.93. For xi
that is the usual story for a volatility parameter: each step's score is O(1), so S has
variance of order n and S^2 of order n^2. kappa and theta look like drift parameters and
should not behave this way in a diffusion, but QE's exponential branch near zero does not
scale with dt: for v near 0, psi tends to xi^2 / (2 kappa theta) whatever the step, so the
atom probability and the exponential rate carry an O(1) dependence on kappa and theta on every
step the path spends near zero. At 64 steps that is still far better than pathwise below the
line. Making it step-independent would need a coarser score (a conditional expectation over a
block of steps, or Daluiso's distributional pathwise second derivative), which is the next
thing to try.

### Pathwise Greeks for rough Bergomi

The QE work needed a tape because the Heston step is a pile of nonlinear algebra. The rough
Bergomi engine is simpler, and its whole adjoint fits in a page of hand-written code
(`vl::rbergomi_greeks`, `rbergomi.greeks`). The mixed estimator only needs two numbers per path,
the conditional log-forward ls1 = rho sum sqrt(V_t) dW_t - rho^2 q / 2 and the integrated
variance q = sum V_t dt, with V_t = xi_t exp(eta Y_t - eta^2 Var(Y_t) / 2). Every input reaches
them through V_t:

    d log V_t / d eta = Y_t - eta Var(Y_t)
    d log V_t / d H   = eta dY_t/dH - eta^2 dVar(Y_t)/dH / 2
    d V_t / d xi_t    = V_t / xi_t

and rho enters ls1 and the conditional variance (1 - rho^2) q directly. H is the only input
that touches the Volterra process: it moves the hybrid kernel g(b*_k dt), the 2x2 covariance
of the near-field pair (dW, w1) and so its Cholesky factor, the scale sqrt(2H) and the scheme
variance. All of that runs once per call in `fwd::Dual<1>` (which now has `pow`), and the
path carries dY/dH by a second convolution alongside Y. The derivative of the Black price in
ls1 and in total variance closes the chain, so a path gives the price and its gradient in
eta, H, rho and every forward variance step at once. Antithetic pairs are supported, and the
prices are exactly the mixed estimator without its control variate (same draws as
`vl_rbergomi`, equal to 1e-12).

Checks: central differences of the same estimator on common random numbers agree with the
pathwise gradient to 1e-6 relative in eta, H, rho and the xi buckets, which is the strongest
test available because the per-path map is smooth. Against an independent implementation,
the numpy hybrid scheme (FFT convolution, different draws) bumped in H, eta and rho, the
gradient agrees within 4 combined standard errors at three strikes. With eta = 0 and rho = 0
the price is Black-Scholes on the integrated forward variance and each xi gradient equals the
total-variance vega times dt to 1e-13. The xi buckets sum to the slope under a parallel shift
of a sloped curve to 1e-6.

Cost, single thread, 100,000 antithetic paths, 11 strikes (`examples/rbergomi_greeks.py`), where
the pricing is `vl_rbergomi` plus `vl_mixed_otm`:

| steps | inputs | pricing | gradient | ratio | bumped pricings |
|---|---|---|---|---|---|
| 32 | 35 | 0.109 s | 0.117 s | 1.07 | 70 |
| 64 | 67 | 0.146 s | 0.194 s | 1.33 | 134 |
| 128 | 131 | 0.280 s | 0.433 s | 1.55 | 262 |
| 256 | 259 | 0.565 s | 0.847 s | 1.50 | 518 |
| 512 | 515 | 1.204 s | 1.751 s | 1.45 | 1030 |
| 1024 | 1027 | 2.559 s | 3.480 s | 1.36 | 2054 |

The first version of the gradient engine ran per path and did the O(n^2) Volterra sum twice
(Y and dY/dH), and its ratio grew to 2.9 at 256 steps. Two changes fixed that. The gradient
now runs eight paths at a time with the lane index innermost, like the pricer, which took 256
steps from 1.45 s to 1.05 s with bit-identical output. Then both engines got an FFT
convolution (`vl::LaneConvolution`): zero-pad to N = 2^ceil(log2 2n), one forward transform
of the eight lanes of dW, a pointwise product, one inverse. The gradient needs Y and dY/dH
from the same draws, so it packs the two kernels into one complex spectrum G + i dG/dH and
reads Y off the real part of the inverse and dY/dH off the imaginary part: two transforms for
both. The butterflies run across the eight lanes, so the twiddle factor is loaded once per
eight paths and the inner loop vectorizes. A scalar radix-2 FFT done per pair of paths lost
to the lane-vectorized direct sum at every size up to 1024. The lane FFT ties the direct sum
near n K = 256 (K the number of kernels) and switches on at n K >= 512; at 1024
steps it takes the pricer from 1.00 s to 0.55 s and the gradient from 1.70 s to 0.81 s
(25,000 paths). The FFT and the direct sum agree to 3e-14 relative on prices and gradients.

At the BLP parameters (H = 0.07, eta = 1.9, rho = -0.9, xi = 0.235^2), T = 1, 64 steps,
2,000,000 paths:

| log K | price | d/dH | d/deta | d/drho |
|---|---|---|---|---|
| -0.30 | 0.01676 (0.00004) | 0.01700 (0.00024) | -0.00061 (0.00002) | -0.00461 (0.00006) |
| -0.15 | 0.03532 (0.00006) | -0.01990 (0.00032) | -0.00512 (0.00002) | -0.00253 (0.00008) |
| 0.00 | 0.07883 (0.00006) | -0.10970 (0.00046) | -0.01214 (0.00004) | 0.00864 (0.00010) |
| 0.10 | 0.03174 (0.00004) | -0.16005 (0.00038) | -0.01120 (0.00003) | 0.02179 (0.00008) |

The forward variance gradient is the more interesting output. Under Black-Scholes, or any
model where variance is deterministic, every option is equally sensitive to every bucket of
the curve. Under rough Bergomi it is not:

![forward variance sensitivity by bucket](docs/rbergomi_xi_profile.png)

The ATM option is 1.49 times as sensitive to the first 1/64 of a year as to the average
bucket, the 10% OTM call 1.79 times, and the 30% OTM put only 0.85 times. Rerunning with
rho = 0 keeps most of the tilt (ATM 1.49, OTM call 1.33, OTM put 0.80), and with eta = 0.3 it
disappears (all within 1% of flat), so vol of vol drives it and correlation only skews it
across strikes. A reading that fits these numbers: bumping xi_t multiplies V_t on every path
by the same amount, so the gradient is the option's total-variance vega averaged with weights
e_t = V_t / xi_t. Near the money the price is concave in total variance, so paths where e_t is
high (high integrated variance) carry a smaller vega. Y is self-similar, so the window of the
path that Y_t is correlated with scales with t, and an early bucket is close to independent of
the integrated variance while a late one is not. Far out of the money the price is convex in
total variance and the sign of that covariance flips. For hedging with variance swaps or VIX
futures this says the hedge ratio on the front of the curve is not the one Black-Scholes vega
suggests.

#### Calibrating the forward variance curve with the exact Jacobian

`rbergomi.calibrate` holds the forward variance curve at the variance swap strip and fits H,
eta and rho by finite differences. The strip is model-free but noisy: on the 17 Nov 2026 SPY
close it puts the forward vol between 31 and 44 days at 17.2% and the next interval at 31.1%,
while the ATM vols of the seven expiries run smoothly from 23.0% down to 18.8%. Small errors
in total variance become large ones in its differences over short intervals. `rbergomi.calibrate_curve` fits the curve instead, one flat forward variance per
expiry interval, alongside H, eta and rho, so ten parameters for seven expiries.

Finite differences would cost ten extra smile evaluations per Jacobian. The pathwise engine
already gives dP/dH, dP/deta, dP/drho and dP/dxi for every simulation step, so the Jacobian is
one gradient call per expiry: step buckets are summed into the piece of the curve they fall
in, and price sensitivities become implied vol sensitivities through dIV = dP / vega. The
residuals come from the cheaper pricer on the same seeds, and the two agree to 1e-15, so the
optimizer sees one smooth objective and its exact derivative. Against central differences of
that objective on common random numbers the Jacobian agrees to 1e-8 relative in all inputs.
This is the adjoint Monte Carlo calibration of Kaebe, Maruhn and Sachs (2009), with a
hand-written pathwise gradient in place of their adjoint equations.

`examples/spy_rbergomi_curve.py` runs both fits on the last snapshot of each of the eight
cached SPY sessions, seven expiries from about one week to three months, 5 to 95 delta, 128
steps and 40,000 antithetic paths, then scores each model on 200,000 fresh paths:

| session | strip xi: H | eta | rho | RMSE | fitted xi: H | eta | rho | RMSE |
|---|---|---|---|---|---|---|---|---|
| 2026-10-19 | 0.148 | 3.27 | -0.716 | 0.523 | 0.156 | 2.91 | -0.729 | 0.228 |
| 2026-10-20 | 0.205 | 3.44 | -0.617 | 0.467 | 0.218 | 3.06 | -0.656 | 0.209 |
| 2026-10-22 | 0.196 | 3.48 | -0.652 | 0.546 | 0.221 | 3.14 | -0.682 | 0.202 |
| 2026-10-23 | 0.169 | 3.30 | -0.712 | 0.611 | 0.233 | 3.10 | -0.718 | 0.206 |
| 2026-10-27 | 0.178 | 2.95 | -0.647 | 0.441 | 0.229 | 3.04 | -0.645 | 0.185 |
| 2026-10-28 | 0.209 | 3.15 | -0.612 | 0.489 | 0.237 | 3.09 | -0.628 | 0.189 |
| 2026-11-06 | 0.111 | 2.98 | -0.897 | 0.789 | 0.199 | 3.00 | -0.813 | 0.266 |
| 2026-11-17 | 0.143 | 3.10 | -0.761 | 0.821 | 0.215 | 2.95 | -0.752 | 0.301 |

RMSE is the vega-weighted (bid/ask) implied vol error in vol points, averaged over the
expiries. The fitted curve has seven more parameters, so it fitting better is not the
finding. The finding is where the parameters go: with the curve free, H lands at 0.16 to
0.24 and eta at 2.9 to 3.1 on every session, while with the strip H wanders from 0.11 to
0.21 and rho from -0.61 to -0.90 to absorb the strip's wiggles. On 6 Nov the strip fit hits
rho = -0.90 and H = 0.11; the free fit gives -0.81 and 0.20.

![rough Bergomi with a fitted forward variance curve](docs/spy_rbergomi_curve.png)

On the 17 Nov session the exact-Jacobian fit takes 9.4 s and the same fit by finite
differences (scipy's two-point scheme on the same objective) 66.0 s, and the two land on the
same ten parameters to 1.5e-5.

Both fits stop on the gradient tolerance after 7 evaluations, so the speedup is all in the
cost of a Jacobian: one gradient call (about 1.5 to 2 pricings at 128 steps) against eleven
pricings.

#### VX futures in the fit, a smoothness penalty, and parameters shared across sessions

A curve fitted to SPY smiles alone has to be checked against something that sees the curve
directly. VX futures do: the future expiring at T settles on VIX_T, the square root of the
average forward variance over [T, T + 30 days] seen at T, so its price depends on the curve
under that window and on how much the curve moves before T. Under rough Bergomi
(Jacquier, Martini and Muguruza 2018, On VIX futures in the rough Bergomi model) the forward
variance at T is xi_0(u) exp(eta Y_u - eta^2 Var(Y_u) / 2), with Y_u = sqrt(2H) int_0^T
(u - s)^(H - 1/2) dW_s a Gaussian vector over the window. `vixmodel.rough_future` puts
Gauss-Legendre nodes on the window (split at the curve's knots), factors the covariance of Y
over those nodes by Cholesky, and averages sqrt(VIX^2) over 16,384 antithetic Sobol points.
The same points give the gradient: dF/deta and dF/dxi_j in closed form per point, and dF/dH by
central differences on the same points (the Cholesky factor moves smoothly with H, an
eigendecomposition would not, because eigenvector signs and the truncation rank jump). Against
bumps all three agree to 1e-7, and the price agrees with the eigen-truncated law in
`vixmodel.law` to 2e-5 relative.

`rbcurve.calibrate` takes a list of sessions, each with its smiles, its VX futures and
optionally its own knots, and fits H, eta and rho shared by all sessions with one stepped
curve per session. The residuals are the vega-weighted smile errors, one row per future
(weight times model minus settlement, in vol units, so a weight of 1 makes one future count
like one expiry's RMSE), and, with `smooth = lam`, rows lam (sqrt(xi_j+1) - sqrt(xi_j)) on
neighbouring knots. The Jacobian is assembled block by block: the smile and futures rows of a
session touch only the three shared columns and that session's knots. With one session and no
extras it reproduces `rbergomi.calibrate_curve` to 1e-12. On synthetic data from two sessions
sharing H, eta, rho it recovers all three and both curves to 1e-4, and a knot that no smile
expiry reaches is pinned by the futures whose windows cover it, while without them its column
is zero and it stays where it started.

`examples/spy_rbergomi_joint.py` fits the eight SPY sessions four ways (128 steps, 40,000
paths, scored on 200,000 fresh paths), with the monthly VX settlements of the same day whose
window ends before the last fitted expiry (two or three per session, the front one sometimes
a day from expiry):

| fit | mean smile RMSE (vol pts) | mean abs futures miss (VIX pts) |
|---|---|---|
| smiles only | 0.223 | 2.38 |
| smiles + VX | 0.501 | 0.43 |
| smiles + VX, smooth = 0.25 | 0.585 | 0.47 |
| joint: H, eta, rho shared, smooth = 0.25 | 0.668 | 0.59 |

![rough Bergomi with VX futures in the fit](docs/spy_rbergomi_joint.png)

The smile-only curve prices every VX future too low, by 0.3 to 3.9 VIX points, and on every
session the miss grows with expiry. That is the SPX/VIX problem showing up in its cheapest form: the eta of 2.9
to 3.1 the SPY skew needs makes VIX_T so dispersed that E[sqrt(VIX_T^2)] sits far below
sqrt(E[VIX_T^2]). With the futures in the fit the optimizer lowers eta to 2.6 to 2.9 (6 Nov is
the exception at 3.19) and raises the curve under the windows, and the misses fall to 0.2 to
0.6, all still negative. On 19 and 20 Oct it gets there by pushing rho to the -0.999 bound
and H to 0.05 or 0.06, and with the penalty on 27 and 28 Oct too, which says the model is out of room
rather than that the market is that rough.
The smile error more than doubles. Part of the gap is the underlying: VX settles on SPX
options and these are SPY smiles, but a 2.4 point miss is far too large to be that alone.

The smoothness penalty costs 0.08 vol pts of smile error and moves the misses by at most
0.3, so at this weight the smiles and the futures pin the curve and the penalty mostly
trims the 8-to-14-day dip. Sharing H, eta and rho across all eight sessions (59 parameters,
12 Jacobians, 150 s) lands on H 0.124, eta 2.64, rho -0.775 and costs another 0.08 vol pts
against per-session parameters with the same penalty. Holding the three fixed over four weeks
costs less than a third of what adding the futures did.

VIX options go into the same least squares. `vixmodel.rough_calls` prices VIX calls on the
Cholesky QMC points the futures use, with pathwise gradients: dC/dtheta is the mean of
1{VIX > K} dVIX/dtheta, and the future is the call struck at zero. `rough_smile` turns that
into Black implied vols with the model future as forward, and their Jacobian is
(dO - dO/dF dF) / vega, where O is the out-of-the-money price and dO/dF is N(d1) for a call
and N(d1) - 1 for a put. Implied vols match the eigen-truncated Gaussian law to 2e-3 and the
Jacobian matches bumps of 1e-7. Larger bumps disagree by up to 2% in the knot columns,
because a bump of 1e-5 moves some of the 16,384 points across a strike and the bumped price
picks up those kinks while the pathwise derivative does not. A `Session` takes `vix=` smiles,
weighted inside the 0.8 to 2.5 forward band by inverse bid-ask spread like the quintic fit.
On synthetic data the VIX options pin a forward variance knot that no SPY expiry reaches to
0.2%.

`examples/spy_rbergomi_vix.py` fits the 6 November SPY session (seven expiries out to 83
days) with the two VX futures, then again with the 18 November and 16 December VIX smiles
(the January one ends past the last SPY expiry):

| fit | H | eta | rho | SPY RMSE | VX miss | VIX RMSE, 12 / 40 days |
|---|---|---|---|---|---|---|
| smiles + VX | 0.218 | 3.19 | -0.810 | 0.40 | -0.40 / -0.37 | 65.8 / 86.2 |
| smiles + VX + VIX options | 0.021 | 3.72 | -0.999 | 3.67 | -1.29 / +0.04 | 36.3 / 25.7 |

![rough Bergomi with VIX options in the fit](docs/spy_rbergomi_vix.png)

The one-factor model has no way to fit both. Without the VIX smiles it prices VIX options
at 210% to 250% vol against 100% to 160% at the money, flat across strikes. Asked to fit
them, it drives H to 0.02 and rho to its bound, raises eta, and carves the forward variance
curve into a sawtooth with two knots at the floor, which buys a slope in the VIX smile and
lowers its level at a cost of 3.3 vol points on SPY. The VIX smile still rises far less
than the market's, and the 40-day level sits 25 points high. Fitting the rough Bergomi with
the same data on SPX (next section) lands in the same corner.

### Two-factor rough Bergomi on SPX and VIX

`rbergomi2.py` is the two-factor rough Bergomi of Jacquier, Muguruza and Pannier (Rough
multifactor volatility for SPX and VIX options, 2021), on a forward variance curve:

v_t = xi_0(t) [chi E(nu W^1_t) + (1 - chi) E(eta (rho W^1_t + sqrt(1 - rho^2) W^2_t))]

with E the Wick exponential, W^i_t = sqrt(2H) int_0^t (t - s)^{H - 1/2} dW^i_s two
independent Volterra processes sharing one H, and dB = rho1 dW^1 + rho2 dW^2 + rho3 dW^3 for
the spot. The sqrt(2H) is this repo's convention, so nu and eta read like the one-factor eta.
The variance is a mixture of two lognormals, which is what gives VIX an upward smile: the
nu factor can explode while the eta factor stays calm. chi = 1 is rough Bergomi with eta = nu
and rho = rho1, and a test checks that path by path against `rbergomi` on the same seed.

SPX goes through the hybrid scheme twice and the mixed estimator: given W^1 and W^2, log S_T is
Gaussian with variance (1 - rho1^2 - rho2^2) int v, and int sqrt(v) (rho1 dW^1 + rho2 dW^2) is a
martingale with quadratic variation (rho1^2 + rho2^2) int v, so the one-factor estimator and its
control variate carry over with rho = sqrt(rho1^2 + rho2^2). The calibration uses the plain
conditional price without the control variate. The control variate coefficient is a regression
on the paths and has an on/off switch, so the price it gives is not a smooth function of the
parameters, and least squares stalled on it. VIX_T needs both Gaussian vectors on the window
nodes. They are independent with the same covariance, so one Cholesky factor serves both.

Checks: E[v_t] = xi_0(t) on 100,000 paths, mixed against plain Monte Carlo within 4 standard
errors with under 0.6x the error bars, E[VIX_T^2] equal to the window average of the curve to 1e-3,
and the short-time ATM VIX vol of the paper's Proposition 4.5,
D^{H - 1/2} / (2H + 1) sqrt(2H) sqrt((chi nu + (1 - chi) eta rho)^2 + (1 - chi)^2 eta^2 (1 - rho^2)),
matched to 0.5% at T = 1e-6. That last check turned up a quadrature limit. With 8
Gauss-Legendre nodes the window integral of (u - s)^{H - 1/2} misses by 2.5% as T goes to 0,
because the integrand is singular at the start of the window. The error falls like n^{-1.2}
(1.2% at 16, 0.5% at 32, 0.2% at 64). At T = 1e-3 and beyond, 8 and 64 nodes agree to 0.3% in
vol and 1e-6 in the future, so the default stays at 8.

`joint.fit_rough2` fits it to SPX smiles, VIX smiles and VIX futures the same way as
`fit_quintic`: the four SPX monthlies inside 5 to 95 delta (every fourth strike, 20,000 paths,
96 steps), the first three VIX expiries between 0.8 and 2.5 times the forward, the futures
from put-call parity, and a factor on each strip forward variance knot under the VIX windows.
Any parameter can be held, so the one-factor model is the same fit with chi = 1, rho = 1 and
b = 0 held.

The spot loadings are written as rho1 and rho2 = b sqrt(1 - rho3_min^2 - rho1^2), so a box on
b keeps the spot's own noise rho3 = sqrt(1 - rho1^2 - rho2^2) above a floor `rho3_min`
(0 by default). The second factor can have its own roughness: `RoughTwoFactor(H2=...)`
simulates W^2 with H2 instead of H, and the Wick correction of the eta factor becomes
rho^2 Var(W^1_t) + (1 - rho^2) Var(W^2_t). Leaving H2 unset ties it to H.

#### The Jacobian

The fit used to take its Jacobian from finite differences, one full SPX and VIX pricing per
parameter and per knot. It now comes from the same paths as the prices.

On the SPX side the conditional price is an average of Black(x, k, w) over paths, with
x = int sqrt(v) dM - rho_s^2 / 2 int v and w = (1 - rho_s^2) int v, where dM = rho1 dW^1 +
rho2 dW^2 and rho_s^2 = rho1^2 + rho2^2. Every parameter except rho1 and rho2 moves the price
only through the variance path, so

dP/dtheta = E[ Black_x (int dv/dtheta dM / (2 sqrt v) - rho_s^2 / 2 int dv/dtheta)
             + Black_w (1 - rho_s^2) int dv/dtheta ],

and dv/dtheta is explicit for nu, eta, rho and chi. The forward variance curve enters as
v_t proportional to xi_0(t), so each step's log curve derivative is v_t itself, and the knot
columns are sums over the steps in each piece. rho1 and rho2 enter x and w directly.

H needs dW^i_t/dH. In the hybrid scheme the Volterra path is sqrt(2H) (L10 z0 + L11 z1 +
sum_j g_j(H) dW_{t-j}), linear in the normals with coefficients that depend on H through
the 2x2 near-field Cholesky factor, the far-field kernel g and the scheme variance. Those
coefficients are differentiated by the complex step, f'(H) = Im f(H + ih) / h with h = 1e-30,
which is exact to machine precision because the coefficient formulas are analytic in H. One
more FFT convolution per factor then gives the path derivative. The VIX side does the same
on the Gaussian window vectors: dVIX^2/dtheta from the two Wick exponentials, with the window
Cholesky factor differentiated in H by a central difference (it comes from a numerical
quadrature, but it is a deterministic matrix, so no path crosses a strike).

Checks: SPX gradients against central differences on common random numbers to 1e-5 relative
in H, H2, nu, eta, rho, chi, rho1, rho2 and each curve piece; the gradient prices equal
`smooth_iv` to 1e-13; with nu = 0 and no spot loading it reduces to Black-Scholes, where the
curve sensitivities sum to sigma / 2. VIX: future and smile Jacobians against bumps to 1e-5.
The chain from (rho1, b) to (rho1, rho2) is checked against differences. On synthetic data the
fit recovers all eight parameters and two curve knots, with H2 = 0.3 against H = 0.12, to 1e-9
in 6 seconds, where the same fit by differences reaches 1e-6 in 28 seconds.

On the 6 Nov close the two-factor fit took 75 seconds with the pathwise Jacobian and 328
seconds by differences (33 and 36 evaluations, the same cost to eight digits and parameters
within 1e-4). The one-factor fits take about a minute.

`examples/spx_vix_rough2.py` runs three versions on the two closes where SPX and VIX options
were cached together (about 8 minutes), scored on 200,000 fresh paths: rough Bergomi, the
two-factor model with one H, and the two-factor model with H2 free and rho3 >= 0.1.

| | rough Bergomi, 6 Nov | two-factor, 6 Nov | rough Bergomi, 13 Nov | two-factor, 13 Nov |
|---|---|---|---|---|
| H | 0.016 | 0.052 | 0.014 | 0.051 |
| nu / eta | 4.18 | 6.87 / 1.70 | 3.72 | 6.35 / 1.89 |
| chi, rho | | 0.54, -0.61 | | 0.41, -0.85 |
| rho1, rho2 | -0.999 | +0.611, -0.790 | -0.999 | +0.845, -0.535 |
| SPX vol RMSE (mean of four) | 4.18 | 2.82 | 2.27 | 1.53 |
| VIX smile RMSE, three expiries | 40.9 / 26.2 / 21.0 | 2.2 / 3.2 / 2.8 | 67.2 / 32.2 / 25.6 | 9.2 / 4.7 / 7.0 |
| VIX futures miss | -1.25 / +0.02 / +0.03 | -0.14 / +0.27 / -0.09 | +0.71 / -0.10 / -0.03 | +1.20 / -0.06 / -0.39 |

![rough Bergomi and two-factor rough Bergomi on SPX and VIX](docs/spx_vix_rough2.png)

The one-factor model, fitted to both markets, goes where the SPY fit with VIX options went:
H to 0.015, rho to its bound, the front knot raised 2.0 times on 13 Nov and to the bound of
e = 2.72 on 6 Nov, and a VIX smile that is still flat and 20 to 70 points off. The second
factor fixes the VIX side, with all three 6 Nov VIX smiles within 2.2 to 3.2 vol points,
better than the quintic OU on the same day (8.1 / 3.9 / 4.8), at an SPX cost of 2.8 vol
points against 2.7 for the quintic. The fit sorts the factors by job. The spot's
correlation with the eta factor's driver, rho rho1 + sqrt(1 - rho^2) rho2, is -1.00 on both
days, so that factor makes the SPX skew. The nu factor has a positive spot correlation
(+0.61 and +0.85), so it makes the VIX upside without steepening SPX. That is the
decoupling the paper argues for.

The earlier version of this fit had nu at its bound of 6 on both days. With the bound at 10,
nu settles at 6.9 and 6.4, and the errors drop a little (SPX 2.96 to 2.82 and 1.62 to 1.53,
VIX on 6 Nov from 3.5 / 3.3 / 2.5 to 2.2 / 3.2 / 2.8). The spot still has almost no noise of
its own: rho3 is 0.05 on 6 Nov and under 0.01 on 13 Nov. The third model holds rho3 at 0.1
or more and frees H2, and it ends at or near the floor both days with SPX errors of 2.83 and 1.63
against 2.82 and 1.53. One more parameter does not buy back the floor, so the 0.1 points on
13 Nov is roughly what keeping some spot noise costs.

A separate H for the second factor does not help either. It lands at 0.050 against 0.052 on
6 Nov and at 0.029 against 0.054 on 13 Nov, so the second factor gets rougher, not smoother.
Romer (2022) found classical, non-rough two-factor models largely solve the joint SPX and
VIX problem; in this parametrization the data push both factors rough. The SPX smiles are still too flat from
41 days on (the put wing 2 to 4 points under the market, the call wing above it), and the
13 Nov front VIX expiry, five days out, gives up 1.2 points on the future to get the smile.

### Classical two-factor Bergomi on SPX and VIX

Romer (2022) found that classical, non-rough two-factor models fit SPX and VIX jointly about
as well as their rough counterparts. The rough fit above pushes both of its factors rough,
so `bergomi2f.py` adds a classical model to test that on the same two closes: Bergomi's
two-factor model (Smile dynamics III, 2008) with two Ornstein-Uhlenbeck factors, each with its
own Brownian motion,

xi_t(u) = xi_0(u) exp(omega x_t(u) - omega^2 / 2 Var x_t(u)),
x_t(u) = alpha [(1 - theta) e^{-k1 (u - t)} X^1_t + theta e^{-k2 (u - t)} X^2_t],
dX^i = -k_i X^i dt + dW^i, d<W^1, W^2> = rho12 dt,

with alpha = ((1 - theta)^2 + theta^2 + 2 rho12 theta (1 - theta))^{-1/2}, so omega is the
instantaneous lognormal vol of every forward variance. The spot correlates rho1 with W^1 and
rho2 with W^2. In the basis (W^1, W^perp) with W^2 = rho12 W^1 + sqrt(1 - rho12^2) W^perp the
spot loads rho1 on W^1 and (rho2 - rho12 rho1) / sqrt(1 - rho12^2) on W^perp, and the model
checks that the 3x3 correlation matrix is positive semi-definite.

Simulation is exact on the grid. Over one step, (dW, int e^{-k1 (t + dt - s)} dW_s,
int e^{-k2 (t + dt - s)} dW_s) is Gaussian with covariance (1 - e^{-(a + b) dt}) / (a + b) for
rates a, b in (0, k1, k2), so one 3x3 square root for W^1 and one 2x2 for W^perp give the OU
innovations and the Brownian increments the spot needs, and `scipy.signal.lfilter` runs the
AR(1) recursion along the paths. SPX smiles use the same conditional estimator as the rough
models. The pathwise gradient follows the rough one: omega, theta and rho12 move the
variance path through explicit derivatives of alpha, the loadings and the Wick term
(rho12 also moves X^2 through its innovations), rho1 and the W^perp loading enter the
conditional log forward directly, and the curve enters as v_t itself. k1 and k2 change the
square roots of the step covariance, so the fit takes those two columns by one-sided
differences on the same seed, and the VIX block by differences of the quadrature below,
which is deterministic.

#### VIX by quadrature

The model is Markov in (X^1_T, X^2_T), so VIX_T^2 = (1 / D) int_T^{T + D} xi_T(u) du is a sum
over window nodes of A_u exp(B1_u z1 + B2_u z2) for two independent standard normals. With
the Cholesky order (z1, z2) every B2_u is non-negative, so for fixed z1 the VIX is increasing
in z2. A call is then

E[(VIX - K)^+] = E_z1[ int_{z*(z1)}^inf (VIX(z1, z) - K) phi(z) dz ],

where z*(z1) solves VIX = K (bisection, 64 steps) and the inner integral is Gauss-Legendre on
[z*, 10]. The kink sits at the lower limit, so neither rule sees it, and the outer integral
over z1 is Gauss-Hermite on a smooth function. The future is the call at K = 0 and puts come
from parity, which then holds to 1e-14. At theta = 0 every B2_u is zero, the kink moves into
the outer variable, and the first version gave wavy smiles (1e-4 error in price). Rotating
(z1, z2) so the inner axis points along the A-weighted mean loading fixes that whenever all
loadings project positively on it, which covers theta = 0 and theta = 1.

Accuracy against a 160 x 160 reference, 15 strikes from 0.8 to 2.5 times the future (error
relative to the future):

| nodes per axis | max error | time for 15 calls |
|---|---|---|
| 16 | 1.2e-7 | 2.5 ms |
| 24 | 4.8e-10 | 4.1 ms |
| 32 | 1.8e-12 | 6.2 ms |
| 48 (default) | 4e-16 | 11.8 ms |
| Sobol, 2^16 points | 4.7e-6 | 15 ms |
| Sobol, 2^20 points | 3.3e-7 | 252 ms |

Kyakutwika, Alfeus and Schlogl (2025, arXiv 2506.23409) call quadrature too slow for
calibrating two-factor Bergomi to VIX options and use quantisation instead. Splitting at the
kink is what makes quadrature cheap here.

Checks: E[VIX_T^2] from the coefficients equals the window average of the curve to 1e-13; the
quadrature matches 2^18 Sobol points to 1e-6; with rho12 = 1 both factors share one Brownian
motion and the model is the sum-of-exponentials kernel of `bergomi.TwoFactor`, where the
future matches `vixmodel.volterra` to 1e-12 and the smile to 0.3 vol points (the Volterra
law prices a kinked payoff on a 400 x 400 Gauss-Hermite grid, so the gap is on its side),
and SPX smiles match `bergomi.smile` within Monte Carlo error. The first-order ATM skew,
omega alpha [(1 - theta) rho1 R(k1) + theta rho2 R(k2)] / (2 T^2) with
R(k) = T / k - (1 - e^{-kT}) / k^2, matches Monte Carlo to 5% at omega = 0.2 and T = 0.5. That
test first missed by 30%: on common random numbers the sample skewness of the paths adds the
same skew at every omega, so the test subtracts the omega = 0 run on the same seed. The
pathwise SPX gradient matches central differences to 1e-6 relative in every parameter and
curve piece, and the synthetic fit recovers omega, theta, rho12, rho1 and rho2 to 1e-3.

#### Results

`examples/spx_vix_markov.py` fits the one-factor model (theta = 0), the two-factor model and
the two-factor rough Bergomi from the section above to the same quotes with the same settings
(four SPX monthlies, three VIX expiries, rho3 >= 0.1 for the classical ones). It then prices
the ATM skew (slope at k = 0 of a quadratic over 25 to 75 delta) on eleven SPX expiries from
7 days to a year, seven of them outside the fit.

| | 1F, 6 Nov | 2F, 6 Nov | 2F rough, 6 Nov | 1F, 13 Nov | 2F, 13 Nov | 2F rough, 13 Nov |
|---|---|---|---|---|---|---|
| omega (rough: nu / eta) | 10.0 | 10.0 | 6.87 / 1.70 | 10.0 | 10.0 | 6.35 / 1.89 |
| k1, k2 | 17.7 | 10.6, 0.99 | | 24.3 | 16.4, 0.99 | |
| theta, rho12 | | 0.24, -1.00 | | | 0.22, -1.00 | |
| SPX vol RMSE | 1.25 | 1.65 | 2.82 | 1.71 | 3.45 | 1.53 |
| VIX smile RMSE | 39.4 / 21.5 / 20.2 | 36.4 / 20.9 / 19.2 | 2.2 / 3.2 / 2.8 | 63.1 / 27.5 / 33.4 | 53.1 / 31.7 / 25.8 | 9.2 / 4.7 / 7.0 |
| fit time | 35 s | 132 s | 71 s | 42 s | 107 s | 53 s |

![classical and rough Bergomi fitted to SPX and VIX](docs/spx_vix_markov.png)

On these two days the classical model does not solve the joint problem. Its VIX smiles are
nearly flat and 20 to 60 vol points off the market's upward smile, the second factor buys a
few points of that at the cost of SPX, and the fit runs to its bounds: omega at 10, k2 at 0.99
and rho12 at -1, with the factors loaded on the spot at -0.93 and +0.91 (6 Nov) and -0.99 and +0.99
(13 Nov). That is the
same split the rough fit found (one factor for the SPX skew, one with positive spot
correlation for the VIX upside), but inside one exponential it cannot make VIX convex. In
Bergomi's form VIX^2 is a window average of lognormals driven by the same two normals, so
log VIX stays close to Gaussian. The rough model's variance is a mixture
chi E(nu W^1) + (1 - chi) E(eta ...) of two lognormals, and the mixture is what bends the VIX
smile up.

The skew term structure goes the other way. The one-factor fit is within 10% of the market
ATM skew from 42 to 112 days on 6 Nov, where the rough fit is 30 to 40% too flat from 14 days
on. The classical front end is 13 to 36% too steep over the first three weeks, and past six months both classical fits
fall off faster than the market (the two-factor one turns negative past 280 days on 13 Nov,
from the rho12 = -1 corner).

Romer compared rough and classical models of the same structure, so the fair next test is a
mixture with OU kernels in place of the Volterra ones. The next section does that.

### Mixtures of lognormals on OU factors

Two classical mixtures live next to `TwoFactorBergomi` in `bergomi2f.py`.

`MixedBergomi` is Bergomi's mixed model (Smile dynamics III, 2008, and the two-factor form in
Kyakutwika, Alfeus and Schlogl 2025, arXiv 2506.23409): two exponentials of the same OU state,
with different vols of vol,

xi_t(u) = xi_0(u) [(1 - gamma) E(omega x_t(u)) + gamma E(omega2 x_t(u))],

where x_t(u) = alpha [(1 - theta) e^{-k1 (u - t)} X^1_t + theta e^{-k2 (u - t)} X^2_t] is the
state of the previous section and E the Wick exponential. gamma = 0 is `TwoFactorBergomi`, and
a test checks that VIX prices and SPX smiles agree to 1e-14 and 1e-13.

`OUMixture` is `rbergomi2`'s mixture with each Volterra kernel replaced by an OU one:

v_t = xi_0(t) [chi E(nu X^1_t) + (1 - chi) E(eta (rho X^1_t + sqrt(1 - rho^2) X^2_t))],

with dX^i = -k_i X^i dt + dW^i and independent W^1, W^2. It reuses the exact simulation of
`factors` with rho12 = 0. Each model supplies three things to the shared code: its instantaneous
variance, its VIX terms (weight and loadings of each exponential at time T), and the variance
path with its derivatives for the pathwise gradient (omega, omega2, gamma, theta, rho12 for the
mixed model, nu, eta, rho, chi for the OU mixture, plus the spot loadings and the curve). k1 and
k2 still go by differences on the same seed.

#### VIX when the exponentials point in different directions

In the mixed model every exponential loads on (X^1, X^2) along the same direction, scaled by
omega or omega2, so the monotone axis of the previous section still exists. In the OU mixture
the second exponential loads rho X^1 + sqrt(1 - rho^2) X^2, and with rho < 0 the two point
partly against each other. At rho = -1 they point in opposite directions: VIX^2 is
a e^{c z} + b e^{-c z}, VIX has a floor at sqrt(2 sqrt(ab)), and no direction is monotone.

Every VIX^2 here is a positive combination of exponentials of linear functions of (z1, z2), so it
is convex along any line. For fixed z1, the set where VIX > K is the line minus one interval.
`VixLaw` now finds the minimum along the inner axis by bisection on the derivative (which is
increasing), then one root on each side, and integrates Gauss-Legendre on [-10, left] and
[right, 10]. When the derivative is non-negative at -10 for every outer node, it skips straight
to the old one-sided cut, so the one-exponential models cost what they did and give the same
numbers to 1e-17.

The inner axis is picked in three steps. The A-weighted mean loading, as before, if every
loading projects positively on it. Otherwise the bisector of the smallest arc that holds all
the loading directions, which is monotone whenever that arc is narrower than a half-plane.
Otherwise (rho = -1) the top eigenvector of sum A_j b_j b_j^T, so the two kinks at least sit on
the inner axis. With the eigenvector as the only fallback, rho = -0.9 converged at 7e-6 with 48 nodes;
with the bisector it is 9e-9 at 48 nodes and 1e-12 at 96. Close to the degenerate case
convergence is algebraic: at rho = -0.99 the error against 400 nodes is 1.4e-5, 1.4e-6 and
9e-8 at 48, 96 and 200 nodes.

Checks: the two-sided cut against adaptive quadrature with the kinks as breakpoints, on the
one-dimensional a e^{cz} + b e^{-cz}, to 1e-12 for strikes below the floor, just under it and
above it; puts below the floor are worth 0 to 1e-14. For both models E[v_t] = xi_0(t) on 400,000
paths, E[VIX_T^2] equals the window average of the curve to 1e-13, the quadrature matches 2^18
Sobol points to 1e-6 (rho = -1, -0.9 and 0.5 for the OU mixture), and the VIX future matches
VIX computed from 400,000 simulated (X^1_T, X^2_T) within three standard errors. For the mixed
model the conditional forward variance passes a tower-property check: E[v_u 1{X^1_T > 0}] on paths
run to u equals E[xi_T(u) 1{X^1_T > 0}] from the VIX terms, to 2%. The first-order ATM skew
generalizes to (l1 rho1 R(k1) + l2 rho2 R(k2)) / (2 T^2), where (l1, l2) are the linear loadings of
v on (X^1, X^2) at zero vol of vol (omega_bar alpha (1 - theta, theta) with
omega_bar = (1 - gamma) omega + gamma omega2, or (chi nu + (1 - chi) eta rho,
(1 - chi) eta sqrt(1 - rho^2))), and matches Monte Carlo to 5% for both. Pathwise gradients
match central differences to 1e-6 relative in every parameter, and synthetic fits recover
the parameters to 1e-3.

On the same parameters a single exponential with omega = omega_bar gives a VIX smile that rises
0.6 vol points from 0.9 to 1.5 times the future; the mixture rises 19 points.

The OU mixture's synthetic fit has a second basin: started at nu = 3, eta = 2, rho = 0 against a
true nu = 4, eta = 1.5, rho = 0.3, it stops at nu = 2.1, eta = 4.3, chi = 0.79, rho = 0.90, the
two components with their roles swapped and a cost of 9e-5 instead of 1e-20. Pathwise and
difference Jacobians land at the same point, so this is the objective, not the gradient.

The new cut also corrected the two-factor fit of the previous section. With rho12 = -1 the two
factors are one Gaussian with loadings of both signs, so VIX^2 is not monotone along any axis.
The old cut assumed it was. On the 13 Nov fit its 5-day VIX calls were off by 7e-5 (2 vol
points of VIX vol) against 2^20 Sobol points, where the new one is within 1e-7; the 33 and 68
day expiries were already right. Refitting moved that column of the table above from 3.42 to
3.45 SPX RMSE and from 53.2 / 31.8 / 25.8 to 53.1 / 31.7 / 25.8 on VIX.

#### Results

`examples/spx_vix_markov.py` now fits all five models to the same quotes (same settings as
above, rho3 >= 0.1, every parameter free including k1 and k2).

| | mixed, 6 Nov | OU mix, 6 Nov | rough, 6 Nov | mixed, 13 Nov | OU mix, 13 Nov | rough, 13 Nov |
|---|---|---|---|---|---|---|
| vols of vol | 10.0 / 1.12 | 10.0 / 1.63 | 6.87 / 1.70 | 10.0 / 0.51 | 10.0 / 1.93 | 6.35 / 1.89 |
| weight on the first | 0.48 | 0.52 | 0.54 | 0.36 | 0.39 | 0.41 |
| k1, k2 | 1.00, 0.010 | 2.90, 0.99 | | 1.00, 0.010 | 2.45, 0.99 | |
| SPX vol RMSE | 2.40 | 2.92 | 2.82 | 2.49 | 2.88 | 1.53 |
| VIX smile RMSE | 13.1 / 4.3 / 5.2 | 7.0 / 5.5 / 3.9 | 2.2 / 3.2 / 2.8 | 30.0 / 5.3 / 9.4 | 21.3 / 4.7 / 7.4 | 9.2 / 4.7 / 7.0 |
| ATM skew, 7 / 31 days (market 1.59 / 1.14, then 1.53 / 0.99) | 1.04 / 0.58 | 0.88 / 0.49 | 1.34 / 0.70 | 0.76 / 0.36 | 0.54 / 0.21 | 1.34 / 0.74 |
| fit time | 2424 s | 206 s | 77 s | 1619 s | 132 s | 57 s |

Mixing is what fixes VIX. One exponential leaves the VIX smile 20 to 60 vol points off; either
classical mixture brings the 40 and 70 day expiries to between 3.9 and 9.4 points, close to the
rough model's 2.8 to 7.0, and the OU mixture does it on 6 Nov with nothing rough in it. The first expiry is where
roughness still pays: 5 and 12 days out, the classical mixtures miss by 7 to 30 points and the
rough one by 2 to 9.

The price is the SPX skew. Both classical mixtures put the spot correlation where the VIX needs
it, and their SPX ATM skew comes out 35 to 65% too flat at a week and falls off fast: on 13 Nov
the OU mixture's skew is under 0.02 from 126 days on, where the market has 0.55. The mixed Bergomi fit
runs both mean reversions to their lower bounds (k1 = 1, k2 = 0.01) and rho12 to -1, so it has
turned itself into a single slow factor with loadings of both signs. On these two days, then,
the classical mixtures match the rough one on VIX past the first expiry but not on SPX, which is
the opposite of what one exponential does.

### A fast skew factor on the OU mixture

The mixtures above fix the VIX smile and lose the SPX skew. A Markov model can only produce
short-dated skew through a factor that moves fast: under first order in the vols of vol the
ATM skew is sum_i l_i rho_i (T / k_i + (e^{-k_i T} - 1) / k_i^2) / (2 T^2), which tends to
sum_i l_i rho_i / 4 as T goes to 0 and falls like 1 / (k_i T) past 1 / k_i. A factor with
k0 = 50 (a half-life of five days) can carry a steep skew for the first few weeks and, since
VIX averages variance over 30 days, it reaches the VIX only through e^{-k0 (u - T)}, which
has a window mean of about 0.24.

`nfactor.OUBergomi` is the general form: N independent OU factors with rates k_i, spot
correlations rho_i, and a mixture of M lognormal terms,

    xi_t(t) sum_j w_j exp(B_j . X_t - 0.5 sum_i B_ji^2 (1 - e^{-2 k_i t}) / (2 k_i)).

`nfactor.FastMixture` is the OU mixture from the previous section times E(nu0 X0): weights
(chi, 1 - chi) and loading rows (nu0, nu, 0) and (nu0, eta rho, eta rhobar). With nu0 = 0 it
is `OUMixture` again, and the tests hold it to that: the variance on the same factor values
to 1e-14 relative, VIX calls to 1e-14, the first-order skew to 1e-13, and MC smiles within
noise. With only the fast factor live it is the one-factor `TwoFactorBergomi`.

The VIX law generalizes the two-sided cut. VIX^2 is sum_c A_c e^{b_c . Z} with Z standard
normal in N dimensions. Rotate so one axis d is the mean loading (or the top eigenvector of
sum A b b^T when the loadings disagree in sign), put a tensor Gauss-Hermite grid on the other
N - 1 axes (24^2 = 576 nodes for three factors), and fold each outer node into the weights,
A_c e^{b_c . Q z}. Along d the square of VIX is convex, so {VIX > K} is the line minus one
interval, and Newton from either end converges monotonically to its edges (the bisection the
two-factor code uses took 64 steps for the same thing; Newton cut the call from 0.50 to 0.30 s
for 12 strikes). Against 400,000 exact factor draws the calls sit inside 4 standard errors,
E[VIX^2] matches the window mean of the curve to 1e-13, and 48 x 48 outer and 96 inner nodes
move nothing past 1e-12.

Both sides of the fit have exact gradients. SPX is pathwise, as for the other Markov models,
with the derivative of each term through its weight and loading row; every column matches
central differences on common random numbers to 1e-9. On the VIX side the call is
E[(VIX - K)^+], and the derivative is E[1{VIX > K} dVIX^2 / (2 VIX)] because the integrand
vanishes on the cut. That is the same quadrature over the same exercise region, with
dVIX^2 = sum_c e^{b_c . Z}(dA_c + A_c db_c . Z). The rotation is held fixed (any fixed basis
gives the same expectation), so nothing has to be differentiated through the axis. Implied
vols follow from d sigma = (dC - N(d1) dF) / vega, which holds for calls and puts alike.
Against central differences: futures to 1e-11, implied vols to 3e-9, curve pieces included.
One gradient pass costs 0.53 s for eight strikes and replaces nine bumped laws (3.3 s). On the
synthetic fit in the tests that took a full fit from 20.7 to 6.7 s, and with every parameter
and the curve free from 99.7 to 15.8 s, with the same 6 and 13 evaluations.

`joint.fit_fast` holds the three rates and fits nu, eta, rho, chi, nu0, rho0 and the other
two spot correlations through (c1, c2) in [-1, 1]: rho1 = c1 r1, rho2 = c2 r1 sqrt(1 - c1^2)
with r1 = sqrt(1 - rho3_min^2 - rho0^2), so the box bounds of the optimizer can never leave
the unit ball.

`examples/spx_vix_fast.py` fits three models on the cached 6 and 13 Nov closes with the
settings of the previous section (four SPX expiries, three VIX expiries, rho3 >= 0.1): the
OU mixture with its rates free (yesterday's fit, reproduced to the digit), the same with the
rates held at k1 = 8 and k2 = 0.35, and the fast mixture with k0 = 50, k1 = 8, k2 = 0.35.

| | rates free, 6 Nov | held, 6 Nov | fast, 6 Nov | rates free, 13 Nov | held, 13 Nov | fast, 13 Nov |
|---|---|---|---|---|---|---|
| SPX vol RMSE | 2.92 | 2.41 | 1.54 | 2.88 | 3.10 | 2.91 |
| VIX smile RMSE | 7.0 / 5.5 / 3.9 | 14.4 / 4.0 / 2.0 | 13.5 / 3.3 / 2.1 | 21.3 / 4.7 / 7.4 | 28.3 / 5.2 / 7.3 | 26.7 / 4.5 / 6.3 |
| nu0, rho0 | | | 10.2, -0.70 | | | 5.9, -0.32 |
| ATM skew, 7 / 31 / 112 days | 0.88 / 0.49 / 0.21 | 1.10 / 0.54 / 0.24 | 1.94 / 0.95 / 0.36 | 0.54 / 0.21 / 0.01 | 0.59 / 0.15 / 0.01 | 0.83 / 0.26 / 0.01 |
| fit time | 343 s | 147 s | 474 s | 162 s | 99 s | 214 s |

The market's skew was 1.59 / 1.14 / 0.63 on 6 Nov and 1.53 / 0.99 / 0.55 on 13 Nov.

On 6 Nov the fast factor does what it was put there for. SPX RMSE halves to 1.54, against 2.40 for the
mixed Bergomi model and 2.82 for the two-factor rough model on the same quotes, the 40
and 70 day VIX smiles come within 2 to 3 vol points, and the skew goes from half the market's
to 22% too steep at a week and 17% too flat at a month. The first VIX expiry (five days) is
still 13.5 points off, against 2.2 for the rough model.

On 13 Nov it barely moves. The fit puts rho0 at -0.32 and stops at the same point when
started from the 6 Nov parameters, so it is the objective and not the optimizer: a steep
fast factor raises the 5-day VIX smile's error faster than it lowers SPX's, and that expiry
already misses by 21 to 28 points under every classical fit. The SPX smiles on 13 Nov are
nearly straight lines in log strike out to the call side, and every one of these models
curves up there (picture below). Several fits hit a bound: nu = 10 in all six, rho = -1 in
the fast fits, so the loadings want more room than the parameterization gives.

![fast skew factor fitted to SPX and VIX](docs/spx_vix_fast.png)

### Skew-stickiness ratio

A model that fits today's smile can still move it the wrong way tomorrow. Bergomi's
skew-stickiness ratio measures that: regress the daily change of the ATM implied vol of a
fixed maturity T on the daily log return, beta(T) = E[d sigma_ATM d ln S] / E[(d ln S)^2],
and divide by the ATM skew S(T) = d sigma / d ln K. R = 1 means the smile is sticky in
strike, R = 0 sticky in moneyness. Bergomi reports values around 1.5 for index options from
a month to a few years.

`ssr.first_order(kernel, T)` is the order-one answer for a forward variance model
d xi^u = xi^u sum_i omega_i K_i(u - t) dW_i with a flat curve, where only
kappa(u) = sum_i omega_i rho_i K_i(u) matters:

    R(T) = T int_0^T kappa(u) du / int_0^T (T - u) kappa(u) du

An exponential kernel gives 2 as T -> 0 and 1 as T -> infinity, a power law u^(H - 1/2) gives
H + 3/2 at every maturity (the short-end limit Friz and Gatheral prove in "Computing the SSR"
and Fukasawa in "On the skew stickiness ratio"). `nfactor.ssr_first_order` does the same for
any curve: the inner integrals int_t^T xi(u) e^(-k (u - t)) du are integrated exactly on each
segment of a piecewise-linear curve and swept backwards with one `lfilter` call per factor,
so a fast factor with k0 = 250 costs the same as a slow one.

`nfactor.ssr` drops the order-one approximation. Fukasawa points out that the usual
derivation replaces the ATM vol by the root mean forward variance; here the ATM vol is the
model's own. For the N-factor OU models the state is the factor vector X, and
Cov(dX_i, d ln S) / Var(d ln S) = rho_i / sqrt(v0), so

    beta(T) = (1 / sqrt(v0)) d/de sigma_ATM(T; X0 = e rho) at e = 0

`nfactor.Shocked` starts the factors at X0 = h, which adds h_i e^(-k_i t) to each factor path
and leaves the noise alone. The derivative is a central difference on common random numbers
through the conditional (mixing) estimator, so it is smooth and stable to a few parts in a
thousand. The skew is the hard part: its Monte Carlo estimate carries an offset from the
sample's own skewness that scales with the vol of vol, 12% between two seeds of 40,000 paths
on a moderate two-factor model. Two control variates fix that. The flat model (all loadings
zero) on the same paths has skew exactly 0. The same model with every loading scaled by
1e-3, divided by 1e-3, is the Monte Carlo's own first-order part, which is replaced by the
analytic one. That also removes the left-point discretization bias of the first-order term
(2.5% on beta at 64 steps). The seed spread drops to 0.3% on the moderate model and under 3%
on the fast mixture.

The market side needs a time series of ATM vols, which the cached chains don't have.
`ssr.beta` regresses daily changes of Cboe's VIX9D, VIX, VIX3M, VIX6M and VIX1Y (9 to 365
days, in vol units) on daily SPX log returns, and `ssr.skew_at` interpolates the SPX ATM skew
(the linear coefficient of a quadratic fit on the 25 to 75 delta band) in log-log to the same
maturities, averaged over the three cached closes (6, 13 and 17 Nov). The indices are
variance-swap vols, not ATM vols; at order one in vol of vol both move with the root mean
forward variance, so their beta is the same. `examples/spx_ssr.py` prints:

| days | 9 | 30 | 93 | 184 | 365 |
|---|---|---|---|---|---|
| SPX ATM skew, mean of 3 closes | -1.46 | -1.06 | -0.65 | -0.48 | -0.33 |
| beta, 1 year to 17 Nov | -2.51 | -1.73 | -1.03 | -0.73 | -0.42 |
| beta, 2 years | -2.56 | -1.79 | -1.13 | -0.81 | -0.53 |
| beta, 5 years | -1.80 | -1.32 | -0.90 | -0.67 | -0.43 |
| market SSR, 1 year | 1.72 | 1.63 | 1.58 | 1.53 | 1.27 |
| market SSR, 2 years | 1.76 | 1.68 | 1.74 | 1.70 | 1.60 |
| market SSR, 5 years | 1.23 | 1.24 | 1.39 | 1.39 | 1.32 |

Regression standard errors are 0.03 to 0.08 on the ratio. The window matters more than the
noise: the last two years give 1.6 to 1.75 at every maturity, five years give 1.2 to 1.4,
and both sit on either side of Bergomi's 1.5. The ratio uses this November's skew for every
window, so the 5-year row mixes skew and beta from different regimes.

The models are the fast mixture and the OU mixture with rates 8 and 0.35 (the fast mixture
with nu0 = 0), fitted to SPX and VIX on 6 and 13 Nov as in the previous section, then 8 seeds
of 50,000 paths and 256 steps at each maturity:

| days | 9 | 30 | 93 | 184 | 365 |
|---|---|---|---|---|---|
| fast, 6 Nov, exact | 1.67 | 1.54 | 1.55 | 1.54 | 1.49 |
| fast, 6 Nov, first order | 1.78 | 1.58 | 1.36 | 1.23 | 1.16 |
| two factors, 6 Nov, exact | 1.96 | 2.05 | 2.11 | 1.85 | 1.56 |
| two factors, 6 Nov, first order | 1.94 | 1.79 | 1.46 | 1.27 | 1.18 |
| fast, 13 Nov, exact | 1.88 | 2.15 | | | |
| two factors, 13 Nov, exact | 2.13 | 3.20 | | | |

On 6 Nov the fast mixture's exact SSR is flat at 1.5 to 1.7 from 9 days to a year, 0.1 to 0.2
under the 2-year market numbers and within 0.1 of the 1-year ones out to six months. The
two-factor model without the fast factor sits at 2 out to three months: its ATM vol moves
twice as far as a sticky-strike smile would move it. First order gets the short end right
and is 0.2 to 0.65 too low past three months for both models; with nu = 10 (on its bound in
every fit) the order-one expansion is well outside its range. On 13 Nov the fitted skews
vanish past 60 days (-0.04 at 93 days against -0.61 in the market that day), so the ratio
there is noise over noise; the table leaves it out and the chart only draws a ratio where the
model's skew is at least 4 standard errors from 0. At 9 days the two models give 1.9 and 2.1.

![skew-stickiness ratio](docs/spx_ssr.png)

The k0 = 50 of the fast factor was a guess. `examples/spx_vix_k0.py` profiles it: refit
everything else at k0 = 20, 50, 100 and 250, warm-starting each from the previous fit.

| k0 | 20 | 50 | 100 | 250 |
|---|---|---|---|---|
| 6 Nov cost | 0.0093 | 0.0084 | 0.0083 | 0.0101 |
| 6 Nov SPX vol RMSE | 2.14 | 1.54 | 1.72 | 2.12 |
| 6 Nov nu0 | 2.96 | 10.24 | 20.00 | 20.00 |
| 6 Nov ATM skew 7 / 31 / 93 days | 1.23 / 0.64 / 0.32 | 1.94 / 0.94 / 0.45 | 2.48 / 1.06 / 0.48 | 1.67 / 0.69 / 0.33 |
| 13 Nov cost | 0.0266 | 0.0263 | 0.0269 | 0.0287 |
| 13 Nov SPX vol RMSE | 3.10 | 2.91 | 2.67 | 3.53 |
| 13 Nov nu0 | 2.15 | 5.88 | 14.76 | 20.00 |

Market skew was 1.59 / 1.14 / 0.72 on 6 Nov and 1.53 / 0.99 / 0.61 on 13 Nov. The objective
is flat between 50 and 100 on both days and rises at 250, where nu0 sits on its bound of 20:
a faster factor needs a larger loading to put the same skew in at a week, and the bound stops
it. k0 = 50 stays. No k0 helps the 93-day skew (0.33 to 0.48 against 0.72); that is the slow
factors' job.

### SSR of rough Heston and rough Bergomi

Friz and Gatheral ("Computing the SSR", 2024) write the SSR of any forward variance model
through its characteristic function. With phi(u) = E[e^(iu X_T)], psi = log phi and the Lewis
formula at the money, the ATM skew and the spot-vol beta are both integrals along u - i/2:

    skew(T) = -sqrt(2 / (pi T)) e^(w/8) int_0^inf u Im phi(u - i/2) / (u^2 + 1/4) du
    beta(T) = -rho sqrt(2 / (pi T)) e^(w/8) int_0^inf Re[D psi(u - i/2) phi(u - i/2)] / (u^2 + 1/4) du

where w is the ATM total implied variance and D psi = int_0^T kappa(u) d psi / d xi(u) du is the
derivative of the log characteristic function along the direction the forward variance curve
moves when the spot moves. The ratio is R = rho int Re[D psi phi] / int u Im phi; the prefactors
cancel. In an affine forward variance model (Gatheral and Keller-Ressel) psi = int_0^T xi(T - s)
g(s) ds, so d psi / d xi(u) = g(T - u) and D psi = (kappa * g)(T). For rough Heston the kernel is
kappa = nu t^(alpha - 1) E_(alpha, alpha)(-lambda t^alpha), the resolvent of the fractional
integral with mean reversion, and the fractional Riccati solution h already in the code is
exactly kappa * g / nu. So D psi = nu h(T), which the Adams scheme returns for free.

`ssr.affine(m, T)` takes any model with an `exponents(u, T)` method returning (psi, D psi):
`Heston` (closed form, D psi = nu D), `RoughHeston`, `RoughHestonXi` (any forward variance curve)
and `LiftedHeston`. The u integrals use Gauss-Legendre on 32 geometric panels up to a cutoff
found by doubling until |phi| is below 1e-13; a geometric first panel matters, because the ATM
price integrand is a Lorentzian of width 1/2 at u = 0, and uniform panels gave a Heston ATM
vol of 0.065 instead of 0.200 at T = 0.01. Any |phi(u - i/2)| above 1 (impossible for a
martingale, since |E e^((iu + 1/2) X)| <= E e^(X/2) = 1) stops the call: that is how a blown-up
Riccati solve shows itself. A maturity costs about 0.1 s at 200 Adams steps.

Checks, all in `tests/test_ssr.py`:

- Heston: beta against rho nu d sigma_ATM / d v0 from bumped COS prices (Bergomi's recipe,
  independent of the SSR integrals) to 1e-5, the skew against strike bumps to 1e-5, the ATM vol
  against the priced one to 1e-7. The short end is 2.
- Rough Heston at H = 1/2 against the Heston closed form to 2e-6.
- The resolvent identity D psi = int_0^T kappa(s) g(T - s) ds, with the Mittag-Leffler kernel and
  an algebraic-weight quadrature on a spline of g, to 1e-5 at lambda = 2.
- The rough skew against strike bumps of its own prices to 1e-4.
- Short end: R - (H + 3/2) = 0.018, 0.011, 0.0043, 0.0017 at T = 1e-5, 1e-6, 1e-8, 1e-10 for
  H = 0.1, nu = 0.3. The gap shrinks like T^(2H) (ratio 0.39 over two decades against
  100^(-0.2) = 0.40), which is why 1e-4 still reads 1.63.
- As nu -> 0 the ratio goes to `ssr.first_order` with the rough Heston kernel (H + 3/2 when
  lambda = 0), within 2e-4 at nu = 0.001.
- The lifted model's SSR converges to the rough one as factors are added: 0.093, 0.017, 0.004 off
  at 9 days with 10, 40 and 160 factors.

Rough Bergomi is not affine, so its SSR is the Monte Carlo of `nfactor.ssr` with a different
shock. Its curve is xi_t(u) = xi_0(u) exp(eta sqrt(2H) int_0^t (u - s)^(H - 1/2) dW_s - ...),
so a move e in W at time 0 multiplies xi(u) by exp(e eta sqrt(2H) u^(H - 1/2)) and

    beta(T) = (rho / sqrt(xi(0))) d/de sigma_ATM(T; shocked curve) at e = 0

`rbergomi.shock` builds that curve. The kernel is infinite at u = 0, so on the left-point grid
the factor uses the cell average of u^(H - 1/2) over [t_i, t_i + dt]; the cells integrate the
kernel exactly (tested to 1e-12). `rbergomi.ssr` keeps the two control variates of the OU case
(eta = 0 for the skew, eta scaled by 1e-3 for the first-order part, swapped for
`rbergomi.ssr_parts`, the analytic first-order beta and skew for any curve, with the
(u - t)^(H - 1/2) inner integral done exactly cell by cell). On a flat curve the first order is
H + 3/2 at every maturity and the skew is rho eta sqrt(2H) T^(H - 1/2) / (2 (H + 1/2) (H + 3/2)).
At eta = 0.03 the Monte Carlo ratio matches first order to 2e-3; at eta = 1 two seeds of 40,000
paths agree to 5% on the ratio and 2% on beta.

`examples/spx_ssr_rough.py` fits both models to ten SPX expiries from 9 days to a year on each
cached close (rough Heston with its forward variance curve by `calibrate_xi`, rough Bergomi with
`calibrate_curve`), then computes the exact rough Heston SSR and 6 seeds of 50,000 paths and 256
steps for rough Bergomi. The run takes about 12 minutes.

| days | 9 | 30 | 93 | 184 | 365 |
|---|---|---|---|---|---|
| market SSR, 1 year | 1.72 | 1.63 | 1.58 | 1.53 | 1.27 |
| market SSR, 2 years | 1.76 | 1.68 | 1.74 | 1.70 | 1.60 |
| rough Heston, 6 Nov (H 0.32) | 1.82 | 1.83 | 1.80 | 1.71 | 1.57 |
| rough Bergomi, 6 Nov (H 0.105) | 1.70 | 1.72 | 1.76 | 1.78 | 1.83 |
| rough Heston, 13 Nov (H 0.45) | 1.87 | 2.09 | 2.02 | 1.90 | 1.69 |
| rough Bergomi, 13 Nov (H 0.110) | 1.71 | 1.74 | 1.87 | 1.99 | 2.17 |
| rough Heston, 17 Nov (H 0.25) | 1.73 | 1.81 | 1.85 | 1.79 | 1.70 |
| rough Bergomi, 17 Nov (H 0.129) | 1.69 | 1.67 | 1.65 | 1.64 | 1.68 |
| rough Bergomi first order, 17 Nov | 1.63 | 1.57 | 1.50 | 1.48 | 1.51 |

Rough Bergomi standard errors are 0.02 to 0.11, growing with maturity. Rough Bergomi fits all
three closes to 0.30 to 0.39 vol points with H between 0.105 and 0.129. Rough Heston is much
less stable: H comes out at 0.32, 0.45 and 0.25, and its SSR follows H (2.0 to 2.1 from one to
three months on 13 Nov, where the fit is nearly Markov). On 17 Nov rough Bergomi is flat at
1.64 to 1.69 and within 0.1 of the 2-year market ratio at every maturity; on 6 and 13 Nov it
rises with maturity, to 1.83 and 2.17 at a year, where the market falls. The exact ratio sits
0.06 to 0.17 above first order on 17 Nov, the same sign as the 0.2 to 0.65 gap of the OU models
at their much larger vol of vol.

The right panel is Friz and Gatheral's point that the SSR depends on the forward variance curve
and not only on the dynamics: the 17 Nov rough Heston parameters on a flat curve at the fitted
one-year level, on a curve rising linearly from 0.6 to 1.4 times that level over the year, and
on the mirror image. The rising curve lifts the 30 to 60 day ratio from 1.83 to 1.95, the
falling one drops it to 1.77, and the fitted stepped curve makes the ratio wiggle between 1.72
and 1.85 where its steps sit. A model fitted on two days with identical parameters and
different curves would show different SSRs, so part of the day-to-day change in the table is
the curve.

![SSR in rough models](docs/spx_ssr_rough.png)

### Realized volatility from daily bars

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

![Realized vol estimators and HAR forecasts](docs/spx_har.png)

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

### HAR forecasts against VIX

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

### Variance swaps from the strip, and the premium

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

![Variance swap strip and the variance risk premium](docs/spx_vrp.png)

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

### Differential machine learning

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

![Differential machine learning](docs/dml.png)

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

### Deep hedging with transaction costs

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

![Deep hedging](docs/deep_hedging.png)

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

### Neural calibration of rough Bergomi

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

![Neural calibration](docs/neural_calibration.png)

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

### Local-stochastic volatility by the particle method

Local vol reprices every vanilla but has the wrong dynamics (its forward smile flattens),
and Heston has sensible dynamics but cannot fit a short-dated equity smile. LSV multiplies
a Heston variance by a leverage function,

    dX = -1/2 L(t, X)^2 V dt + L(t, X) sqrt(V) dW,   X = log(F_t / F_0),

and by Gyongy's theorem the model has the market's marginals when
L(t, k)^2 E[V_t | X_t = k] = sigma_Dup(t, k)^2. The conditional expectation depends on the
law of the process being calibrated, so this is a McKean-Vlasov SDE. Guyon and
Henry-Labordere (2011) simulate N particles forward and replace E[V_t | X_t = k] at each
step by a kernel regression across the particles. Calibration and pricing then cost one
simulation each. A mixing fraction (the share of the Heston vol of vol kept) moves the
model from pure local vol at 0 to Heston plus a small correction at 1, with the same
vanillas all along.

`lsv.py` uses a quartic kernel with bandwidth 1.5 sd(X_t) N^(-1/5), evaluated at 81 points
between the 0.1% and 99.9% quantiles of the particles. The particles are sorted once per
step and each grid point only touches the ones inside its window, so a step costs about
two passes over the particles. The variance moves by Andersen's QE step, and X by the
central scheme with the leverage frozen at the start of the step: the Brownian increment
driving V is recovered as (V_{n+1} - V_n - kappa (theta - Vbar) dt) / xi. Prices come from
a second simulation with the stored leverage, so the calibration noise is independent of
the pricing noise.

The first version also stored L on the 81-point kernel grid. On SPY that put the
up-and-out call at zero vol of vol 0.10 below the local vol PDE (4 standard errors). The
conditional variance is smooth, but the short-dated SPY local vol is not (66% at k = -0.1
against 14% at the money on day one), and linear interpolation of L between 81 nodes
missed it. Now E[V | X] stays on the kernel grid and the local vol is evaluated on 401
points, which brought the same price to 12.24 against 12.25 for a plain local vol Monte
Carlo and 12.23 for the PDE.

A Heston surface is the natural target for checking the method, since at mixing 1 the
leverage should come out as 1. Its local variance is E[V_T | x_T = k] by the same theorem,
and `Heston.local_variance` computes it from two Fourier integrals,

    sigma_loc^2(T, k) = int Re[e^{-iuk} psi(u)] du / int Re[e^{-iuk} phi(u)] du,
    psi(u) = E[V_T e^{iu x_T}] = -2 d_T phi(u) / (u^2 + iu),

because the generator applied to e^{iux} is -1/2 V (iu + u^2) e^{iux}. With
phi = exp(C + D v0), d_T phi = phi (kappa theta D + v0 D') and D' comes straight from the
Riccati equation. It matches Dupire on COS prices to 1e-3 at 6 months and 2 years. At 1.5
days the price finite differences are the worse of the two (a 2e-3 strike step against a
1.3% standard deviation). Accuracy goes where the density drops below about 1e-8, since
both integrals become small and oscillatory.

The tests check the kernel against its bias formula: for a local constant regression of
x^2 on a normal x the bias is h^2 mu_2 (m''/2 + m' f'/f) = h^2 (1 - 2 x^2) / 7, and the
estimate matches it to 2e-3 where the raw error is up to 8e-3. Other tests: an SSVI
surface is repriced within 0.25 vol points at 6 months for mixing 0, 0.5 and 1; on a
Heston target the leverage is within 3% of 1 inside 1.5 standard deviations and a daily
up-and-out call matches pure Heston Monte Carlo; with no vol of vol the same barrier
matches the local vol PDE.

![LSV mixing](docs/lsv_mixing.png)

`examples/lsv_mixing.py` calibrates five LSV models to one Heston surface (v0 = theta =
0.04, kappa 1.5, vol of vol 0.8, rho -0.7) with 200,000 particles at four steps a day and
prices one-year barriers with daily fixings on 400,000 fresh paths. Every model reprices
the 1-year 0.74, 1 and 1.22 strikes within 0.08 vol points. Standard errors are 0.0001 or
less on the options and 0.0008 on the digitals:

| product | mixing 0 | 0.25 | 0.5 | 0.75 | 1 | pure Heston | local vol PDE |
|---|---|---|---|---|---|---|---|
| up-and-out call K = 1, U = 1.2 | 0.0377 | 0.0389 | 0.0405 | 0.0418 | 0.0426 | 0.0425 | 0.0377 |
| down-and-out put K = 1, L = 0.8 | 0.0109 | 0.0103 | 0.0100 | 0.0099 | 0.0101 | 0.0101 | 0.0108 |
| double no-touch 0.85 / 1.15 | 0.4297 | 0.4375 | 0.4648 | 0.4956 | 0.5236 | 0.5213 | 0.4308 |
| one-touch 0.85 | 0.3259 | 0.3291 | 0.3279 | 0.3234 | 0.3170 | 0.3184 | 0.3256 |

Both ends land on independent prices: mixing 0 on the PDE and mixing 1 on Heston, each
within two standard errors. In between, the vanillas are fixed and the double no-touch
still moves by 22% and the up-and-out by 13%. Local vol is the cheap end for both. The
forward smile below explains it: six months out, local vol leaves a higher at-the-money
vol than Heston (16.57% against 14.20%), so more paths reach a barrier in the second half
of the year. The one-touch moves by only 3% and turns over, since a touch at 0.85 is a
question about the downside, where the two models agree more.

The right panel is the forward smile, the implied vol of (S(1y) / S(6m) - K)+. The 90-110
forward skew grows from 4.24 vol points under local vol to 5.79 at mixing 1 (5.74 for
pure Heston), and forward ATM vol falls from 16.57% to 14.20%. That is the textbook
weakness of local vol in numbers: today's skew is a statement about spot dependence, so
six months later the smile has spent itself and a cliquet priced under local vol is
priced on a flatter, higher forward smile.

![SPY LSV](docs/spy_lsv.png)

`examples/spy_lsv.py` does the same on the 29 January 2027 SPY expiry (83 days, 59 daily
fixings) from the 7 November close. The target is the eSSVI fit to 20 expiries, the base
is Heston fitted to the same expiries past two weeks (v0 0.060, kappa 8.6, theta 0.050,
vol of vol 2.20, rho -0.76), and the barriers need 32 steps a day: a plain local vol
Monte Carlo gives 12.18 for the up-and-out at 8 steps a day and 12.27 at 32, against
12.23 for the PDE, while the vanillas had converged at 8. Pure Heston misses the smile by
up to 1.34 vol points; every LSV model reprices 23 strikes from 640 to 838 within 0.12
(within 0.01 at mixing 0, the extra 0.1 on the downside at higher mixing being particle
and time-step bias). Prices in dollars, standard errors 0.001 on the digital and 0.03 or
less on the options:

| product | mixing 0 | 0.25 | 0.5 | 0.75 | 1 | pure Heston | local vol PDE |
|---|---|---|---|---|---|---|---|
| double no-touch 90/110 | 0.621 | 0.625 | 0.638 | 0.653 | 0.668 | 0.641 | 0.621 |
| up-and-out call K = S, U = 1.08 S | 12.200 | 12.802 | 13.843 | 14.673 | 15.216 | 13.593 | 12.229 |
| down-and-out put K = S, L = 0.9 S | 2.332 | 2.145 | 2.022 | 1.945 | 1.944 | 2.478 | 2.308 |

On the same smile the up-and-out call is worth 25% more at mixing 1 than under local vol
and the down-and-out put 17% less. The left panel shows how the work is shared: at mixing 0.5
the leverage on day 9 is around 3 below 700 and close to 1 just above the money, so on
the short end the local part still carries most of the skew. By expiry the leverage is
between 0.5 and 1 at every strike, because the fitted Heston variance (theta = 0.050) sits
well above the three-month local variance near the money. Pure Heston is not a fair comparison
on its own: its up-and-out lands near mixing 0.5 by accident, and its down-and-out put is
above every calibrated model because its smile is wrong at the put strike. The choice of
mixing fraction is a view on forward skew, and the market quotes no vanilla that settles
it; FX desks set it from quoted one-touches and double no-touches.

One calibration with 200,000 particles over 1,888 steps takes 40 to 70 seconds in numpy
and 2.7 seconds in the C++ core.

### LSV in the C++ core, and a conditional estimator for E[V | X]

![SPY LSV, kernel against conditional](docs/spy_lsv_fast.png)

The particle calibration also runs in the C++ core (`cpp/src/lsv.cpp`), through
`lsv.calibrate(..., backend="cpp")` and `lsv.paths(..., backend="cpp")`. Each step has two
phases separated by a `std::barrier`. First every thread regresses V on X over its own
chunks of 4,096 particles, and the barrier's completion function sums the chunk
accumulators and builds the leverage row. Then the threads move their particles and collect
what the next step needs: mean and variance per chunk (merged with Chan's pairwise update),
and the particles beyond the previous step's 0.2% quantiles, from which the 0.1% quantiles
that bound the regression grid are selected exactly. If too few particles cross a
threshold, that step falls back to a selection over all of them. Each chunk owns its random
stream and the accumulators are summed in chunk order, so one thread and five threads give
the same bits (a test checks it). The local variance comes in as a table, one row per step
on a uniform strike grid, so the C++ side never calls back into Python.

On the 83-day SPY expiry from the 7 November snapshot at 32 steps a day (1,888 steps), with
200,000 particles:

| | kernel | conditional |
|---|---|---|
| numpy | 65.0 s | |
| C++, 1 thread | 12.7 s | 21.5 s |
| C++, 16 threads | 2.7 s | 3.9 s |

`build/bench_lsv` times the same loop on a synthetic surface. The first working version
took 57.3 ns per particle step on one thread for the kernel and 103 ns for the conditional
estimator. Drawing the QE normal from the ziggurat instead of inverting a uniform took the
kernel to 55.1, and `nth_element` instead of `partial_sort_copy` for the chunk tails to
51.6. The threshold filter above, a stored reciprocal in the grid lookups, fewer divisions
in the QE step and `sqrt(s * s + h * h)` instead of `std::hypot` then brought it to 34.1
(conditional: 65.9).

The kernel is the part with a free parameter. Muguruza (2019, "Not so particular about
calibration") removes it. Given the variance path over one step, the log-spot increment of
the scheme is Gaussian,

    X(t + dt) = mu + s Z,   mu = X(t) - 1/2 L^2 vbar dt + L rho dW_v,
                            s = L sqrt((1 - rho^2) vbar dt),

with dW_v backed out of the QE variance step. The density of X(t + dt) is then the average
of the particles' Gaussian densities, and

    E[V | X = k] = sum_i V_i phi((k - mu_i) / s_i) / s_i  /  sum_i phi((k - mu_i) / s_i) / s_i

has an unbiased numerator and denominator and no bandwidth. A test draws V from a gamma law
and X given V from N(0, V), where V given X = k is generalized inverse Gaussian with a
closed-form mean, and the estimator matches it to 0.5%. With Feller satisfied it reprices a
flat local vol as well as the kernel does.

It fails on SPY. The fitted Heston base has a Feller ratio 2 kappa theta / xi^2 of 0.18, so
many particles sit near zero variance with a tiny s, and the weights 1/s are heavy-tailed.
The sums are right on average, but a typical sample misses the spikes, overstates
E[V | X] and understates the leverage: the vanillas come out 0.85 to 1.15 vol points low
(green, right). Flooring the width at sqrt(s^2 + (0.1 h)^2), with h the kernel bandwidth,
fixes it. That floor is a Gaussian kernel of width 0.1 h applied to the conditional density
instead of to the particles, so the estimator keeps the conditioning and takes on a tenth
of the kernel's smoothing. `estimator="conditional"` uses it by default (`smooth=0.1`;
`smooth=0` is Muguruza's estimator).

With the floor, both estimators reprice the 90% to 104% strikes within 0.07 vol points at
200,000 particles. The difference shows in the barrier (left). The kernel's up-and-out call
moves from 15.36 at 25,000 particles to 15.19 at 400,000, as its O(h^2) bias shrinks with
h proportional to n^(-1/5). The conditional estimator prices it between 15.10 and 15.13 at
every size. The spread across calibration seeds is about the same for both (0.117 and 0.130
dollars at 25,000 particles, 0.033 and 0.036 at 400,000). What the conditioning removes is
the drift: its price does not move with the particle count, and the kernel's is still moving
toward it at 400,000.

### LSV on a rough Bergomi base

![SPY LSV on a Heston and a rough Bergomi base](docs/spy_rough_lsv.png)

`rlsv.py` runs the same particle calibration with rough Bergomi as the stochastic part:

    dX = -1/2 L(t, X)^2 V dt + L(t, X) sqrt(V) dZ,
    V(t) = xi(t) exp(eta Y(t) - 1/2 eta^2 Var Y(t)),   Y(t) = sqrt(2H) int_0^t (t - s)^(H - 1/2) dW(s).

The variance never depends on the leverage, which is what makes a non-Markov base workable.
With the hybrid scheme (Bennedsen, Lunde and Pakkanen) the whole variance path is drawn up
front, by FFT convolution per chunk of 20,000 paths and stored in float32, and the particles
then march through it. Given that path, the Euler step for X is Gaussian with mean
X - 1/2 L^2 V dt + rho L sqrt(V) dW and variance (1 - rho^2) L^2 V dt, so Muguruza's
conditional estimator carries over without change (his paper calibrates a rough LSV model the
same way). The cost is memory: steps times particles. A 32-steps-a-day calibration of the
83-day SPY expiry with 200,000 particles would need 4 GB.

`rlsv.lift(H, n, T)` replaces the kernel with n exponentials, Y = sum_j c_j Z_j with
dZ_j = -x_j Z_j dt + dW, using the L2-optimal nodes and weights already fitted for lifted
rough Heston (Bayer and Breneis). The lifted model is Markov in (X, Z_1..Z_n) and simulated
exactly: over one step, dW and the n integrals int e^(-x_j (t + dt - s)) dW(s) are jointly
Gaussian with covariance dt, (1 - e^(-x_j dt)) / x_j and (1 - e^(-(x_j + x_k) dt)) / (x_j +
x_k), and Var Y(t) = c' G(t) c is known in closed form, so E[V(t)] = xi(t) holds with no
discretisation error. Its memory is n numbers per particle, and it runs in the C++ core:
`cpp/src/lsv.cpp` is now a template over the model, with the Heston QE step and the lifted
step as the two policies, so both share the barrier-synchronised regression.

```python
from vollab import rlsv
from vollab.rbergomi import RoughBergomi

m = RoughBergomi(0.035, eta=1.6, H=0.1, rho=-0.8)
lf = rlsv.lift(m.H, 8, 0.5)  # 8 exponentials, L2-optimal on [0, 0.5]
lev = rlsv.calibrate(m, lv, 0.5, 400, 200_000, estimator="conditional", lf=lf, backend="cpp")
x = rlsv.paths(m, lev, 400_000, every=4, lf=lf, backend="cpp")
rlsv.calibrate(m, lv, 0.5, 100, 60_000)  # hybrid scheme, numpy, uniform grid
```

Checks (`tests/test_rlsv.py`, `cpp/tests/test_lsv.cpp`): fed its own Dupire local variance,
E[V | X = x] estimated from 200,000 independent `rbergomi.simulate` paths (Gyongy), the
calibrated leverage has mean deviation from 1 under 0.01 and RMS under 0.03, and the
up-and-out call matches plain rough Bergomi within 4 standard errors. With eta = 0 the
up-and-out lands on the local-vol PDE. The lifted drivers match E[V] = xi, E[V^2] = xi^2
exp(eta^2 Var Y) to 1% and the cross moment E[V(t + dt) dW(t)] = xi eta sum_j c_j (1 -
e^(-x_j dt)) / x_j within 4 standard errors. Without leverage the rough base sits 1 to 3 vol
points under the SSVI target; with it, numpy and C++ reprice the smile within 0.3 vol points
and the forward stays a martingale. A deterministic variance gives leverage 1 to 1e-12 in
C++, and one thread or four give the same bits.

`python examples/spy_rough_lsv.py` (about 5 minutes with the C++ core) fits rough Bergomi to
the SPY short end of 7 November (H 0.110, eta 2.96, rho -0.90, xi from the eSSVI variance
swap curve) and Heston to the same surface (v0 0.060, kappa 8.6, theta 0.050, xi 2.20, rho
-0.76), then calibrates LSV on each base to the same eSSVI local vol at mixing fractions 0 to
1 (vol of vol scaled by the fraction) and prices three products on the 83-day expiry with
daily fixings.

The 8-factor lift misses Var Y(T) by 0.39%. Against the hybrid scheme, on the full rough base
at 4 steps a day with 100,000 particles:

| base | 90 / 95 / 100 / 104% vanilla error (vol pts) | up-and-out | down-and-out | fwd-start vol | time |
|---|---|---|---|---|---|
| hybrid, numpy | -0.04 / +0.07 / +0.22 / +0.37 | 14.480 (0.028) | 1.969 (0.012) | 14.24 | 59.7 s |
| 2-factor lift, C++ | +0.09 / +0.15 / +0.21 / +0.24 | 14.504 (0.028) | 1.833 (0.012) | 14.36 | 1.1 s |
| 4-factor lift, C++ | +0.06 / +0.16 / +0.30 / +0.41 | 14.493 (0.028) | 1.931 (0.012) | 14.35 | 1.4 s |
| 8-factor lift, C++ | +0.09 / +0.19 / +0.35 / +0.46 | 14.465 (0.028) | 1.996 (0.012) | 14.36 | 2.0 s |

The up-and-out does not tell the schemes apart. The down-and-out put does: two factors are 0.14
below the hybrid, eight are 0.03 above, within two combined standard errors. At 4 steps a day
the call wing is 0.4 vol points rich under both schemes, so that error is the step size, not
the lift: at 32 steps a day it goes away.

At 32 steps a day (2,656 steps), 200,000 particles and 400,000 pricing paths:

| fraction | up-and-out, Heston | up-and-out, rough | down-and-out, Heston | down-and-out, rough | fwd vol, Heston | fwd vol, rough |
|---|---|---|---|---|---|---|
| 0 | 12.008 | 11.986 | 2.244 | 2.227 | 17.57 | 17.54 |
| 0.25 | 12.479 | 12.334 | 2.081 | 1.995 | 17.12 | 17.09 |
| 0.5 | 13.481 | 12.993 | 1.966 | 1.827 | 16.38 | 16.36 |
| 0.75 | 14.439 | 13.931 | 1.890 | 1.743 | 15.52 | 15.31 |
| 1 | 15.071 | 14.831 | 1.868 | 1.808 | 14.69 | 14.06 |

Standard errors are 0.026 to 0.029 on the up-and-out and 0.011 to 0.013 on the down-and-out.
Every row reprices the four strikes within 0.11 vol points. At fraction 0 both bases reduce
to the same local vol model and agree within one combined standard error; from there they part. The
rough base prices the up-and-out up to 0.51 lower (at fraction 0.75) and the down-and-out up
to 0.15 lower, and at full mixing its forward-start ATM vol is 0.6 points lower. Its
down-and-out is not monotone: 1.743 at 0.75 and 1.808 at 1, a gap of four standard errors.
Three more calibration seeds at fractions 0.625, 0.75, 0.875 and 1 give means of 1.766, 1.743,
1.762 and 1.823 with a spread of about 0.01 per fraction, so the minimum is in the model, not
the noise. A
Heston LSV calibration takes 5.5 to 7.6 s and a rough one 17 to 19 s on 16 threads, pricing
included.

`build/bench_lsv` (1,888 steps, 200,000 particles, conditional estimator) first gave 116 ns
per particle step on one thread for 8 factors and 86 for 4, against 66 for Heston. That
version multiplied n + 1 normals by a dense (n + 1)-square root of the step covariance from
an eigendecomposition. The section below replaces it with a pivoted Cholesky factor.

### LSV follow-ups: a sparse lifted step, fused barrier Greeks, one-touch targets

![SPY one-touches under LSV](docs/spy_lsv_touch.png)

**A cheaper lifted step.** The step covariance of (dW, dZ_1, ..., dZ_n) is close to
singular: at 32 steps a day the slow factors move with dW almost one for one (correlation
1.000 for the first three of eight on SPY's H = 0.11), while the fast ones are nearly
independent of everything. Truncating the eigendecomposition throws away the small
eigenvalues, and those carry the fast factors. A pivoted Cholesky factor that picks the
coordinate with the largest remaining variance relative to its own variance, and stops when
every remaining coordinate is below 1e-12 of its own variance, keeps each coordinate's
variance and correlations exact to 1e-12 whatever its scale. `rlsv.pivoted_cholesky`
returns the factor with rows in the original order: the row pivoted j-th has j + 1 nonzeros,
dW is pivoted first and needs one normal, and the C++ stepper reads each row's length from
its trailing zeros, so any root still works and a dense one costs what it did before. On the
SPY lift the factor has rank 8 of 9 at 32 steps a day and 44 multiply-adds instead of 81.
Measured with `build/bench_lsv`, old code and new on the same machine and the same synthetic
geometric lift:

| | old, dense root | new, dense root | new, pivoted root |
|---|---|---|---|
| 4 factors, 1 thread | 86.6 ns | 88.0 ns | 79.4 ns |
| 8 factors, 1 thread | 115.9 ns | 116.9 ns | 97.9 ns |
| 8 factors, 16 threads | 20.0 ns | 17.1 ns | 14.8 ns |

That is 16% at 8 factors, not the factor of two the multiply count suggests: the Gaussian
regression of the conditional estimator costs about 30 ns more per step than the kernel one
(Heston's conditional step is 67 ns against 35), and the ten normals and the exponential do not
shrink. The rough LSV tests now run both a triangular and a rotated dense root through the
same Black-Scholes repricing check.

**Fused calibration and pricing.** The particles that calibrate the leverage are already a
full LSV simulation, so `lsv.calibrate(..., monitor=k, carry=r - q)` (and the same in
`rlsv`) records each particle's terminal log-spot and its running minimum and maximum over
the fixings every k steps. Because the C++ calibration and `paths` draw from the same
chunked streams in the same order, the watched particles are bit for bit the paths
`paths` produces with the calibration seed (a gtest and two Python tests check this for
both bases and both backends). One pass prices every single and double barrier, one-touch
and vanilla on the expiry, and a Greek by bump and recalibration reuses the random numbers
exactly. On the SPY 83-day surface, rough Bergomi base at mixing 0.75, 32 steps a day,
200,000 particles, four seeds each:

| | value | delta | gamma | vega per vol point |
|---|---|---|---|---|
| down-and-out put (K = S, 0.9 S), common seeds | 1.755 (0.019) | 0.01590 (0.00077) | -0.00085 (0.00032) | -0.1020 (0.0021) |
| same, independent seeds | | 0.01610 (0.00258) | -0.00113 (0.00078) | -0.1071 (0.0080) |
| one-touch at 0.95 S, common seeds | 0.3980 (0.0014) | -0.01071 (0.00008) | 0.00012 (0.00001) | 0.01669 (0.00023) |
| same, independent seeds | | -0.01073 (0.00010) | 0.00013 (0.00008) | 0.01562 (0.00047) |

Numbers in brackets are the standard deviation across seeds. Spot is bumped by 1% sticky
strike (the local variance at a fixed dollar strike stays put, so lv(t, k) becomes
lv(t, k + ln 1.01)) and vol by a parallel 1 point shift of the implied surface before the
local vol is rebuilt. Common seeds cut the spread of the down-and-out delta by 3.4 times,
its gamma by 2.4 and its vega by 3.8. A fused price agrees with fresh paths on another
seed within 4 standard errors, so the McKean-Vlasov coupling between particles does not
show at 200,000.

**Mixing fraction against vanna-volga one-touches.** There is no free source of equity
barrier quotes, so the target is the FX convention: Castagna-Mercurio vanna-volga on the
25 delta put, ATM and 25 delta call of the 83-day eSSVI slice, with the market survival
weights (vanna weight gamma, volga weight 0.5 + 0.5 gamma) of Bossens, Rayee, Skantzos and
Deelstra, daily fixings by the Broadie-Glasserman-Kou shift. It does not work at this
expiry. The vanna-volga touch probabilities from 91% down are flat to rising (0.265 at 91,
0.266 at 89) and at 85% they are 5 times Black-Scholes, which no arbitrage-free model
gives. Fitting on the barriers with survival gamma of at least 0.6 (the range where the
earlier SPY study validated the weights), the RMSE is 5.3 probability points at fraction 0
for a Heston base and 5.4 for a rough one and only rises with the fraction, so the fit sits
on the boundary. On the fitted barriers mixing moves the touch probabilities by 1 to 4
points, less than the vanna-volga error. The study does say what mixing does to one-touches: more vol of vol
lowers every touch probability, most on the upside, where the 107% touch goes from 0.361
under local vol to 0.283 (Heston) and 0.288 (rough) at full mixing.

**A floor from the conditional widths.** The Rao-Blackwellised estimator needs a floor on
each particle's Gaussian width when Feller fails. The floor so far was a multiple of the
Silverman bandwidth of x; `floor="width"` makes it a multiple of the RMS conditional width
of that step instead. On the SPY Heston parameters (Feller ratio 0.18) with their own
Heston local variance as target, so that the exact leverage is 1, at 8 steps a day and
200,000 particles (`examples/lsv_floor.py`):

| multiplier | Silverman RMS | worst slice | mean | width RMS | worst slice | mean |
|---|---|---|---|---|---|---|
| 0.05 | 0.0148 | 0.0236 | +0.0001 | 0.0180 | 0.0340 | -0.0020 |
| 0.1 | 0.0127 | 0.0219 | +0.0002 | 0.0164 | 0.0258 | +0.0003 |
| 0.2 | 0.0111 | 0.0204 | -0.0001 | 0.0145 | 0.0254 | +0.0007 |
| 0.4 | 0.0101 | 0.0192 | +0.0009 | 0.0132 | 0.0222 | +0.0002 |
| 0.8 | 0.0170 | 0.0270 | +0.0050 | 0.0116 | 0.0212 | -0.0007 |

RMS and mean are of L - 1 on 21 points within 1.5 sd at five slices, over two seeds.

The width floor loses: its best RMS is 0.0116 at a multiplier of 0.8, against 0.0101 for
the Silverman floor at 0.4. Both rules are unbiased within the noise at those settings (mean of
L - 1 under 0.001), so the difference is variance; at 0.8 the Silverman floor starts to
oversmooth and its mean drifts to +0.005. The RMS conditional width scales
like the square root of the step, which at 8 steps a day is several times smaller than the
Silverman bandwidth for most of the expiry, and a floor that small lets a few low-variance particles dominate the
weights. The default stays Silverman; its multiplier of 0.1 gives 0.0127 and 0.4 would be
better on this case.

### Discrete dividends and implied borrow

![discrete dividends](docs/dividends.png)

Single stocks pay cash dividends on known dates, and their options are American, so the
continuous yield used everywhere else in this repo is the wrong model for them. The
model in `dividends.py` is the one practitioners mean by "spot model": the stock is
lognormal between ex-dates and drops by D at each one (by all of S if S < D, so it never
goes negative). Three ways to price it:

- `european` integrates the BS price after the last dividend against the lognormal law
  at each earlier ex-date with Gauss-Hermite (the Haug, Haug and Lewis recursion), one
  nested level per dividend. Without dividends it is BS to 1e-13, it satisfies parity to
  1e-10, and it matches 400,000 exact Monte Carlo paths within 4 standard errors.
- `price` is a trinomial lattice on a fixed log grid. Each stretch between events (ex-dates,
  Bermudan dates) gets its own time step, so every event lands exactly on a step, and the
  branch probabilities are solved so the step is an exact martingale with the right
  variance. At an ex-date the values after the dividend are put on a cubic spline in S
  (with the S = 0 value as an extra knot) and read off at S - D. The step just before
  each ex-date is replaced by an exact one-period lognormal expectation of
  max(spline(S - D), exercise), on 161 points, which is Broadie and Detemple's trick of
  smoothing the kink at expiry applied to the exercise kink at every ex-date.
- `lsm.DividendGBM` runs Longstaff-Schwartz with Andersen and Broadie's dual bound on the
  same model, so the lattice gets an independent check.

The lattice took a few tries. A CRR tree with Vellekoop and Nieuwenhuis's interpolation
at the ex-dates has two problems. Linear interpolation costs h^2 gamma / 8 per dividend
(2e-3 on the benchmark below at 3,200 steps), which cubic splines remove. The worse
problem is that a uniform grid has to round each ex-date to a step: the error then
swung between -0.001 and +0.010 from 200 to 260 steps, and Richardson extrapolation made
it worse. With the dates on the grid calls converge smoothly (2e-4 at 100 steps, 1e-5 at
400), and the pre-ex smoothing accounts for a factor of 10 of that. American puts keep the
usual first-order bias from the exercise boundary, 9e-4 at 400 steps on a 165 stock.

Cosma, Galluccio, Pederzoli and Scaillet (2020) quote 7.180, 18.526 and 34.033 for a 3-year
American call (K = 100, r = 5%, sigma = 20%, 2.00 paid at the end of each year) from a
10,000-step tree, and 18.213 if the dividends are replaced by a 1.3% yield. The lattice
gives 7.181, 18.527 and 34.034 at 400 steps in 11 ms each, and the yield number comes back
as 18.2128 from the CRR tree. That call is never exercised early: a dividend of 2 is worth
less than a year of interest on the strike (100 (1 - e^-0.05) = 4.88), so the American
price equals the European one, which the integral gives as 18.5272. The quoted 18.526 is
therefore 1.2e-3 low, about what a 10,000-step tree misses by. With one dividend of 5 at
six months (S = K = 100, sigma 30%, 1 year) early exercise does matter:

| | lattice | 50-date Bermudan lattice | LSM 95% interval, 50 dates | European |
|---|---|---|---|---|
| call | 11.880 | 11.880 | 11.832 to 11.905 | 11.637 |
| put | 12.252 | 12.229 | 12.217 to 12.235 | 11.636 |

The left panel compares the shortcuts on the 3-year European call. Treating the stock
minus the dividends' PV as lognormal with the same vol (escrowed) is 24 cents cheap at the
money. Scaling the vol by S / (S - PV) overshoots by 22 cents. Bos and Vandermark's split,
which takes each dividend partly off the spot and partly onto the strike in proportion to
its date, is within 1.3 cents everywhere.

**Implied carry from American quotes.** Put-call parity gives the forward for European
options, but listed single-stock options are American, and the forward depends on two
unknowns that parity alone cannot separate: dividends and the stock borrow rate.
`implied_vol` inverts the lattice for each strike (Illinois regula falsi on all strikes at
once, or from a guess when one is given), and `implied_borrow` finds the continuous borrow b that makes the call and put vols
agree on the strikes nearest the forward, given a dividend schedule. `implied_dividend`
does the same for a common scale on every dividend before expiry, with b fixed. On a
synthetic chain priced at 1,600 steps and inverted at 200, both come back within 2e-5 of
the borrow and 5e-4 of the scale. Strikes are weighted by the inverse square of their
combined call and put spread: on real quotes a single strike with a wide put moved the KO
forward by 0.1.

`examples/implied_dividends.py` runs this on XOM and KO from CBOE's delayed quotes, with
Yahoo's dividend history and the Treasury bill curve. The schedule is last year's ex-dates
moved forward by 52 weeks at the latest amount. An earlier version spaced dividends by
the median gap instead, which put KO's next ex-date on 17 December. KO actually goes ex
around 1 December, and the expiries on 4 and 11 December implied 830 to 940 bp of borrow,
which was just the 0.53 dividend landing before them.

Error bars take each strike's parity error as uniform over its combined spread. Two to
six weeks out they reach ±110 bp, so the short end says little about borrow. Past
two months XOM's borrow is between -43 and -1 bp and its dividends come in at 0.87 to
1.00 of 1.03. KO's borrow is 9 to 66 bp with dividends 1.04 to 1.30 times 0.53, and in the
first six weeks KO's December dividend is priced 1.2 to 1.6 times the last one (or the
borrow is that much higher, the two cannot be told apart from one expiry). Borrow
of a few tens of bp is also the size of the gap between T-bill yields and the rate the
options market finances at, so without box spread quotes a 30 bp borrow and a 30 bp rate
basis look the same. The continuous-yield forward (the de-Americanizing used for the SPY
surfaces) is off the dividend-aware forward by up to 0.30 on KO at 218 days, and plain
European parity by up to 0.28 on XOM at 310 days.

### Joint carry fit, box rates and the year-end turn

![carry](docs/carry.png)

The per-expiry numbers above leave three things tangled: dividends, borrow and the rate.
`carry.py` separates them in two steps.

**The rate.** For European options C - P = DF (F - K), so regressing C - P on K across
strikes gives DF as minus the slope: a box spread, the rate at which the options market
lends. `box_rate` runs that regression weighted by the inverse square of the combined
spread and scales the error bar by the residual variance (400 noisy synthetic chains: z-scores
with standard deviation inside 0.85 to 1.15). On the SPXW chain of 13 Nov (31 expiries from
two weeks to ten months) the box rate sits 41 to 65 bp over the bill curve, which is in the
range van Binsbergen, Diamond and Grotteria (2022, Risk-free interest rates) report for SPX
boxes against Treasuries. A smooth Nelson-Siegel curve misses the short end by 20 to 35 bp,
because the curve has a step in it: expiries up to 22 Dec price at about 4.3%, and the first
one after the 24th jumps to 4.8%. That is the year-end turn, the premium for lending across
31 December. `fit_forward_curve` fits piecewise-constant forward rates (linear least squares
on r T) with a bucket for 23 to 31 Dec and gets 4.43% before it, 6.88% across it and 4.67%
to 5.22% after, at half the chi-square of Nelson-Siegel (330 against 701). The fits below
discount at that curve.

**The forwards.** For each expiry, `implied_forward` finds the borrow that makes call and
put lattice vols agree near the money and turns it into a forward. That forward barely
depends on how carry is split, so `fit_forwards` then fits all of them at once:
F(T) = S e^{C(T)} - sum over ex-dates t_j < T of D_j e^{C(T) - C(t_j)}, with C(t) the rate
integral minus a piecewise-constant borrow integral. The unknowns are the dividends, the
borrow per bucket (0 to 3 months, 3 to 6, past 6) and optionally the spot. Each dividend has
a prior at the projected amount (25% sd), the borrow a 200 bp prior, and the problem goes to
Levenberg-Marquardt with an analytic Jacobian (checked against central differences to
1e-7). The covariance is the inverse Gauss-Newton Hessian: on 300 noisy synthetic sets the
z-scores of every parameter have standard deviation between 0.8 and 1.2 and the mean
chi-square is the expected N - p. Since the early-exercise premium depends on where the
dividends sit, `fit_chain` puts the fitted dividends and spot back into the lattice and
repeats. On a synthetic American chain priced by the same lattice the error shrinks about
tenfold per pass and ends at 1e-5 on the dividends and 3e-7 on the borrow.

The spot is free because a quoted spot is not always the one the options were priced off.
Cboe's SPY snapshot from 01:04 UTC on 18 Nov carries an after-hours print of 737.42. The fit
puts the spot at 732.256 +- 0.014, and the official close was 732.44. With the quoted spot,
the gap shows up as a borrow of about 2,200 bp at 13 days, falling like 1/T.

**SPY.** With box-rate discounting and discrete dividends the SPY borrow comes out at
+0.2 +- 3.1, -43 +- 7 and -7 +- 4 bp over the three buckets. The same forwards on bills give
-55, -72 and -85 bp, which is the rate basis again. A continuous yield cannot do this: the
flat yield implied per expiry jumps from 24 bp at 14 days to 196 bp at 31 days, because the
18 December expiry is also an ex-date, and stays at 95 to 300 bp after. Worse, the
de-Americanized forward under a flat yield is off the discrete one by 0.9 to 1.6 dollars
at the seven expiries that share a day with a projected ex-date (every quarterly one from
18 Dec 2026 to 15 Dec 2028) and by under 0.6 elsewhere. On those days an ITM call is
exercised the evening before, and a yield spreads that dividend over the whole life. `surface.smile` and `american_forward` now take a `divs` schedule and
de-Americanize with the lattice (American minus European on the same lattice and vol, so the
discretization error cancels).

**Single names.** On eight dividend payers from 13 Nov, the borrow past six months is +39,
+37, +5, +18, -12, -8, -22 and +7 bp (KO, XOM, JNJ, PG, CVX, PM, MRK, ABBV) on box rates,
roughly centred on zero as it should be for names that are easy to borrow, and -20 to -80 bp
on bills, negative for all eight. Most implied dividends are within one standard error of
last quarter's amount. The exceptions sit at the short end: KO's 30 November dividend comes
in at 0.715 +- 0.032 against the 0.53 actually paid on 1 December, with a front borrow of
-55 bp next to it, the same pull that the per-expiry fit showed; MRK's December dividend is
1.05 +- 0.12 against 0.85. XOM's implied spot is 169.33 against a quote of 170.36 with a
front borrow of +136 bp; both look like a stale stock quote rather than carry, but one
snapshot cannot say which. Each name takes four to ten passes to settle to 1e-4.

### A faster dividend lattice

The carry fit spent nearly all of its 41 minutes inverting the lattice: `implied_borrow`
is a root in b, each step of it inverts a call and a put vol per strike, and each of those
is about ten lattice runs. Two changes, one in the algorithm and one in the code, bring the
example down to 77 seconds with the same printed numbers to the last digit (KO's 30 Nov
dividend 0.715 +- 0.032, SPY's implied spot 732.256 +- 0.014).

Fewer lattice runs. Inside the borrow root the vols barely move from one b to the next, so
`implied_vol` takes the previous answer as a guess: one lattice run there, one more a
Newton step past the root (1.2 times the step a Black-Scholes vega on the escrowed spot
asks for, so the pair brackets the root unless that vega is more than 20% off), and the
usual Illinois iteration inside the bracket. A strike the step fails to bracket falls back
to the full range. The outer root also used to price both ends of its bracket twice,
because brentq evaluates the endpoints again; a cache on b fixes that. On a six-strike
synthetic chain the borrow solve went from 130 lattice runs to 60, and `fit_chain` starts
every pass after the first within 50 bp of the last pass's borrow.

Cheaper lattice runs. `vl_dividend_lattice` is a port of `dividends.price` to C++: the same
event-aligned grid, branch probabilities, not-a-knot cubic spline at each ex-date (a
tridiagonal solve, written to match scipy's `CubicSpline` boundary rows) and 161-point
expectation across the dividend. In that expectation the spline is evaluated at
increasing points for each node, so the interval search is a pointer that only moves
forward. Strikes run in parallel. It agrees with the numpy lattice to 1.5e-15 relative on
calls, puts, Americans, Europeans and Bermudans, and passes the same checks in GoogleTest
(Black-Scholes without dividends, parity with them, the Cosma et al. benchmark, Bermudan
between European and American).

`examples/lattice_speed.py` on this machine, while another job was using several cores:

```
8 strikes, 3 cash dividends, n = 200 steps
backend   lattice, 1 thr     lattice, all     implied borrow
numpy           29.02 ms         29.73 ms          1553.7 ms
cpp              4.26 ms          1.39 ms            87.9 ms
```

On an idle machine an earlier run of the same comparison with six strikes gave 13.2 ms
against 1.54 ms on one thread and 0.52 ms on sixteen, and the borrow solve 1,710 ms before
both changes against 46 ms after.

### Discounting SPY at box rates

![spy discount](docs/spy_discount.png)

The SPY surfaces in this repo are de-Americanized with Treasury bills and a continuous
dividend yield. The box rates read off SPXW parity sit 40 to 65 bp above bills, and SPY
pays quarterly cash dividends, so `examples/spy_discount.py` asks how much each of those
two shortcuts moves the vols. It takes the 17 Nov close (18 Nov 01:04 UTC snapshot), fits
the carry with `fit_chain` on the box curve to get the spot (732.256) and a dividend
schedule, and builds every smile three ways: bills with a yield, box rates with a yield,
box rates with the discrete dividends.

The rate matters at the long end. ATM vol goes up by 0.001 vol points at 8 days, 0.02 at 100
days, 0.06 at 300 days and 0.16 at 794 days; with the dividends switched on as well, the
1-sd put wing ends up 0.13 higher at 395 days and 0.31 at 794. The quoted premium is the
discounted payoff, so a rate higher by dr asks for about dr T more undiscounted value,
around 1% of the price at two years, and the vol scales with it.

Dividends matter at the short end. Up to 24 days, before the 18 Dec ex-date, nothing moves.
The 18 Dec expiry, which is the ex-date, loses 0.41 vol points ATM and 0.33 on the put wing,
the next two 0.23 and 0.15, and from 60 to 100 days the ATM vol is 0.12 to 0.15 lower. Past
120 days the two treatments agree to within 0.08. The forward moves where the yield was
worst: 0.9 to 1.6 dollars (12 to 22 bp) on the seven expiries that share a day with an
ex-date, where a yield spreads a dividend the call holder collects by exercising the evening
before. SVI fits the three versions equally well (median RMSE 0.556, 0.559 and 0.544 vol
points), so the fit itself cannot say which treatment is right; the carry fit can.

### Stochastic rates: Heston-Hull-White

![Heston-Hull-White](docs/hhw.png)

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

### H2: sqrt(v) as a Gaussian state, and Heston-CIR

![H1 against H2 on Heston-Hull-White and Heston-CIR](docs/hybrid_h2.png)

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

### SPX LEAPS: does the rate factor matter out to five years?

![SPX LEAPS fitted by Heston and H2-HW](docs/spx_leaps.png)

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

### Simple variance swaps and Martin's bound

![SVIX and the premium term structure](docs/svix_term.png)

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

### Earnings jumps read off the term structure

![Earnings jumps in the term structure](docs/earnings_term.png)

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

### Implied correlation and dispersion

![COR3M against the correlation that followed](docs/dispersion.png)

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

### Path-dependent volatility

![VIX against past SPX returns](docs/spx_pdv_fit.png)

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

![PDV smiles on SPX and VIX](docs/spx_pdv.png)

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

### Backtesting delta-hedged options on real quotes

![Rolling short straddle books on SPY](docs/spy_backtest.png)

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

## Data

Market data goes into `data/` (gitignored). `chains.fetch_cboe` downloads from
`cdn-api.cboe.com` (no key; quotes are delayed about 15 minutes) and keeps every
snapshot under its quote time. `rates.bill_curve` downloads the Treasury's daily
bill-rate CSV for the year. `history.fetch_history` downloads CBOE's daily close
history for an index (SPX from 1975, VIX from 1990) and caches it for 12 hours.
`realized.fetch_bars` downloads daily open, high, low and close from Yahoo's chart API
(no key) into `data/yahoo` and drops the bar of a session that is still open.
`history.fetch_dividends` takes ten years of ex-dates and amounts from the same API.
`correlation.fetch_holdings` caches State Street's daily SPY holdings file in
`data/ssga`, and `earnings.announcements` caches SEC submissions in `data/sec` (it needs
`SEC_USER_AGENT` set to a name and email, as SEC asks of automated clients). COR3M comes
through `history.fetch_history`. `fetch_cboe("_SPX")` and `fetch_cboe("_VIX")` cache the index option chains (the SPX
one is about 14 MB), and `vixopt.settlements` caches CFE's daily settlement CSV. Tests use small trimmed copies in `tests/data/` and
never touch the network.

## License

MIT
