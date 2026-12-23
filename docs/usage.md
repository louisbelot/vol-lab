# Usage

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
Yahoo (cached under `data/yahoo`), print the tables below and draw `docs/img/spx_har.png` and
`docs/img/spx_vrp.png` in under a minute.
`python examples/dml.py` (about 10 minutes, 300 network fits) and
`python examples/deep_hedging.py` (about half an hour, four trainings) print the tables
below and draw `docs/img/dml.png` and `docs/img/deep_hedging.png`.
`python examples/neural_calibration.py` needs the C++ core and a cached SPY snapshot. The
first run simulates the training and test smiles (15 minutes, kept under `data/`); after
that it trains for 5 minutes, runs the calibrations and draws `docs/img/neural_calibration.png`,
about 8 minutes in all.
`python examples/lsv_mixing.py` (about 7 minutes) and `python examples/spy_lsv.py`
(about 10 minutes, a cached SPY snapshot) print the LSV tables below and draw
`docs/img/lsv_mixing.png` and `docs/img/spy_lsv.png`.
`python examples/spy_lsv_fast.py` needs the C++ core and the 7 November SPY snapshot; it
times the calibration, prices the barrier over 66 calibrations and draws
`docs/img/spy_lsv_fast.png` (about 10 minutes).
`python examples/spy_rough_lsv.py` (same snapshot, C++ core, about 5 minutes) compares LSV on
Heston and rough Bergomi bases and draws `docs/img/spy_rough_lsv.png`.
`python examples/spy_lsv_touch.py` (same snapshot, C++ core, about 10 minutes) fits the
mixing fraction to vanna-volga one-touches, times barrier Greeks with and without common
seeds and draws `docs/img/spy_lsv_touch.png`; `python examples/lsv_floor.py` (about a minute)
prints the floor comparison.
`python examples/implied_dividends.py` (about 2.5 minutes) fetches XOM and KO chains,
their dividend history and the bill curve, prints the per-expiry carry table and draws
`docs/img/dividends.png`; other tickers go on the command line.
`python examples/carry_term.py` (77 seconds with the C++ core, 41 minutes without it)
works from the cached 13 and 17 Nov snapshots: SPX box rates, joint carry fits on eight
dividend payers and SPY, and `docs/img/carry.png`. It fetches dividend histories from Yahoo
for names not already under `data/yahoo`.
`python examples/lattice_speed.py` times the dividend lattice and the borrow inversion on
both backends. `python examples/spy_discount.py` (about 2.5 minutes with the C++ core, the
cached 18 Nov SPX and SPY snapshots) prints the table in "Discounting SPY at box rates" and
draws `docs/img/spy_discount.png`.
`python examples/aad_greeks.py` needs the C++ core, prints the Greek tables below and
draws `docs/img/aad_greeks.png` in a few minutes.
`python examples/vix_term.py` needs cached `_SPX` and `_VIX` snapshots
(`chains.fetch_cboe("_SPX")`), downloads the five index closes and the day's VX
settlements, prints the tables below and draws `docs/img/vix_term.png`.
`python examples/spx_vix_joint.py` uses the same cached snapshots, fits four models and
draws `docs/img/spx_vix_joint.png` in about 4.5 minutes with the C++ core.
`python examples/spx_vix_rough2.py` fits rough Bergomi and the two-factor rough Bergomi to
SPX and VIX on every close where both chains are cached and draws `docs/img/spx_vix_rough2.png`
in about 35 minutes. `python examples/spx_vix_markov.py` puts classical one- and two-factor
Bergomi, the two mixtures and the two-factor rough model on the same closes and draws
`docs/img/spx_vix_markov.png` in about 90 minutes. `python examples/spx_vix_fast.py` adds a
fast skew factor to the OU mixture and draws `docs/img/spx_vix_fast.png` in about 40 minutes.
`python examples/spx_ssr.py` measures the skew-stickiness ratio of SPX and of the fitted
models and draws `docs/img/spx_ssr.png` in about 35 minutes; `python examples/spx_vix_k0.py`
profiles the fast factor's rate in about 40 minutes. `python examples/spx_ssr_rough.py` does
the same for rough Heston and rough Bergomi and draws `docs/img/spx_ssr_rough.png` in about 12
minutes.
`python examples/spy_rbergomi_vix.py` adds the VIX smiles to the SPY
curve fit on 6 November and draws `docs/img/spy_rbergomi_vix.png` in about 2 minutes. The SPY
ones take 50 to 80 seconds each, most of it de-Americanizing 5,000 strikes three times
(bid, mid, ask).

---

[All write-ups](README.md) · Next: [Data](data.md)
