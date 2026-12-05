import json
import time
from dataclasses import replace

import numpy as np

from vollab import chains, joint, rates, ssr, surface, varswap, vix, vixopt
from vollab import nfactor as nf

K0 = (20.0, 50.0, 100.0, 250.0)
DELTA = (0.05, 0.95)
BAND_VIX = (0.8, 2.5)
FIT = dict(band=BAND_VIX, rho3_min=0.1, n_steps=96, n_paths=20_000, seed=0)
PRICE = dict(n_steps=128, n_paths=200_000, seed=1)
SKEW = dict(n_steps=128, n_paths=100_000, seed=2)
DAYS = np.array([7, 31, 93])
ARRAYS = ("K", "iv", "iv_bid", "iv_ask", "call_bid", "call_ask")


def session(spx_path, vix_path):
    payload = json.loads(spx_path.read_text())
    close = chains.last_trade(spx_path)
    chain = replace(chains.parse_cboe(payload), time=close)
    curve = rates.bill_curve(close.date(), max_age=np.inf)
    minutes, W = vix.total_variance(vix.strips(payload), close, curve, vix.monthly)
    fv = varswap.ForwardVariance(np.asarray(minutes) / vix.MINUTES_PER_YEAR, np.asarray(W))
    smiles = surface.surface(chain, rate=curve)
    spx = [min(smiles, key=lambda s: abs(s.T * 365 - d)) for d in (14, 42, 70, 105)]
    vxo = vix.strips(json.loads(vix_path.read_text()))
    vixs = []
    for e in sorted((e for e in vxo if e.root == "VIX"), key=lambda e: e.settle)[:3]:
        r = float(curve(e.minutes(close) / vix.MINUTES_PER_YEAR))
        vixs.append(vixopt.smile(vxo[e], e, close, r))
    term = [min(smiles, key=lambda s: abs(s.T * 365 - d)) for d in DAYS]
    return close, spx, vixs, fv, term


for spx_path, vix_path in chains.close_pairs("_SPX", "_VIX"):
    close, spx, vixs, fv, term = session(spx_path, vix_path)
    thinned = [replace(s, **{a: getattr(s, a)[::4] for a in ARRAYS}) for s in spx]
    print(
        f"{close:%Y-%m-%d %H:%M} New York, market skew "
        + " / ".join(f"{-ssr.smile_skew(s):.2f}" for s in term)
    )
    print(
        "     k0   cost   SPX RMSE   VIX RMSE          nu0   rho0    nu   rho"
        "   skew 7/31/93 d       first-order SSR"
    )
    m = nf.FastMixture(
        fv, nu=3.0, eta=1.0, rho=0.3, chi=0.5, nu0=4.0, k0=K0[0], k1=8.0, k2=0.35,
        rho0=-0.7, rho1=-0.5, rho2=-0.2,
    )  # fmt: skip
    for k0 in K0:
        t0 = time.perf_counter()
        f = joint.fit_fast(thinned, vixs, fv, replace(m, k0=k0), **FIT)
        m = f.model
        spx_err = np.mean(
            [
                joint.rmse(
                    nf.smile(m, s.K / s.F, s.T, **PRICE).iv[surface.delta_band(s, DELTA)],
                    s.iv[surface.delta_band(s, DELTA)],
                )
                for s in spx
            ]
        )
        vix_err = [
            joint.rmse(joint.vix_fit(m, s, BAND_VIX).iv, s.mid[joint.vix_band(s, BAND_VIX)])
            for s in vixs
        ]
        skew = [ssr.smile_skew(s, nf.smooth_iv(m, s.K / s.F, s.T, **SKEW)) for s in term]
        R = nf.ssr_first_order(m, DAYS / 365)
        print(
            f"  {k0:5.0f}  {f.cost:.4f}  {spx_err:8.2f}   "
            + " / ".join(f"{e:.1f}" for e in vix_err)
            + f"   {m.nu0:6.2f}  {m.rho0:+.2f}  {m.nu:5.2f}  {m.rho:+.2f}   "
            + " / ".join(f"{-x:.2f}" for x in skew)
            + "   "
            + " / ".join(f"{x:.2f}" for x in R)
            + f"   ({time.perf_counter() - t0:.0f}s)"
        )
