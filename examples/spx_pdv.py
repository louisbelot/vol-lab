import json
import time
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vollab import chains, history, joint, nyse, pdv, rates, surface, vix, vixopt
from vollab.chains import NEW_YORK

INK, BAND, GRID = "#52514e", "#d9d8d3", "#e3e2de"
P_COLOR, Q_COLOR, T_COLOR = "#2a78d6", "#eb6834", "#2f9e6e"
docs = Path(__file__).resolve().parent.parent / "docs" / "img"
DELTA = (0.05, 0.95)
BAND_VIX = (0.8, 2.5)
TRAIN = ("2000-01-01", "2018-12-31")
TEST = ("2019-01-01", "2022-05-15")

spx, vx = history.fetch_history("SPX"), history.fetch_history("VIX")
day = spx.date[1:]
r = np.diff(spx.close) / spx.close[:-1]
j = np.searchsorted(vx.date, day).clip(max=len(vx.date) - 1)
has = vx.date[j] == day
y = np.where(has, vx.close[j] / 100.0, np.nan)


def period(a, b=None):
    hi = day <= np.datetime64(b) if b else np.ones(len(day), bool)
    return has & (day >= np.datetime64(a)) & hi


train, test = period(*TRAIN), period(*TEST)
after = period("2022-05-16")
fits = {}
for family in ("tspl", "exp2"):
    t0 = time.perf_counter()
    fits[family] = pdv.fit(r, y, train, family)
    print(f"{family} fit in {time.perf_counter() - t0:.2f}s")

n = pdv.LAGS - 1
print(f"\nVIX on past SPX returns, {len(r)} daily returns to {day[-1]}")
print(f"{'kernel':>6} {'train':>7} {'test':>7} {'after':>7}  beta0, beta1, beta2 | kernel")
for name, f in fits.items():
    p = pdv.predict(f, r)
    scores = [pdv.r2(y[n:][m[n:]], p[m[n:]]) for m in (train, test, after)]
    b = ", ".join(f"{v:.4f}" for v in f.beta)
    x = ", ".join(f"{v:.4g}" for v in f.x)
    print(f"{name:>6} " + " ".join(f"{s:7.4f}" for s in scores) + f"  {b} | {x}")

P = pdv.model(fits["exp2"])
R0 = pdv.factors(P, r)
sigma0 = float(pdv.vol(P, R0[:, None])[0])
print(f"\nfactors at {day[-1]}: " + ", ".join(f"{v:.4f}" for v in R0))
print(f"model vol {100 * sigma0:.2f}, VIX close {100 * y[-1]:.2f}")

spx_path, vix_path = chains.close_pairs("_SPX", "_VIX")[-1]
payload = json.loads(spx_path.read_text())
close = datetime.fromisoformat(payload["data"]["last_trade_time"])
close = close.replace(second=0, tzinfo=NEW_YORK)
chain = replace(chains.parse_cboe(payload), time=close)
curve = rates.bill_curve(close.date(), max_age=np.inf)
smiles = surface.surface(chain, rate=curve)
spx_s = [min(smiles, key=lambda s: abs(s.T * 365 - d)) for d in (14, 42, 70, 105)]


def sessions(expiry):
    return nyse.sessions_between(close.date(), expiry.astype("datetime64[D]").item())


slices = []
for s in spx_s:
    ok = surface.delta_band(s, DELTA)
    slices.append(pdv.Slice(sessions(s.expiry), s.T, s.k[ok][::3], s.iv[ok][::3]))

t0 = time.perf_counter()
Q = pdv.calibrate(P, R0, slices)
print(f"\nbetas calibrated to {len(slices)} SPX slices in {time.perf_counter() - t0:.0f}s")
print(f"{'':>4} {'beta0':>8} {'beta1':>8} {'beta2':>8} {'beta12':>8}")
for name, m in (("P", P), ("Q", Q)):
    print(f"{name:>4} " + " ".join(f"{getattr(m, f):8.4f}" for f in pdv.BETAS))

PRICE = dict(n_paths=200_000, steps_per_day=4, seed=7)
full = [pdv.Slice(sessions(s.expiry), s.T, s.k, s.iv) for s in spx_s]
spx_iv = {name: pdv.model_ivs(m, R0, full, **PRICE) for name, m in (("P", P), ("Q", Q))}

print("\nSPX: vol RMSE in points inside 5 to 95 delta, and ATM vol")
head = ["P rmse", "Q rmse", "mkt atm", "P atm", "Q atm"]
print(f"{'days':>5} {'sessions':>8} " + " ".join(f"{h:>7}" for h in head))
for i, s in enumerate(spx_s):
    ok = surface.delta_band(s, DELTA)
    a = np.argmin(np.abs(s.k))
    e = [joint.rmse(spx_iv[name][i][ok], s.iv[ok]) for name in ("P", "Q")]
    atm = [100 * s.iv[a]] + [100 * spx_iv[name][i][a] for name in ("P", "Q")]
    print(
        f"{s.T * 365:5.0f} {full[i].days:8d} {e[0]:7.2f} {e[1]:7.2f} "
        + " ".join(f"{v:7.2f}" for v in atm)
    )

vxo = vix.strips(json.loads(vix_path.read_text()))
vix_s = []
for e in sorted((e for e in vxo if e.root == "VIX"), key=lambda e: e.settle)[:3]:
    rate = float(curve(e.minutes(close) / vix.MINUTES_PER_YEAR))
    vix_s.append(vixopt.smile(vxo[e], e, close, rate))

laws = {"P": [], "Q": []}
for s in vix_s:
    d = s.expiry.day
    days = nyse.sessions_between(close.date(), d) - 1
    window = nyse.sessions_between(d - timedelta(days=1), d + timedelta(days=29))
    for name, m in (("P", P), ("Q", Q)):
        laws[name].append(pdv.vix_law(m, R0, days, window, 200_000, seed=3))

print("\nVIX futures and smile RMSE in vol points for K/F in 0.8 to 2.5")
print(f"{'expiry':>10} {'market':>7} {'P':>6} {'Q':>6} {'P rmse':>7} {'Q rmse':>7}")
for i, s in enumerate(vix_s):
    ok = joint.vix_band(s, BAND_VIX)
    fut = [100 * laws[name][i].future for name in ("P", "Q")]
    err = [joint.rmse(laws[name][i].smile(s.K[ok] / 100, s.T), s.mid[ok]) for name in ("P", "Q")]
    cols = f"{fut[0]:6.2f} {fut[1]:6.2f} {err[0]:7.1f} {err[1]:7.1f}"
    print(f"{s.expiry.day:%Y-%m-%d} {s.F:7.2f} {cols}")

fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), dpi=150, width_ratios=[2.2, 1, 1])
ax = axes[0]
p = pdv.predict(fits["tspl"], r)
show = has[n:] & (day[n:] >= np.datetime64("2000-01-01"))
ax.plot(day[n:][show], 100 * y[n:][show], color=INK, lw=0.6, label="VIX")
ax.plot(day[n:][show], 100 * p[show], color=T_COLOR, lw=0.6, alpha=0.85, label="PDV, TSPL kernels")
ax.axvspan(np.datetime64(TEST[0]), np.datetime64(TEST[1]), color=BAND, alpha=0.6, lw=0)
ax.axvline(np.datetime64(TEST[1]), color=INK, lw=0.6, ls="--")
ax.text(np.datetime64("2019-03-01"), 2, "test", fontsize=8, color=INK)
ax.text(np.datetime64("2022-08-01"), 2, "after the paper", fontsize=8, color=INK)
ax.set_ylim(0, 85)
ax.set_ylabel("vol (%)")
ax.set_title("VIX against past SPX returns, fit on 2000 to 2018", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8, loc="upper left")

lag = np.arange(1, pdv.LAGS + 1)
for ax, k, title in ((axes[1], 0, "trend kernel K1"), (axes[2], 1, "activity kernel K2")):
    for name, c in (("tspl", T_COLOR), ("exp2", P_COLOR)):
        w = pdv.weights(name, fits[name].x)[k]
        label = "TSPL" if name == "tspl" else "two exponentials"
        ax.loglog(lag, w / pdv.DT, color=c, lw=1.3, label=label)
    ax.set_xlabel("lag (trading days)")
    ax.set_title(title, loc="left", fontsize=10)
axes[1].set_ylabel("weight per year")
axes[1].legend(frameon=False, fontsize=8)
for ax in axes:
    ax.grid(color=GRID, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(docs / "spx_pdv_fit.png")

fig, axes = plt.subplots(2, 4, figsize=(16, 7.6), dpi=150)
labels = {"P": "PDV fitted to VIX history", "Q": "betas calibrated to SPX"}
colors = {"P": P_COLOR, "Q": Q_COLOR}
for ax, s, i in zip(axes[0], spx_s, range(4), strict=True):
    ok = surface.delta_band(s, DELTA)
    k = s.k[ok]
    ax.fill_between(k, 100 * s.iv_bid[ok], 100 * s.iv_ask[ok], color=BAND, lw=0, label="bid-ask")
    ax.plot(k[::4], 100 * s.iv[ok][::4], ".", color=INK, ms=2.5, label="market mid")
    for name in ("P", "Q"):
        ax.plot(k, 100 * spx_iv[name][i][ok], color=colors[name], lw=1.3, label=labels[name])
    ax.set_title(f"SPX {s.T * 365:.0f} days", loc="left", fontsize=10)
    ax.set_xlabel("log(K / F)")
axes[0, 0].set_ylabel("implied vol (%)")
axes[0, 0].legend(frameon=False, fontsize=7.5, loc="upper right")
for ax, s, i in zip(axes[1], vix_s, range(3), strict=False):
    ok = joint.vix_band(s, BAND_VIX)
    K = s.K[ok]
    ax.fill_between(K, 100 * s.bid[ok], 100 * s.ask[ok], color=BAND, lw=0)
    ax.plot(K, 100 * s.mid[ok], ".", color=INK, ms=2.5)
    for name in ("P", "Q"):
        law = laws[name][i]
        ax.plot(K, 100 * law.smile(K / 100, s.T), color=colors[name], lw=1.3)
        ax.axvline(100 * law.future, color=colors[name], lw=0.8, ls=":")
    ax.axvline(s.F, color=INK, lw=1.0, ls="--")
    ax.set_title(f"VIX {s.expiry.day:%d %b}, {s.T * 365:.0f} days", loc="left", fontsize=10)
    ax.set_xlabel("VIX strike (futures dotted, market dashed)")
axes[1, 0].set_ylabel("Black implied vol of VIX (%)")
ax = axes[1, 3]
dd = [s.T * 365 for s in vix_s]
ax.plot(dd, [s.F for s in vix_s], "o--", color=INK, ms=5, label="market (parity)")
for name in ("P", "Q"):
    fut = [100 * law.future for law in laws[name]]
    ax.plot(dd, fut, "o-", color=colors[name], ms=4, lw=1.2, label=labels[name])
ax.set_title("VIX futures", loc="left", fontsize=10)
ax.set_xlabel("days")
ax.set_ylabel("VIX points")
ax.legend(frameon=False, fontsize=7.5)
for ax in axes.ravel():
    ax.grid(color=GRID, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle(
    f"Four-factor PDV on {close.day} {close:%B %Y}: kernels from 26 years of SPX returns, "
    "betas from VIX history (P) or from the SPX smile (Q)",
    x=0.01,
    ha="left",
    fontsize=11,
)
fig.tight_layout()
fig.savefig(docs / "spx_pdv.png")
