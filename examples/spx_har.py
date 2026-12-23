from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import zeta

from vollab import har, history
from vollab import realized as rz

BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#3a9a5b"
GRID, INK, GREY = "#e3e2de", "#52514e", "#a8a7a2"
docs = Path(__file__).resolve().parent.parent / "docs" / "img"
N, H, A = 21, 21, 252.0

bars = rz.fetch_bars("^GSPC", "1990-01-01")
spx = history.fetch_history("SPX")
d, i, j = np.intersect1d(bars.date, spx.date, return_indices=True)
gap = np.abs(bars.close[i] / spx.close[j] - 1.0)
print(f"Yahoo ^GSPC: {len(bars.date)} days, {bars.date[0]} to {bars.date[-1]}")
print(
    f"against CBOE closes: {np.sum(gap > 1e-4)} of {len(d)} differ by more than 1 bp, "
    f"largest {gap.max():.2%} on {d[gap.argmax()]}"
)
stale = rz.stale_opens(bars)
year = bars.date.astype("datetime64[Y]").astype(int) + 1970
spans = [(1990, 2005), (2006, 2007), (2008, 2010), (2011, 2013), (2014, 2026)]
print("stale opens (open equal to the previous close):")
print("  " + ", ".join(f"{a}-{b} {stale[(year >= a) & (year <= b)].mean():.1%}" for a, b in spans))

print(f"\nsimulated GBM, 20% vol, 20% of variance overnight, {N}-day windows, 100,000 days")
v = 0.04 / A
for mu, night in [(0.0, 0.0), (0.0, 0.2), (126 * np.sqrt(v), 0.2)]:
    sim = rz.simulate(100_000, 0.2, np.random.default_rng(11), mu=mu, night=night)
    est = rz.estimators(sim, N)
    ref = np.nanvar(est["close"])
    row = "  ".join(
        f"{k} {np.nanmean(e) / v:.3f}/{ref / np.nanvar(e):4.1f}"
        for k, e in est.items()
        if k != "overnight"
    )
    print(f"drift {mu / np.sqrt(v) / A:.1f} sd/day, overnight {night:.0%}: {row}")
ln2 = np.log(2.0)
theory = 32 * ln2**2 / (9 * zeta(3) - 16 * ln2**2)
print(f"(bias/efficiency; Parkinson's one-day efficiency in theory {theory:.2f})")

vix = history.fetch_history("VIX")
d, i, j = np.intersect1d(bars.date, vix.date, return_indices=True)
b = rz.Bars(*(x[i] for x in bars))
iv = (vix.close[j] / 100.0) ** 2 / A
o, hi, lo, c = b.open, b.high, b.low, b.close
stale = rz.stale_opens(b)
r2 = np.r_[np.nan, np.log(c[1:] / c[:-1]) ** 2]
night = np.r_[np.nan, np.log(o[1:] / c[:-1]) ** 2]
proxy = np.where(stale, r2, night + rz.gk_terms(o, hi, lo, c))
y = har.ahead(r2, H)

recent = d >= np.datetime64("2014-01-01")
est = rz.estimators(b, N)
print(f"\nSPX {d[recent][0]} to {d[-1]}, {N}-day estimators against the next {H} days")
print(f"{'estimator':<22} mean vol  qlike   rmse")
for k in ("close", "parkinson", "garman_klass", "rogers_satchell", "yang_zhang"):
    e = est[k] if k in ("close", "yang_zhang") else est[k] + est["overnight"]
    name = k if k in ("close", "yang_zhang") else f"{k} + night"
    m = recent & np.isfinite(e) & np.isfinite(y)
    print(
        f"{name:<22} {100 * np.mean(rz.annualize(e[m])):8.2f}  {har.qlike(y[m], e[m]).mean():.3f}  "
        f"{np.sqrt(har.mse(A * 1e4 * y[m], A * 1e4 * e[m]).mean()):5.0f}"
    )
share = np.nansum(night[recent]) / np.nansum(r2[recent])
print(f"overnight share of close-to-close variance: {share:.1%}")

models = {
    "random walk": har.trailing(r2, H),
    "VIX^2": iv,
    "a + b VIX^2": har.forecast(r2, H, lags=(), extra=iv),
    "HAR": har.forecast(r2, H),
    "log HAR": har.forecast(r2, H, log=True),
    "HAR + VIX": har.forecast(r2, H, extra=iv),
    "log HAR + VIX": har.forecast(r2, H, extra=iv, log=True),
    "HAR range": har.forecast(proxy, H),
    "HAR range + VIX": har.forecast(proxy, H, extra=iv),
}
for start in ("1995-01-01", "2014-01-01"):
    m = (d >= np.datetime64(start)) & np.isfinite(y)
    for f in models.values():
        m &= np.isfinite(f)
    print(f"\nout of sample, expanding window, {m.sum()} origins {d[m][0]} to {d[m][-1]}")
    print(f"{'model':<16} rmse(var pts)  qlike   DM mse  DM qlike   (DM > 0: beats HAR)")
    q0, e0 = har.qlike(y[m], models["HAR"][m]), har.mse(A * 1e4 * y[m], A * 1e4 * models["HAR"][m])
    for k, f in models.items():
        q, e = har.qlike(y[m], f[m]), har.mse(A * 1e4 * y[m], A * 1e4 * f[m])
        line = f"{k:<16} {np.sqrt(e.mean()):13.0f}  {q.mean():.3f}"
        if k != "HAR":
            line += f"  {har.diebold_mariano(e0, e, H - 1)[0]:7.2f}"
            line += f"  {har.diebold_mariano(q0, q, H - 1)[0]:8.2f}"
        print(line)

for name, extra in [("HAR", None), ("HAR + VIX", iv)]:
    f = har.fit(r2, H, extra=extra)
    terms = ["const", "day", "week", "month"] + (["VIX^2"] if extra is not None else [])
    coef = ", ".join(
        f"{t} {bt:.3f} ({se:.3f})"
        for t, bt, se in zip(terms[1:], f.beta[1:], f.se[1:], strict=True)
    )
    print(f"\nfull sample {name}, Newey-West {H - 1} lags: {coef}, R^2 {f.r2:.3f}")
mz = har.mincer_zarnowitz(y, iv, H - 1)
print(f"Mincer-Zarnowitz on VIX^2: b = {mz.beta[1]:.3f} ({mz.se[1]:.3f}), R^2 {mz.r2:.3f}")

fig = plt.figure(figsize=(12, 8.4))
gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.1], width_ratios=[1, 1, 1.3])
names = ["close", "parkinson", "garman_klass", "rogers_satchell", "yang_zhang"]
labels = ["close", "Park.", "GK", "RS", "YZ"]
x = np.arange(len(names))

a = fig.add_subplot(gs[0, 0])
plain = rz.estimators(rz.simulate(100_000, 0.2, np.random.default_rng(11)), N)
eff = [np.nanvar(plain["close"]) / np.nanvar(plain[k]) for k in names]
a.bar(x, eff, 0.6, color=BLUE)
for k in range(len(names)):
    a.text(x[k], eff[k] + 0.15, f"{eff[k]:.1f}", ha="center", fontsize=8, color=INK)
a.set_xticks(x, labels, fontsize=8)
a.set_ylim(0, 8.5)
a.set_ylabel("variance of close / variance of estimator")
a.set_title(f"efficiency, GBM, {N}-day windows", fontsize=10)

a = fig.add_subplot(gs[0, 1])
skew = rz.estimators(
    rz.simulate(100_000, 0.2, np.random.default_rng(11), mu=126 * np.sqrt(v), night=0.2), N
)
bias = [np.nanmean(skew[k]) / v for k in names]
a.bar(x, bias, 0.6, color=GREY)
for k in range(len(names)):
    a.text(x[k], bias[k] + 0.02, f"{bias[k]:.2f}", ha="center", fontsize=8, color=INK)
a.axhline(1.0, color=INK, lw=0.6)
a.set_xticks(x, labels, fontsize=8)
a.set_ylim(0, 1.45)
a.set_ylabel("mean / true variance")
a.set_title("20% overnight, drift 0.5 sd a day", fontsize=10)

a = fig.add_subplot(gs[0, 2])
w = d >= np.datetime64("2019-06-01")
a.plot(d[w], 100 * rz.annualize(est["close"][w]), color=GREY, lw=0.9, label="close to close")
a.plot(d[w], 100 * rz.annualize(est["yang_zhang"][w]), color=BLUE, lw=0.9, label="Yang-Zhang")
a.set_yscale("log")
ticks = [5, 10, 20, 40, 80]
a.set_yticks(ticks, [str(t) for t in ticks])
a.minorticks_off()
a.set_ylabel(f"SPX {N}-day vol")
a.set_title("same window, two estimators", fontsize=10)
a.legend(frameon=False, fontsize=8, loc="upper right")

a = fig.add_subplot(gs[1, :])
f = models["log HAR + VIX"]
m = np.isfinite(f) & np.isfinite(y)
a.plot(d[m], 100 * rz.annualize(y[m]), color=GREY, lw=0.7, label=f"realized over the next {H} days")
a.plot(d[m], 100 * rz.annualize(iv[m]), color=ORANGE, lw=0.7, label="VIX")
a.plot(d[m], 100 * rz.annualize(f[m]), color=BLUE, lw=0.8, label="log HAR + VIX forecast")
a.set_yscale("log")
a.set_yticks([5, 10, 20, 40, 80], ["5", "10", "20", "40", "80"])
a.minorticks_off()
a.set_ylabel("annualized vol")
a.set_title("out-of-sample forecasts of next-month SPX variance, expanding window", fontsize=10)
a.set_xlim(d[m][0], d[m][-1])
a.legend(frameon=False, fontsize=8, loc="upper left", ncol=3)

for a in fig.axes:
    a.grid(color=GRID, lw=0.6)
    a.set_axisbelow(True)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(docs / "spx_har.png", dpi=130)
