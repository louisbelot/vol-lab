from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vollab import bs, dml, dmldata

docs = Path(__file__).resolve().parent.parent / "docs" / "img"
K, sigma = 1.1, 0.2
grid = np.linspace(0.5, 1.6, 100)
true_p = bs.price(grid, K, 1.0, 0.0, sigma)
true_d = bs.greeks(grid, K, 1.0, 0.0, sigma).delta
seeds = range(10)


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def call_run(m, seed, differential):
    s = dmldata.call(m, K=K, sigma=sigma, seed=seed)
    py, pd = dml.predict(dml.fit(s.x, s.y, s.dydx if differential else None, seed=seed), grid)
    return py, pd[:, 0]


sizes = [256, 512, 1024, 2048, 4096, 8192]
errs = {}
print("European call, Black-Scholes, test spots 0.5 to 1.6, mean RMSE over 10 samples")
print("     m   standard price   delta   differential price   delta")
for m in sizes:
    for diff in (False, True):
        runs = [call_run(m, s, diff) for s in seeds]
        errs[m, diff] = np.array([(rmse(p, true_p), rmse(d, true_d)) for p, d in runs])
    a, b = errs[m, False].mean(axis=0), errs[m, True].mean(axis=0)
    print(f"{m:6d}   {a[0]:14.4f} {a[1]:7.4f} {b[0]:20.4f} {b[1]:7.4f}")
curves = {diff: call_run(1024, 1, diff) for diff in (False, True)}

print("\ncall surface in (S, sigma, tau), K = 1, test on 2000 fresh inputs, 5 samples")
print("     m   method        price    delta     vega    dC/dtau")
test = dmldata.call_surface(2000, seed=999).x
g = bs.greeks(test[:, 0], 1.0, test[:, 2], 0.0, test[:, 1])
truth = [bs.price(test[:, 0], 1.0, test[:, 2], 0.0, test[:, 1]), g.delta, g.vega, -g.theta]
for m in (4096, 16384):
    for diff in (False, True):
        rows = []
        for seed in range(5):
            s = dmldata.call_surface(m, seed=seed)
            py, pd = dml.predict(dml.fit(s.x, s.y, s.dydx if diff else None, seed=seed), test)
            rows.append([rmse(py, truth[0])] + [rmse(pd[:, j], truth[j + 1]) for j in range(3)])
        r = np.mean(rows, axis=0)
        name = "differential" if diff else "standard"
        print(f"{m:6d}   {name:<12} {r[0]:7.4f} {r[1]:8.4f} {r[2]:8.4f} {r[3]:8.4f}")

dims = [1, 5, 10, 20, 30]
basket_err = {}
print("\nBachelier basket call, basket vol 0.2, m = 4096 unless noted, 5 samples")
print("price RMSE over the sd of test prices, delta as the RMS norm of the gradient error")
print("   n   standard price   delta   differential price   delta   standard m = 32768 price")
for n in dims:
    market = dmldata.basket(n, seed=n)
    market = market._replace(vols=market.vols * 0.2 / market.sigma)
    x = dmldata.basket_call(1000, market, seed=10_000 + n).x
    tp, td = dmldata.bachelier(x, market)
    row = {}
    for key, m, diff in (("std", 4096, False), ("dif", 4096, True), ("big", 32768, False)):
        e = []
        for seed in range(5):
            s = dmldata.basket_call(m, market, seed=seed)
            py, pd = dml.predict(dml.fit(s.x, s.y, s.dydx if diff else None, seed=seed), x)
            e.append((rmse(py, tp) / tp.std(), rmse(pd, td) * np.sqrt(n)))
        row[key] = np.mean(e, axis=0)
    basket_err[n] = row
    print(
        f"{n:4d}   {row['std'][0]:14.4f} {row['std'][1]:7.4f} {row['dif'][0]:20.4f}"
        f" {row['dif'][1]:7.4f} {row['big'][0]:14.4f}"
    )

print("\ndiscontinuous payoffs, m = 1024, mean RMSE over 10 samples")
print("payoff               labels        price    delta")
barrier = {}
cases = [("digital K = 1.1", dmldata.digital, {}, 0.7, ("none", "pathwise", "lr"))]
cases += [
    (f"down-out K = {k}", dmldata.down_out, {"K": k}, 0.75, ("none", "pathwise", "lr", "mixed"))
    for k in (1.0, 0.8)
]
for name, sample, kw, lo, kinds in cases:
    S = np.linspace(lo, 1.5, 100)
    if sample is dmldata.digital:
        tp, td = dmldata.digital_price(S, K, sigma, 1.0)
    else:
        tp, td = dmldata.down_out_price(S, **kw)
    for labels in kinds:
        e, fits = [], []
        for seed in seeds:
            s = sample(1024, labels="lr" if labels == "none" else labels, seed=seed, **kw)
            model = dml.fit(s.x, s.y, None if labels == "none" else s.dydx, seed=seed)
            py, pd = dml.predict(model, S)
            e.append((rmse(py, tp), rmse(pd[:, 0], td)))
            fits.append(pd[:, 0])
        r = np.mean(e, axis=0)
        print(f"{name:<20} {labels:<12} {r[0]:7.4f} {r[1]:8.4f}")
        if kw.get("K") == 0.8:
            barrier[labels] = (S, td, np.array(fits))

fig, ax = plt.subplots(2, 2, figsize=(11, 8.2))
ax[0, 0].plot(grid, true_d, "k", lw=1.2, label="Black-Scholes")
ax[0, 0].plot(grid, curves[False][1], color="C1", label="standard")
ax[0, 0].plot(grid, curves[True][1], color="C0", label="differential")
s = dmldata.call(1024, K=K, sigma=sigma, seed=1)
ax[0, 0].scatter(s.x[:, 0], s.dydx[:, 0], s=1, color="0.8", zorder=0, label="pathwise labels")
ax[0, 0].set(xlim=(0.5, 1.6), ylim=(-0.1, 1.6), xlabel="spot", ylabel="delta")
ax[0, 0].set_title("call delta learned from 1024 paths", fontsize=10)
ax[0, 0].legend(fontsize=8, loc="upper left")

for diff, color, label in ((False, "C1", "standard"), (True, "C0", "differential")):
    for j, ls in ((0, "-"), (1, "--")):
        mean = [errs[m, diff][:, j].mean() for m in sizes]
        ax[0, 1].loglog(
            sizes,
            mean,
            ls,
            color=color,
            marker="o",
            ms=3,
            label=f"{label} {'price' if j == 0 else 'delta'}",
        )
ax[0, 1].set(xlabel="training paths", ylabel="RMSE on test spots")
ax[0, 1].set_xticks(sizes, [str(m) for m in sizes])
ax[0, 1].minorticks_off()
ax[0, 1].set_title("call: error against sample size (10 samples each)", fontsize=10)
ax[0, 1].legend(fontsize=8)

names = {
    "none": "standard",
    "pathwise": "pathwise",
    "lr": "likelihood ratio",
    "mixed": "pathwise + LR on the knock-in",
}
for labels, color in (("none", "C1"), ("pathwise", "C2"), ("lr", "C4"), ("mixed", "C0")):
    S, td, fits = barrier[labels]
    if labels in ("none", "mixed"):
        lo, hi = np.percentile(fits, [10, 90], axis=0)
        ax[1, 0].fill_between(S, lo, hi, color=color, alpha=0.2, lw=0)
    ax[1, 0].plot(S, np.median(fits, axis=0), color=color, label=names[labels])
ax[1, 0].plot(S, td, "k", lw=1.2, label="quadrature")
ax[1, 0].set(xlabel="spot", ylabel="delta", ylim=(0.1, 1.3))
ax[1, 0].set_title("down-out call K 0.8, barrier 0.85 at T/2 (median, 10-90%)", fontsize=10)
ax[1, 0].legend(fontsize=8, loc="lower right")

for key, color, label in (
    ("std", "C1", "standard, 4096"),
    ("big", "C3", "standard, 32768"),
    ("dif", "C0", "differential, 4096"),
):
    ax[1, 1].semilogy(
        dims, [basket_err[n][key][0] for n in dims], color=color, marker="o", ms=3, label=label
    )
ax[1, 1].set(xlabel="assets in the basket", ylabel="price RMSE / sd of test prices")
ax[1, 1].set_title("Bachelier basket call: price error against dimension", fontsize=10)
ax[1, 1].legend(fontsize=8)

fig.tight_layout()
fig.savefig(docs / "dml.png", dpi=130)
