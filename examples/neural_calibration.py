import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

from vollab import chains, dml, rates, surface
from vollab import neuralcal as nc
from vollab import rbergomi as rb
from vollab.rbergomi import RoughBergomi

root = Path(__file__).resolve().parent.parent
docs, data = root / "docs" / "img", root / "data"
BLUE, ORANGE, GREEN, INK = "#2a78d6", "#eb6834", "#2f9e6e", "#52514e"
NAMES = ("xi", "eta", "rho", "H")


def cached(name, n, n_paths, seeds):
    path = data / f"neuralcal_{name}.npz"
    if path.exists():
        return nc.Labels(**np.load(path))
    out = nc.labels(nc.sample(n, seed=seeds[0]), n_paths=n_paths, seed=seeds[1], backend="cpp")
    data.mkdir(exist_ok=True)
    np.savez(path, **out._asdict())
    return out


def mc_surface(p, x, Ts, n_paths, seed):
    xi, eta, rho, H = p
    return np.concatenate(
        [
            np.sqrt(xi)
            * nc.unit_smile(
                xi * T, eta * T**H, rho, H, x, n_paths=n_paths, seed=seed, backend="cpp"
            )[0]
            for T in Ts
        ]
    )


raw = cached("train", 32768, 20_000, (0, 1))
train = nc.clean(raw)
test = cached("test", 2048, 400_000, (7, 8))
print(
    f"{len(raw.y)} training labels from {len(raw.y) // 16} parameter sets, {len(train.y)} kept;"
    f" label noise median {100 * np.median(train.se / train.y):.2f}%,"
    f" 95% {100 * np.percentile(train.se / train.y, 95):.2f}% of the vol"
)
t0 = time.perf_counter()
net = nc.fit(train, seed=0)
print(f"trained 5-64-64-64-1 softplus network in {time.perf_counter() - t0:.0f}s")

ok = np.isfinite(test.y) & (test.se < 0.005)
pred = dml.predict(net, test.u)[0]
rel = 100 * np.abs(pred[ok] / test.y[ok] - 1.0)
x_test = test.u[ok, 4]
print(f"\nnetwork against 400,000-path Monte Carlo on {ok.sum()} unseen points, % of the vol")
print("region          mean  median     95%     99%     max   MC noise (median)")
for name, sel in (
    ("all", np.ones(len(rel), dtype=bool)),
    ("-1.5 <= x <= 1", (x_test >= -1.5) & (x_test <= 1.0)),
    ("wings", (x_test < -1.5) | (x_test > 1.0)),
):
    r = rel[sel]
    noise = 100 * np.median((test.se / test.y)[ok][sel])
    print(
        f"{name:<14} {r.mean():5.2f} {np.median(r):7.2f} {np.percentile(r, 95):7.2f}"
        f" {np.percentile(r, 99):7.2f} {r.max():7.2f} {noise:10.3f}"
    )

Ts = np.array([0.05, 0.1, 0.25, 0.5, 1.0, 1.5])
xg = np.linspace(-2.0, 1.5, 8)
truth = nc.sample(256, seed=21)[:, :4]
kk = [np.tile(xg, len(Ts)) * np.sqrt(p[0] * np.repeat(Ts, len(xg))) for p in truth]
TT = np.repeat(Ts, len(xg))
market = [mc_surface(p, xg, Ts, 200_000, 100 + i) for i, p in enumerate(truth)]
t0 = time.perf_counter()
fits = [nc.calibrate(net, k, TT, iv) for k, iv in zip(kk, market, strict=True)]
t_net = (time.perf_counter() - t0) / len(fits)
got = np.array([[f.model.xi, f.model.eta, f.model.rho, f.model.H] for f in fits])
err = np.abs(got - truth)
reprice = np.array(
    [
        np.sqrt(
            np.mean(
                (mc_surface(g, k[: len(xg)] / np.sqrt(g[0] * Ts[0]), Ts, 200_000, 500 + i) - iv)
                ** 2
            )
        )
        for i, (g, k, iv) in enumerate(zip(got[:64], kk, market, strict=False))
    ]
)
print(f"\n{len(fits)} synthetic surfaces (6 maturities x 8 strikes, 200,000-path Monte Carlo)")
print(f"calibration {1e3 * t_net:.1f} ms each, {np.mean([f.nfev for f in fits]):.0f} evaluations")
print("parameter    median |error|     90%     range")
for j, name in enumerate(NAMES):
    print(
        f"{name:<10} {np.median(err[:, j]):14.4f} {np.percentile(err[:, j], 90):9.4f}"
        f"   {nc.LO[j]:g} to {nc.HI[j]:g}"
    )
rm = 100 * np.array([f.rmse for f in fits])
print(
    f"fit RMSE in vol points: median {np.median(rm):.3f}, 95% {np.percentile(rm, 95):.3f},"
    f" max {rm.max():.3f}"
)
print(
    f"Monte Carlo at the calibrated parameters against the surface (first {len(reprice)}),"
    " vol points:"
    f" median {100 * np.median(reprice):.3f}, max {100 * reprice.max():.3f}"
)


def mc_calibrate(k, iv, seed):
    def residuals(p):
        return mc_surface(p, k[: len(xg)] / np.sqrt(p[0] * Ts[0]), Ts, 20_000, seed) - iv

    return least_squares(
        residuals,
        (0.04, 1.5, -0.7, 0.15),
        bounds=(nc.LO[:4], nc.HI[:4]),
        x_scale="jac",
        diff_step=1e-4,
    )


t0 = time.perf_counter()
slow = [mc_calibrate(kk[i], market[i], 900 + i) for i in range(8)]
t_mc = (time.perf_counter() - t0) / len(slow)
gap = np.abs(np.array([s.x for s in slow]) - got[: len(slow)])
print(
    f"Monte Carlo least squares on the first {len(slow)}: {t_mc:.1f}s each,"
    f" {t_mc / t_net:.0f} times the network;"
    " mean |difference| "
    + ", ".join(f"{n} {g:.4f}" for n, g in zip(NAMES, gap.mean(axis=0), strict=True))
)
t0 = time.perf_counter()
for _ in range(200):
    nc.vols_jac(net, truth[0], kk[0], TT)
t_eval = (time.perf_counter() - t0) / 200
t0 = time.perf_counter()
mc_surface(truth[0], xg, Ts, 20_000, 0)
print(
    f"one surface with its Jacobian: network {1e6 * t_eval:.0f} us,"
    f" Monte Carlo (20,000 paths, no Jacobian) {1e3 * (time.perf_counter() - t0):.0f} ms"
)

chain = chains.load_snapshot(chains.snapshots("SPY")[-1])
curve = rates.bill_curve(chain.time.date())
smiles = sorted(surface.surface(chain, rate=curve, american=True), key=lambda s: s.T)
picked = []
for d in (9, 14, 21, 30, 45, 60, 90, 180, 365):
    i = min(range(len(smiles)), key=lambda i: abs(smiles[i].T * 365 - d))
    if i not in picked:
        picked.append(i)
short = [smiles[i] for i in picked]
quotes = rb.quotes(short, (0.05, 0.95))
k_spy = np.concatenate([np.log(q[0]) for q in quotes])
T_spy = np.concatenate([np.full(len(q[0]), q[1]) for q in quotes])
iv_spy = np.concatenate([q[2] for q in quotes])
t0 = time.perf_counter()
spy = nc.calibrate(net, k_spy, T_spy, iv_spy, term=True)
t_spy = time.perf_counter() - t0
m = spy.model
stamp = chain.time.strftime("%Y-%m-%d %H:%M UTC")
print(f"\nSPY at {stamp}, {len(short)} expiries, {len(iv_spy)} quotes inside 5 to 95 delta")
print(
    f"network calibration in {1e3 * t_spy:.0f} ms: H={m.H:.4f} eta={m.eta:.3f} rho={m.rho:.3f},"
    f" RMSE {100 * spy.rmse:.2f} vol points"
)
print(
    "days   xi to expiry   forward xi   network   Monte Carlo   network - MC   (RMSE, vol points)"
)
mc_spy = []
for s, q, level, fwd in zip(short, quotes, m.xi.W / m.xi.T, m.xi.xi, strict=True):
    sel = T_spy == s.T
    r = rb.smile(
        m, q[0], s.T, 128, 400_000, seed=5, estimator="mixed", antithetic=True, backend="cpp"
    )
    mc_spy.append(r.iv)
    e_net, e_mc = spy.iv[sel] - q[2], r.iv - q[2]
    print(
        f"{s.T * 365:5.1f} {level:13.4f} {fwd:12.4f} {100 * np.sqrt(np.mean(e_net**2)):9.2f}"
        f" {100 * np.sqrt(np.mean(e_mc**2)):13.2f}"
        f" {100 * np.sqrt(np.mean((spy.iv[sel] - r.iv) ** 2)):14.2f}"
    )

fig, ax = plt.subplots(2, 2, figsize=(11, 8.2))
xs = np.linspace(*nc.X_RANGE, 81)
shown = ((0.04, 2.0, -0.7, 0.07, 0.1), (0.04, 2.0, -0.7, 0.07, 1.0), (0.09, 1.0, -0.3, 0.3, 0.5))
for (xi, eta, rho, H, T), color in zip(shown, (BLUE, ORANGE, GREEN), strict=True):
    xm = np.linspace(-2.8, 1.8, 12)
    y, se = nc.unit_smile(xi * T, eta * T**H, rho, H, xm, n_paths=400_000, seed=3, backend="cpp")
    k = xs * np.sqrt(xi * T)
    label = f"H {H}, eta {eta:g}, rho {rho}, vol {np.sqrt(xi):.0%}, T {T:g}"
    ax[0, 0].plot(
        xs, 100 * nc.vols(net, RoughBergomi(xi, eta, H, rho), k, T), color=color, label=label
    )
    ax[0, 0].plot(xm, 100 * np.sqrt(xi) * y, "o", color=color, ms=3.5, mfc="white")
ax[0, 0].set(xlabel="log-moneyness / sqrt(xi T)", ylabel="implied vol (%)")
ax[0, 0].set_title("network (lines) against 400,000-path Monte Carlo (dots)", fontsize=10)
ax[0, 0].legend(fontsize=8)

edges = np.linspace(*nc.X_RANGE, 11)
mid = 0.5 * (edges[1:] + edges[:-1])
which = np.digitize(x_test, edges[1:-1])
noise = 100 * (test.se / test.y)[ok]
for q, ls in ((50, "-"), (95, "--")):
    ax[0, 1].semilogy(
        mid,
        [np.percentile(rel[which == b], q) for b in range(10)],
        ls,
        color=BLUE,
        label=f"network error, {'median' if q == 50 else '95%'}",
    )
    ax[0, 1].semilogy(
        mid,
        [np.percentile(noise[which == b], q) for b in range(10)],
        ls,
        color=INK,
        lw=1,
        label=f"test label noise, {'median' if q == 50 else '95%'}",
    )
ax[0, 1].set(xlabel="log-moneyness / sqrt(xi T)", ylabel="% of the implied vol", ylim=(0.02, 4))
ax[0, 1].set_title(f"error on {ok.sum()} unseen points", fontsize=10)
ax[0, 1].legend(fontsize=8, ncol=2, loc="upper left")

ax[1, 0].plot(truth[:, 3], got[:, 3], ".", color=BLUE, ms=4, label="H")
ax[1, 0].plot(-truth[:, 2] / 2, -got[:, 2] / 2, ".", color=ORANGE, ms=4, label="-rho / 2")
ax[1, 0].plot(truth[:, 1] / 8, got[:, 1] / 8, ".", color=GREEN, ms=4, label="eta / 8")
ax[1, 0].plot([0, 0.5], [0, 0.5], color=INK, lw=0.8)
ax[1, 0].set(xlabel="true", ylabel="calibrated")
ax[1, 0].set_title(f"{len(fits)} synthetic surfaces, {1e3 * t_net:.1f} ms each", fontsize=10)
ax[1, 0].legend(fontsize=8)

for j, color in zip(
    np.linspace(0, len(short) - 1, 4).astype(int), (BLUE, ORANGE, GREEN, INK), strict=True
):
    s, q = short[j], quotes[j]
    sel = T_spy == s.T
    kq = np.log(q[0])
    ax[1, 1].plot(kq, 100 * q[2], ".", color=color, ms=3)
    ax[1, 1].plot(kq, 100 * spy.iv[sel], color=color, label=f"{s.T * 365:.0f} days")
    ax[1, 1].plot(kq, 100 * mc_spy[j], color=color, ls=":", lw=1.2)
ax[1, 1].set(xlabel="log-moneyness", ylabel="implied vol (%)")
ax[1, 1].set_title(
    f"SPY {stamp[:10]}: mids, network fit, Monte Carlo on its curve (dotted)", fontsize=10
)
ax[1, 1].legend(fontsize=8)

fig.tight_layout()
fig.savefig(docs / "neural_calibration.png", dpi=130)
