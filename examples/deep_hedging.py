from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vollab import bs
from vollab import deephedge as dh
from vollab.scalp import ww_band

docs = Path(__file__).resolve().parent.parent / "docs" / "img"
lam = 1.0
costs = [0.0005, 0.002, 0.005]
base = dh.Market()
price = float(bs.price(base.S0, base.K, base.T, 0.0, base.sigma))
print(f"short 1 ATM call, S0 = K = 100, T = 0.25, sigma 0.2, 63 rebalances, BS price {price:.4f}")
print(f"entropic risk aversion {lam} per dollar; price = indifference price of the hedged short")

results, hedgers = {}, {}
for c in costs:
    mkt = base._replace(cost=c)
    train_S = dh.paths(mkt, 20_000, 11)
    grid = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
    tuned = min(
        grid,
        key=lambda g: dh.entropic(
            dh.pnl(train_S, dh.whalley_wilmott(train_S, mkt, g), mkt)[0], lam
        ),
    )
    hedgers[c, "band"] = dh.train(mkt, lam, "band", seed=1)
    if c == 0.002:
        hedgers[c, "delta"] = dh.train(mkt, lam, "delta", seed=1)
    S = dh.paths(mkt, 50_000, 99)
    strategies = {
        "BS delta": dh.bs_delta(S, mkt),
        "Leland": dh.leland(S, mkt),
        f"WW, lambda {lam:g}": dh.whalley_wilmott(S, mkt, lam),
        f"WW, lambda {tuned:g} (tuned)": dh.whalley_wilmott(S, mkt, tuned),
        "network, band": dh.positions(hedgers[c, "band"], S, mkt),
    }
    if c == 0.002:
        strategies["network, no band"] = dh.positions(hedgers[c, "delta"], S, mkt)
    print(f"\ncost {1e4 * c:g} bp of notional per trade")
    print("strategy                  price    mean P&L     sd   CVaR 5%   cost   turnover")
    for name, delta in strategies.items():
        st = dh.stats(S, delta, mkt, lam)
        results[c, name] = st
        print(
            f"{name:<24} {st.price:6.3f} {st.mean:10.3f} {st.sd:7.3f} {st.cvar:8.3f}"
            f" {st.cost:7.3f} {st.turnover:8.2f}"
        )

fig, ax = plt.subplots(2, 2, figsize=(11, 8.2))
mkt = base._replace(cost=0.002)
S = np.linspace(80, 120, 200)
for tau, color in ((0.125, "C0"), (0.02, "C2")):
    lo, hi = dh.band(hedgers[0.002, "band"], S, tau, mkt)
    g = bs.greeks(S, mkt.K, tau, 0.0, mkt.sigma)
    h = ww_band(S, g.gamma, mkt.cost, lam)
    ax[0, 0].fill_between(
        S, lo, hi, color=color, alpha=0.25, lw=0, label=f"network band, {252 * tau:.0f} days left"
    )
    ax[0, 0].plot(S, g.delta - h, color=color, ls="--", lw=1)
    ax[0, 0].plot(
        S,
        g.delta + h,
        color=color,
        ls="--",
        lw=1,
        label=f"Whalley-Wilmott, {252 * tau:.0f} days left",
    )
ax[0, 0].set(xlabel="spot", ylabel="shares held")
ax[0, 0].set_title("no-trade bands at 20 bp cost", fontsize=10)
ax[0, 0].legend(fontsize=8, loc="upper left")

names = ["BS delta", "Leland", f"WW, lambda {lam:g}", "network, band"]
for name, color in zip(names, ("C1", "C4", "C2", "C0"), strict=True):
    ax[0, 1].plot(
        [1e4 * c for c in costs],
        [results[c, name].price for c in costs],
        color=color,
        marker="o",
        ms=3,
        label=name.replace("WW", "Whalley-Wilmott"),
    )
ax[0, 1].axhline(price, color="k", lw=0.8, ls=":", label="Black-Scholes price")
ax[0, 1].set(xlabel="cost (bp of notional)", ylabel="indifference price")
ax[0, 1].set_title("price a hedger needs to sell the call", fontsize=10)
ax[0, 1].legend(fontsize=8)

S_test = dh.paths(mkt, 50_000, 99)
bins = np.linspace(-7.5, -1.5, 80)
for name, delta, color in (
    ("BS delta", dh.bs_delta(S_test, mkt), "C1"),
    ("Whalley-Wilmott", dh.whalley_wilmott(S_test, mkt, lam), "C2"),
    ("network, band", dh.positions(hedgers[0.002, "band"], S_test, mkt), "C0"),
):
    X, _ = dh.pnl(S_test, delta, mkt)
    ax[1, 0].hist(X, bins, histtype="step", color=color, label=name, density=True)
ax[1, 0].set(xlabel="P&L before premium", ylabel="density")
ax[1, 0].set_title("hedged short call P&L at 20 bp", fontsize=10)
ax[1, 0].legend(fontsize=8, loc="upper right")

for (c, policy), h in hedgers.items():
    smooth = np.convolve(h.history, np.ones(25) / 25, mode="valid")
    ax[1, 1].plot(smooth, label=f"{policy}, {1e4 * c:g} bp")
ax[1, 1].set(xlabel="iteration (2048 paths each)", ylabel="entropic risk, 25-step mean")
ax[1, 1].set_title("training", fontsize=10)
ax[1, 1].set_ylim(top=5.25)
ax[1, 1].legend(fontsize=8, ncol=2, loc="upper right")

fig.tight_layout()
fig.savefig(docs / "deep_hedging.png", dpi=130)
