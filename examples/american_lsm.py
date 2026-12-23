import time

import matplotlib.pyplot as plt
import numpy as np

from vollab import lsm
from vollab.heston import Heston

REF = {
    0.0625: {9.0: 1.107629, 10.0: 0.520038, 11.0: 0.213681, 12.0: 0.082046},
    0.25: {9.0: 1.333640, 10.0: 0.795983, 11.0: 0.448277, 12.0: 0.242813},
}
SIZES = dict(n_fit=200_000, n_paths=200_000, n_outer=1000, n_inner=200)

print("v0      S   reference   lower (se)          upper (se)          seconds")
rows = []
for v0, ref in REF.items():
    model = lsm.HestonQE(Heston(v0, 5.0, 0.16, 0.9, 0.1), r=0.1)
    for S, px in ref.items():
        t = time.perf_counter()
        b = lsm.price(model, S, 10.0, 0.25, n_dates=50, **SIZES, seed=2026)
        dt = time.perf_counter() - t
        se_up = np.hypot(b.lower.stderr, b.gap.stderr)
        rows.append((v0, S, px, b))
        print(
            f"{v0:<7} {S:<4} {px:.6f}    {b.lower.price:.6f} ({b.lower.stderr:.1e})"
            f"   {b.upper:.6f} ({se_up:.1e})   {dt:.0f}"
        )

model = lsm.HestonQE(Heston(0.0625, 5.0, 0.16, 0.9, 0.1), r=0.1)
policy = lsm.fit(model, 10.0, 10.0, 0.25, 50, n_paths=200_000, seed=1)
inner = [10, 20, 50, 100, 200, 500]
gaps = {False: [], True: []}
for m in inner:
    for ctl in gaps:
        gaps[ctl].append(lsm.gap(policy, 1000, m, seed=m, control=ctl))
print("n_inner  gap plain (se)       gap with control (se)")
for m, a, c in zip(inner, gaps[False], gaps[True], strict=True):
    print(f"{m:<8} {a.price:.2e} ({a.stderr:.1e})   {c.price:.2e} ({c.stderr:.1e})")

fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.2))
for j, (v0, color) in enumerate(((0.0625, "C0"), (0.25, "C3"))):
    sub = [r for r in rows if r[0] == v0]
    x = np.array([r[1] for r in sub]) + (j - 0.5) * 0.12
    lo = np.array([r[3].interval()[0] - r[2] for r in sub])
    hi = np.array([r[3].interval()[1] - r[2] for r in sub])
    ax.vlines(x, 1e3 * lo, 1e3 * hi, color=color, lw=3, label=f"95% interval, v0 = {v0}")
ax.axhline(0.0, color="k", lw=0.8)
ax.set_xticks([9, 10, 11, 12])
ax.set_xlabel("spot (strike 10)")
ax.set_ylabel("bound minus Ikonen-Toivanen price (x 1e-3)")
ax.set_title("Heston American put, 50 exercise dates")
ax.legend(loc="lower right", fontsize=8)

for ctl, style, name in ((False, "o-", "plain inner paths"), (True, "s-", "European control")):
    y = [g.price for g in gaps[ctl]]
    e = [1.96 * g.stderr for g in gaps[ctl]]
    bx.errorbar(inner, y, yerr=e, fmt=style, ms=4, capsize=2, label=name)
bx.set_xscale("log")
bx.set_yscale("log")
bx.set_xlabel("inner paths per continuation value")
bx.set_ylabel("duality gap, upper minus lower")
bx.set_title("Andersen-Broadie gap, S = K = 10, v0 = 0.0625")
bx.legend(fontsize=8)
fig.tight_layout()
fig.savefig("docs/img/american_lsm.png", dpi=130)
