import time
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullLocator

from vollab import core
from vollab import heston_mc as hm
from vollab.heston import Heston, HestonTerm

docs = Path(__file__).resolve().parent.parent / "docs"
INK, GRID = "#52514e", "#e3e2de"
COLORS = {"aad": "#2a78d6", "preacc": "#7d4fc4", "forward": "#2f9e6e", "bump": "#eb6834"}
F, T, STEPS = 100.0, 1.0, 64
h = Heston(v0=0.04, kappa=1.5, theta=0.04, xi=0.9, rho=-0.7)
term = HestonTerm.buckets(h, [0.03, 0.05, 0.04, 0.06], T)


def cos_grad(m, K, F=F, e=1e-5):
    out = {"F": (m.price(F + e, K, T) - m.price(F - e, K, T)) / (2 * e)}
    for name in ("v0", "kappa", "xi", "rho"):
        x = getattr(m, name)
        up, dn = replace(m, **{name: x + e}), replace(m, **{name: x - e})
        out[name] = (up.price(F, K, T) - dn.price(F, K, T)) / (2 * e)
    for j in range(len(m.theta)):
        th = np.array(m.theta)
        th[j] += e
        up = replace(m, theta=tuple(th)).price(F, K, T)
        th[j] -= 2 * e
        out[f"theta{j + 1}"] = (up - replace(m, theta=tuple(th)).price(F, K, T)) / (2 * e)
    return np.array(list(out.values()))


K = np.array([100.0])
kw = dict(n_steps=STEPS, n_paths=1_000_000, seed=1)
plain = hm.greeks(term, F, K, T, **kw)
mixed = hm.greeks(term, F, K, T, mixed=True, **kw)
ref = cos_grad(term, K)[:, 0]
print(f"ATM call, theta buckets {term.theta}, {STEPS} QE steps, 1,000,000 paths")
print(f"price COS {term.price(F, K, T)[0]:.4f}")
for label, r in (("pathwise", plain), ("mixed", mixed)):
    print(f"      {label:8s} {r.price[0]:.4f} +- {r.price_se[0]:.4f}")
print("input        COS    pathwise AAD (se)       mixed AAD (se)")
for i, name in enumerate(plain.names):
    a, sa, c, sc = plain.grad[0, i], plain.grad_se[0, i], mixed.grad[0, i], mixed.grad_se[0, i]
    print(f"{name:8s} {ref[i]:9.4f}  {a:9.4f} ({sa:7.4f})   {c:9.4f} ({sc:7.4f})")

second = hm.greeks(term, F, K, T, mixed=True, second="F", **kw)
e = 0.05
ref2 = (cos_grad(term, K, F + e) - cos_grad(term, K, F - e))[:, 0] / (2 * e)
print("\nF row of the Hessian, mixed estimator, against differences of the COS gradient")
print("input      COS        AAD (se)")
for i, name in enumerate(second.names):
    hv, sh = second.hess[0, i], second.hess_se[0, i]
    print(f"{name:8s} {ref2[i]:9.5f}  {hv:9.5f} ({sh:.5f})")

print("\nd2Price/dv0^2, tape over duals, mixed estimator, against COS")
print("  xi      paths        COS          AAD (se)")
for xi in (0.3, 0.5, 0.9):
    flat = replace(term, xi=xi)
    up, dn = replace(flat, v0=flat.v0 + 1e-3), replace(flat, v0=flat.v0 - 1e-3)
    volga = (cos_grad(up, K) - cos_grad(dn, K))[1, 0] / 2e-3
    for n in (200_000, 800_000, 3_200_000):
        r = hm.greeks(flat, F, K, T, STEPS, n, "aad", mixed=True, second="v0", seed=1)
        print(f"{xi:4.1f}  {n:9,d}  {volga:9.2f}  {r.hess[0, 1]:12.2f} ({r.hess_se[0, 1]:.2f})")

buckets = [1, 2, 4, 8, 16, 32, 64]
runs = {"price": ("price", False), "aad": ("aad", False), "preacc": ("preacc", False)}
runs |= {"forward": ("forward", False), "bump": ("bump", False)}
runs |= {"price mixed": ("price", True), "aad mixed": ("aad", True)}
runs |= {"preacc mixed": ("preacc", True)}
cost = {k: [] for k in runs}
params = (F, h.v0, h.kappa, h.xi, h.rho)
for m in buckets:
    theta = np.full(m, h.theta)
    for key, (method, mix) in runs.items():
        best = np.inf
        for _ in range(3):
            t0 = time.perf_counter()
            core.heston_qe_greeks(
                params, theta, T, K, STEPS, 20_000, method, mix, seed=3, threads=1
            )
            best = min(best, time.perf_counter() - t0)
        cost[key].append(best)
print("\nsingle thread, 20,000 paths, 64 steps: time relative to pricing alone")
print("inputs  price ms    aad  preacc  forward    bump  aad mixed  preacc mixed")
for i, m in enumerate(buckets):
    base = {k: cost["price mixed" if "mixed" in k else "price"][i] for k in runs}
    rel = [cost[k][i] / base[k] for k in runs if not k.startswith("price")]
    row = "  ".join(f"{x:6.2f}" for x in rel)
    print(f"{5 + m:6d}  {1e3 * cost['price'][i]:8.1f}  {row}")
best = np.inf
for _ in range(3):
    t0 = time.perf_counter()
    core.heston_qe_greeks(
        params, np.asarray(term.theta), T, K, STEPS, 20_000, "aad", True, seed=3, threads=1, row=1
    )
    best = min(best, time.perf_counter() - t0)
print(f"gradient and v0 Hessian row, 9 inputs: {best / cost['price mixed'][2]:.2f} mixed pricings")

steps = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6]
noise = {}
for xi in (0.9, 0.25):
    flat = replace(h, xi=xi)
    truth = cos_grad(replace(term, xi=xi, theta=(h.theta,), knots=(T,)), K)[1, 0]
    print(f"\ndPrice/dv0 at xi = {xi}, 200,000 paths, COS {truth:.3f}")
    for mix in (False, True):
        a = hm.greeks(flat, F, K, T, STEPS, 200_000, mixed=mix, seed=7)
        b = [hm.greeks(flat, F, K, T, STEPS, 200_000, "bump", mix, bump=e, seed=7) for e in steps]
        noise[xi, mix] = (a.grad_se[0, 1], [r.grad_se[0, 1] for r in b])
        label = "mixed" if mix else "pathwise"
        print(f"  {label:8s} AAD         {a.grad[0, 1]:8.3f} +- {a.grad_se[0, 1]:.3f}")
        for e, r in zip(steps, b, strict=True):
            print(f"  {label:8s} bump {e:7.0e} {r.grad[0, 1]:8.3f} +- {r.grad_se[0, 1]:.3f}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150)
ax = axes[0]
n_in = [5 + m for m in buckets]
labels = {
    "aad": "adjoint, expression templates",
    "preacc": "adjoint, QE steps preaccumulated",
    "forward": "forward (8 tangents a sweep)",
    "bump": "central bumps",
}
for key in ("aad", "preacc", "forward", "bump"):
    rel = np.array(cost[key]) / np.array(cost["price"])
    ax.plot(n_in, rel, "o-", color=COLORS[key], ms=3.5, lw=1.6, label=labels[key])
ax.set_xscale("log")
ax.set_yscale("log")
ax.xaxis.set_major_locator(FixedLocator(n_in))
ax.xaxis.set_major_formatter(FormatStrFormatter("%d"))
ax.xaxis.set_minor_locator(NullLocator())
ax.yaxis.set_major_locator(FixedLocator([2, 3, 5, 10, 20, 50, 100]))
ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
ax.yaxis.set_minor_locator(NullLocator())
ax.set_xlabel("inputs (F, v0, kappa, xi, rho and the theta buckets)")
ax.set_ylabel("time for price and gradient / time for price")
ax.set_title("cost of the full gradient, Heston QE, 64 steps", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=9)

ax = axes[1]
for mix, ls in ((False, "-"), (True, "--")):
    se_aad, se_bump = noise[0.9, mix]
    label = "mixed" if mix else "pathwise"
    ax.plot(steps, se_bump, "o" + ls, color=COLORS["bump"], ms=3.5, lw=1.6, label=f"{label} bump")
    ax.axhline(se_aad, color=COLORS["aad"], ls=ls, lw=1.4, label=f"{label} AAD")
ax.set_xscale("log")
ax.set_yscale("log")
ax.invert_xaxis()
ax.xaxis.set_minor_locator(NullLocator())
ax.set_xlabel("relative bump size")
ax.set_ylabel("standard error of dPrice/dv0, 200,000 paths")
ax.set_title("ATM dPrice/dv0 at xi = 0.9: noise against bump size", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=9)
for ax in axes:
    ax.grid(True, color=GRID, lw=0.6, which="both")
    ax.tick_params(colors=INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
fig.tight_layout()
fig.savefig(docs / "aad_greeks.png")
print("wrote docs/aad_greeks.png")
