import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ndtr

from vollab import chains, rates, slices, surface
from vollab import double_barrier as db
from vollab import firstexit as fe
from vollab import vannavolga as vv

warnings.filterwarnings("ignore", category=RuntimeWarning)
LV, BS, WYS, MKT, FIT, TIED, GRID, INK = (
    "#52514e",
    "#9b9a95",
    "#eb6834",
    "#7d5ba6",
    "#2a78d6",
    "#3a9a5b",
    "#e3e2de",
    "#52514e",
)
docs = Path(__file__).resolve().parent.parent / "docs" / "img"
XS = (0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10)
WIDTHS = (0.03, 0.04, 0.05, 0.06, 0.08, 0.10)
UPS = (0.03, 0.05, 0.08, 0.10)
TRAIN_DAYS, TRAIN_XS = (20, 30, 47), (0.03, 0.05, 0.08)
N_SD = 8.0


def setup(path, max_T):
    chain = chains.load_snapshot(path)
    curve = rates.bill_curve(chain.time.date(), max_age=np.inf)
    smiles = sorted(surface.surface(chain, rate=curve, american=True), key=lambda s: s.T)
    smiles = [s for s in smiles if s.T < max_T]
    return chain, smiles, slices.fit(smiles)


def contracts(S):
    out = []
    for x in XS:
        out.append(("down one-touch", x, S * (1 - x), np.inf, None))
        out.append(("up one-touch", x, 0.0, S * (1 + x), None))
    out += [("double no-touch", w, S * (1 - w), S * (1 + w), None) for w in WIDTHS]
    out += [("up-and-out call", x, 0.0, S * (1 + x), S) for x in UPS]
    return out


def price_expiry(chain, smiles, sl, days, which=None):
    S = chain.spot
    s = min(smiles, key=lambda s: abs(s.T * 365 - days))
    j = [x.T for x in smiles].index(s.T)
    T, D = s.T, s.D
    r = -np.log(D) / T
    q = r - np.log(s.F / S) / T
    n = int(np.busday_count(chain.time.date(), np.datetime64(s.expiry, "D")))
    dt = T / n
    iv = np.sqrt(sl.slices[j].w(s.k) / T)
    cd = ndtr(-s.k / (iv * np.sqrt(T)) + 0.5 * iv * np.sqrt(T))
    idx = [int(np.argmin(np.abs(cd - d))) for d in (0.75, 0.5, 0.25)]
    pillars, vols = s.K[idx], iv[idx]
    atm = vols[1]
    lvf = sl.spot_vol(S, r, q)
    rows = []
    for kind, x, Lg, Ug, K in contracts(S):
        if which is not None and kind not in which:
            continue
        far = np.exp(N_SD * atm * np.sqrt(T))
        L, U = max(Lg, S / far), min(Ug, S * far)

        def fn(spot, v, L=L, U=U, K=K):
            Ls, Us = db.bgk(L, U, v, dt)
            if K is None:
                return db.no_touch(spot, Ls, Us, T, r, v, q) / D
            return db.price(spot, K, Ls, Us, T, r, v, q)

        Ls, Us = db.bgk(L, U, atm, dt)
        Ls, Us = (Ls if Lg > 0.0 else 0.0), (Us if np.isfinite(Ug) else np.inf)
        g = fe.gamma(S, Ls, Us, T, r, q, atm)
        lv = db.pde(S, K, L, U, T, r, lvf, q, n_mon=n, nx=800, nt=24 * n).price
        p = vv.parts(fn, S, T, r, q, pillars, vols)
        wys = vv.exotic(
            fn, S, T, r, q, pillars, vols, survival=fe.survival(S, Ls, Us, T, r - q, atm)
        )
        rows.append(
            dict(
                kind=kind,
                x=x,
                days=days,
                actual=round(T * 365),
                lv=lv / (D if K is None else 1.0),
                parts=p,
                surv=g.survival,
                exit=g.exit,
                wystup=wys,
                touch="one-touch" in kind,
                train=False,
            )
        )
    return rows, (r, q, atm, n, pillars, vols, T)


def as_reported(row, value):
    return 1.0 - value if row["touch"] else value


t0 = time.perf_counter()
paths = chains.snapshots("SPY")
chain, smiles, sl = setup(paths[-1], 0.5)
stamp = chain.time.strftime("%Y-%m-%d %H:%M UTC")
S = chain.spot
print(f"SPY {S} at {stamp}, {len(smiles)} expiries fitted in {time.perf_counter() - t0:.0f}s")
print("days  fixings  r      q      atm    pillars (vol %)")
rows = []
for days in (9, 20, 30, 47, 69, 104):
    rs, (r, q, atm, n, pillars, vols, T) = price_expiry(chain, smiles, sl, days)
    rows += rs
    pv = ", ".join(f"{K:.0f} at {100 * v:.2f}" for K, v in zip(pillars, vols, strict=True))
    print(f"{round(T * 365):4d}  {n:7d}  {r:.4f} {q:.4f} {100 * atm:5.2f}  {pv}")
print(f"{len(rows)} contracts priced through the local vol PDE in {time.perf_counter() - t0:.0f}s")

train = [r for r in rows if r["touch"] and r["days"] in TRAIN_DAYS and r["x"] in TRAIN_XS]
for r in train:
    r["train"] = True
tp = [r["parts"] for r in train]
y = [r["lv"] for r in train]
fits = {
    "fitted, survival": ("surv", vv.fit_weights(tp, [r["surv"] for r in train], y)),
    "fitted, exit time": ("exit", vv.fit_weights(tp, [r["exit"] for r in train], y)),
    "fitted, exit, a = c": ("exit", vv.fit_weights(tp, [r["exit"] for r in train], y, tied=True)),
}
used = sorted({r["actual"] for r in train})
print(f"\nweights fitted to {len(train)} one-touches ({used} days, barriers {TRAIN_XS})")
for name, (_, w) in fits.items():
    print(f"  {name:20s} a={w.a:6.3f}  b={w.b:6.3f}  c={w.c:6.3f}")

methods = {
    "BS at ATM vol": lambda r: r["parts"].bs,
    "VV, full": lambda r: sum(r["parts"]),
    "VV x survival": lambda r: r["wystup"],
    "market, survival": lambda r: vv.attenuated([r["parts"]], r["surv"], vv.MARKET_SURVIVAL)[0],
    "market, exit time": lambda r: vv.attenuated([r["parts"]], r["exit"], vv.MARKET_EXIT)[0],
}
for name, (gname, w) in fits.items():
    methods[name] = lambda r, g=gname, w=w: vv.attenuated([r["parts"]], r[g], w)[0]


groups = {
    "train": train,
    "one-touch, other barriers": [
        r for r in rows if r["touch"] and r["days"] in TRAIN_DAYS and not r["train"]
    ],
    "one-touch, other expiries": [r for r in rows if r["touch"] and r["days"] not in TRAIN_DAYS],
    "double no-touch": [r for r in rows if r["kind"] == "double no-touch"],
    "up-and-out call": [r for r in rows if r["kind"] == "up-and-out call"],
}
live = {
    k: [r for r in v if 0.01 < as_reported(r, r["lv"]) < 0.99 or r["kind"] == "up-and-out call"]
    for k, v in groups.items()
}


def rmse(rs, f):
    e = np.array([f(r) - r["lv"] for r in rs])
    return 100 * np.sqrt(np.mean(e**2))


print("\nRMSE against the local vol PDE, cents per 1 of notional (calls: cents per share)")
head = "".join(f"{k[:14]:>16s}" for k in live)
print(f"{'':20s}{head}")
print(f"{'contracts':20s}" + "".join(f"{len(v):16d}" for v in live.values()))
table = {}
for name, f in methods.items():
    table[name] = [rmse(v, f) for v in live.values()]
    print(f"{name:20s}" + "".join(f"{e:16.3f}" for e in table[name]))

sub_days = next(r["actual"] for r in rows if r["days"] == 30)
print(
    f"\ndown one-touch at {sub_days} days (probability): "
    "LV, BS, VV x surv, market exit, fitted exit a = c"
)
for r in rows:
    if r["kind"] == "down one-touch" and r["days"] == 30:
        vals = [r["lv"]] + [methods[m](r) for m in ("BS at ATM vol", "VV x survival")]
        vals += [methods["market, exit time"](r), methods["fitted, exit, a = c"](r)]
        print(f"  {r['x']:4.0%}  " + "  ".join(f"{as_reported(r, v):.4f}" for v in vals))

print("\nout of sample in time: weights from the latest snapshot, 30 day one-touch and DNT")
print("date        spot     contracts   BS     VV x surv   market exit   fitted exit a = c")
seen = {chain.time.date()}
past = []
for path in paths[:-1]:
    if len(past) == 3:
        break
    day = path.name.split("_")[1][:8]
    if any(str(d).replace("-", "") == day for d in seen):
        continue
    c, sm, sp = setup(path, 0.25)
    seen.add(c.time.date())
    rs, _ = price_expiry(c, sm, sp, 30, which=("down one-touch", "up one-touch", "double no-touch"))
    rs = [r for r in rs if 0.01 < as_reported(r, r["lv"]) < 0.99]
    errs = [
        rmse(rs, methods[m])
        for m in ("BS at ATM vol", "VV x survival", "market, exit time", "fitted, exit, a = c")
    ]
    past.append((c.time.date(), errs))
    print(f"{c.time.date()}  {c.spot:7.2f}  {len(rs):9d}  " + "  ".join(f"{e:8.3f}" for e in errs))
print(f"total {time.perf_counter() - t0:.0f}s")

fig, axes = plt.subplots(2, 2, figsize=(11, 8), dpi=150)
ax = axes[0, 0]
sub = [r for r in rows if r["kind"] == "down one-touch" and r["days"] == 30]
xs = 100 * np.array([r["x"] for r in sub])
for name, color, style in (
    ("BS at ATM vol", BS, "s--"),
    ("VV x survival", WYS, "o-"),
    ("market, exit time", MKT, "^-"),
    ("fitted, exit, a = c", FIT, "D-"),
):
    err = [100 * (as_reported(r, methods[name](r)) - as_reported(r, r["lv"])) for r in sub]
    ax.plot(xs, err, style, color=color, ms=4, lw=1.3, label=name)
ax.axhline(0.0, color=INK, lw=0.8)
ax.set_xlabel("barrier distance below spot (%)")
ax.set_ylabel("error against local vol (cents per 1)")
ax.set_title(f"down one-touch, {sub[0]['actual']} days", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8)

ax = axes[0, 1]
sub = [r for r in rows if r["kind"] == "double no-touch" and r["days"] == 30]
ws = 100 * np.array([r["x"] for r in sub])
for name, color, style in (
    ("BS at ATM vol", BS, "s--"),
    ("VV x survival", WYS, "o-"),
    ("market, exit time", MKT, "^-"),
    ("fitted, exit, a = c", FIT, "D-"),
):
    ax.plot(ws, [100 * (methods[name](r) - r["lv"]) for r in sub], style, color=color, ms=4, lw=1.3)
ax.axhline(0.0, color=INK, lw=0.8)
ax.set_xlabel("band half-width (%)")
ax.set_ylabel("error against local vol (cents per 1)")
ax.set_title(f"double no-touch, {sub[0]['actual']} days (out of sample)", loc="left", fontsize=10)

ax = axes[1, 0]
g = np.linspace(0.0, 1.0, 101)
three = fits["fitted, exit time"][1]
pa, pv = three.p(g)
ax.plot(g, pa, "-", color=TIED, lw=1.5, label="fitted a, b, c: p vanna")
ax.plot(g, pv, "--", color=TIED, lw=1.5, label="fitted a, b, c: p volga")
ax.plot(g, vv.MARKET_EXIT.p(g)[0], "-", color=MKT, lw=1.5, label="market: both, a = c = 1")
tied = fits["fitted, exit, a = c"][1]
ax.plot(g, tied.p(g)[0], "-", color=FIT, lw=1.5, label=f"fitted: both, a = c = {tied.a:.2f}")
low = min(pv.min(), 0.0) - 0.2
ax.plot(
    [r["exit"] for r in train],
    np.full(len(train), low),
    "|",
    color=INK,
    ms=8,
    label="training gammas",
)
dnt = [r["exit"] for r in live["double no-touch"]]
ax.plot(dnt, np.full(len(dnt), low + 0.25), "|", color=WYS, ms=8, label="DNT gammas")
ax.set_xlabel("expected first exit time / T")
ax.set_ylabel("weight")
ax.set_title("attenuation weights against gamma", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=7, loc="upper left")

ax = axes[1, 1]
names = ["BS at ATM vol", "VV x survival", "market, exit time", "fitted, exit, a = c"]
colors = [BS, WYS, MKT, FIT]
labels = ["train", "OT other\nbarriers", "OT other\nexpiries", "DNT"]
pos = np.arange(len(labels))
width = 0.2
for i, (name, color) in enumerate(zip(names, colors, strict=True)):
    ax.bar(pos + (i - 1.5) * width, table[name][: len(labels)], width, color=color, label=name)
ax.set_xticks(pos, labels, fontsize=8)
ax.set_ylabel("RMSE (cents per 1)")
ax.set_title("RMSE against local vol, touch contracts", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8)
for ax in axes.flat:
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
fig.suptitle(
    f"SPY ({stamp}): calibrated vanna-volga weights against the slice local vol PDE",
    x=0.01,
    ha="left",
    fontsize=11,
    color=INK,
)
fig.tight_layout()
fig.savefig(docs / "spy_vv_weights.png")
print("wrote docs/img/spy_vv_weights.png")
