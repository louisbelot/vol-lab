import time
import warnings
from pathlib import Path

import numpy as np

from vollab import backtest, chains, essvi, rates, slices, surface, svi, viewer

warnings.filterwarnings("ignore", category=RuntimeWarning)
docs = Path(__file__).resolve().parent.parent / "docs" / "img"

snaps = [chains.load_snapshot(p) for p in chains.snapshots("SPY")]
sessions = backtest.last_per_session(backtest.quote_events(snaps, root="SPY"))
k = np.linspace(-0.45, 0.2, 91)


def quoted(s):
    return np.sum(np.isfinite(svi.smile_weights(s)) & np.isfinite(s.w))


pages = []
for e in sessions:
    t0 = time.perf_counter()
    c = e.chain
    curve = rates.bill_curve(c.time.date(), max_age=np.inf)
    smiles = sorted(surface.surface(c, rate=curve, american=True), key=lambda s: s.T)
    smiles = [s for s in smiles if 2 / 365 < s.T < 1.0 and quoted(s) >= 8]
    sl = slices.fit(smiles)
    ext = essvi.fit(smiles, [svi.fit_smile(s, no_butterfly=True) for s in smiles])
    T = np.geomspace(smiles[0].T, smiles[-1].T, 36)
    day = backtest.session_day(e.time)
    note = (
        f"{day}: SPY {e.spot:.2f}, Cboe delayed quotes at {c.time:%Y-%m-%d %H:%M} UTC, "
        f"{len(smiles)} expiries from {round(365 * smiles[0].T)} to "
        f"{round(365 * smiles[-1].T)} days."
    )
    pages.append(viewer.snapshot(str(day), note, sl, k, T, smiles, ext))
    iv = np.array(pages[-1]["grid"]["iv"], dtype=float)
    ev = np.array(pages[-1]["grid"]["essvi"], dtype=float)
    print(
        f"{day}  {len(smiles):2d} expiries  implied {100 * np.nanmin(iv):5.1f} to "
        f"{100 * np.nanmax(iv):5.1f}%  slices vs eSSVI max gap {100 * np.nanmax(abs(iv - ev)):.2f}"
        f" pts  {time.perf_counter() - t0:.1f} s"
    )

sub = (
    "One SVI slice per expiry, fitted from the longest expiry down under butterfly and "
    "calendar constraints, next to one eSSVI surface (Hendriks and Martini) fitted to all "
    "expiries at once. Local vol is Dupire in closed form on the slices. Surfaces stop at "
    "the 5 and 95 delta quotes; expiries under two days or with fewer than eight two-sided "
    "quotes are left out."
)
out = docs / "spy_surface.html"
out.write_text(viewer.page("SPY volatility surface", sub, pages), encoding="utf-8")
print(f"wrote {out.name}, {len(pages)} sessions, {out.stat().st_size / 1024:.0f} kB")
