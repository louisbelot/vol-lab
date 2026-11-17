import warnings
from pathlib import Path

import numpy as np

from vollab import chains, rates, slices, surface, viewer

warnings.filterwarnings("ignore", category=RuntimeWarning)
docs = Path(__file__).resolve().parent.parent / "docs"

chain = chains.load_snapshot(chains.snapshots("SPY")[-1])
curve = rates.bill_curve(chain.time.date(), max_age=np.inf)
smiles = sorted(surface.surface(chain, rate=curve, american=True), key=lambda s: s.T)
smiles = [s for s in smiles if s.T < 1.0]
sl = slices.fit(smiles)
stamp = chain.time.strftime("%Y-%m-%d %H:%M UTC")

k = np.linspace(-0.45, 0.2, 131)
T = np.geomspace(smiles[0].T, smiles[-1].T, 48)
data = {"grid": viewer.grid(sl, k, T, smiles), "quotes": viewer.quotes(smiles, sl)}
sub = (
    f"Spot {chain.spot:.2f}, Cboe delayed quotes at {stamp}. {len(smiles)} expiries from "
    f"{round(365 * smiles[0].T)} to {round(365 * smiles[-1].T)} days, one SVI slice each, fitted "
    "from the longest expiry down under butterfly and calendar constraints. Local vol is Dupire "
    "in closed form on the slices. The surfaces stop at the 5 and 95 delta quotes."
)
out = docs / "spy_surface.html"
out.write_text(viewer.page("SPY volatility surface", sub, data), encoding="utf-8")
iv = np.array(data["grid"]["iv"], dtype=float)
lv = np.array(data["grid"]["lv"], dtype=float)
print(
    f"{len(smiles)} expiries, grid {iv.shape}, implied {100 * np.nanmin(iv):.1f} to "
    f"{100 * np.nanmax(iv):.1f}%, local {100 * np.nanmin(lv):.1f} to {100 * np.nanmax(lv):.1f}%"
)
print(f"wrote {out.name}, {out.stat().st_size / 1024:.0f} kB")
