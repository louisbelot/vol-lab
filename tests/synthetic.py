import numpy as np

from vollab import surface


def smiles(w, T, half_spread=0.005):
    out = []
    for t in T:
        k = np.linspace(-0.4 - 0.4 * np.sqrt(t), 0.15 + 0.2 * np.sqrt(t), 40)
        iv = np.sqrt(w(k, t) / t)
        K = 100.0 * np.exp(k)
        out.append(
            surface.Smile(
                np.datetime64("2027-01-01"),
                t,
                100.0,
                1.0,
                K,
                iv,
                iv - half_spread,
                iv + half_spread,
                K,
                K,
            )
        )
    return out
