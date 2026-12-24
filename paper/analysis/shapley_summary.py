#!/usr/bin/env python
"""Five-band combinations: correlation of the context averages of the band-H effect with its removal effect (369 held-out
donor outputs, unfiltered minus band-matched). Input: values_<model>.npz of band_combinations_analyze.py; recipient
bootstrap B = 2000. Writes shapley_contexts.csv into the same folder.

  python paper/analysis/shapley_summary.py"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import locations as L  # noqa: E402
P = OUT = L.OUT / "band_combinations"
bw = np.stack([np.bincount(r, minlength=250) for r in np.random.default_rng(20261121).integers(0, 250, size=(2000, 250))]).astype(float)
k = np.array([bin(s).count("1") for s in range(16)]); rows = []
for m in ("birdnet", "birdnet_noclip", "perch2n", "perch_ft_partial", "perch_ft_full"):
    f = P / f"values_{m}.npz"
    if not f.exists(): print("missing", m); continue
    z = np.load(f); io, dsi, rec = z["io"], z["dsi"], z["rec"]; w = bw[:, rec[io]]; s = w.sum(1); d = lambda q: q[io, 2, dsi[io]]
    E = z["Eff"]; K = [d(E[:, k == j].mean(1)) for j in range(5)]; A, F = d(z["A"]), d(z["F"]); assert np.abs(K[4] - A).max() < 1e-12
    q = dict(masks500=F, shapley=np.mean(K, 0), without_A=np.mean(K[:4], 0), **{f"k{j}": K[j] for j in range(4)}, **{f"no_{g}": d(E[:, 15 - (1 << j)]) for j, g in enumerate(("0_2", "2_4", "4_7", "7_10"))})

    def rb(x, y=A):
        mx, my = w @ x / s, w @ y / s
        return np.r_[np.corrcoef(x, y)[0, 1], (w @ (x * y) / s - mx * my) / np.sqrt((w @ x**2 / s - mx**2) * (w @ y**2 / s - my**2))]
    r = {n: rb(x) for n, x in q.items()}
    for n, x in q.items():
        o = dict(model=m, arm="full-bm10", estimate=n, n=len(io), median_abs_e=float(np.median(np.abs(x - A))), sd=float(x.std()))
        for lab, b in (("r_A", r[n]), ("r_A_minus_masks", r[n] - r["masks500"]), ("r_A_minus_k0", r[n] - r["k0"])):
            o[lab], o[lab + "_lo"], o[lab + "_hi"] = float(b[0]), *np.percentile(b[1:], [2.5, 97.5])
        rows.append(o)
D = pd.DataFrame(rows); D.to_csv(OUT / "shapley_contexts.csv", index=False)
pd.set_option("display.width", 220); print(D.drop(columns=["arm", "n"]).round(3).to_string())
