#!/usr/bin/env python
"""Does the effect of band H depend on the lower bands, and does allowing for that bring masking closer to removal?
Stored masked scores only (context_export.py), 500 held-out inputs, 500 antithetic masks each.
  F   sum of the 12 H coefficients of the additive regression (main analysis)
  G1  the same regression plus (share of H kept - 1/2) x (share of the six bands of 7-10 kHz kept - 1/2); predicted drop
      from all bands kept to H removed = F + gamma / 2
  G4  the same with one product per low group (0-2, 2-4, 4-7, 7-10 kHz); drop = F + sum(gamma) / 2
The masks come in complementary pairs, so products (even) are orthogonal to the main effects (odd): F is unchanged.
usage: context_size_analyze.py <model>  -> rows_<model>.csv, values_<model>.npz"""
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "common")]
import numpy as np, pandas as pd, tp_common as X, masking as T
mod = sys.argv[1]; O = X.OUT / "context_size"; d = np.load(O / f"Z_{mod}.npz")
base = "birdnet" if mod == "birdnet_noclip" else mod
unit = "recording" if base in T.FROZEN else "window1"
q0 = np.load(X.OUT / "masking_heldout" / f"qarrays_{base}_{unit}.npz")
keys = [str(k) for k in d["keys"]]; rec = np.array([keys.index(str(k)) for k in q0["keys"]]); n = len(rec)
keep, absent, dsp = q0["keep"].astype(bool), q0["absent"].astype(bool), q0["dsp"].astype(str)
sp = X.anura15(); dsi = np.array([sp.index(s) if s in sp else -1 for s in dsp])
G = [range(0, 4), range(4, 8), range(8, 14), range(14, 20)]; H = list(range(20, 32))
ARMS = ("full", "bm10", "full-bm10")
E = lambda a: np.stack([a[..., 0, :], a[..., 1, :], a[..., 0, :] - a[..., 1, :]], -2)          # add the arm difference
A = E(d["tp"] - d["hoff"])                                                                       # [n, 3, 15]
F, G1, G4 = (np.empty((n, 3, 15)) for _ in range(3)); gam = np.empty((n, 4, 3, 15)); r2 = np.empty((n, 3, 3, 15))
orth = 0.0
for i in range(n):
    M = d["M"][rec[i]].astype(float); Y = E(d["Z"][i].astype(float)); shp = Y.shape; y = Y.reshape(500, -1)
    h = M[:, H].mean(1) - .5; L = np.stack([M[:, list(g)].mean(1) - .5 for g in G], 1)
    D0 = np.column_stack([np.ones(500), M]); D1 = np.column_stack([D0, h * L[:, 3]]); D4 = np.column_stack([D0, h[:, None] * L])
    b0, b1, b4 = (np.linalg.lstsq(D, y, rcond=None)[0] for D in (D0, D1, D4))
    f = b0[1:33][H].sum(0); orth = max(orth, float(np.abs(b4[1:33][H].sum(0) - f).max()))
    F[i] = f.reshape(3, 15); G1[i] = (f + b1[33] / 2).reshape(3, 15); G4[i] = (f + b4[33:].sum(0) / 2).reshape(3, 15)
    gam[i] = b4[33:].reshape(4, 3, 15)
    # five-fold cross-validated R2 with complementary pairs kept together
    fold = np.random.default_rng(20261222).permutation(250) % 5; fold = np.r_[fold, fold]
    ss = ((y - y.mean(0)) ** 2).sum(0)
    for j, D in enumerate((D0, D1, D4)):
        e = np.empty_like(y)
        for k in range(5):
            t = fold != k; e[~t] = y[~t] - D[~t] @ np.linalg.lstsq(D[t], y[t], rcond=None)[0]
        with np.errstate(all="ignore"): r2[i, j] = np.where(ss > 1e-9, 1 - (e ** 2).sum(0) / ss, np.nan).reshape(3, 15)
par = float(np.abs(F[:, 2] - q0["FreqRISE OLS (band H)|full-bm10"]).max()), float(np.abs(A[:, 2] - q0["direct: tp - tp without band H|full-bm10"]).max())
bw = X.boot_weights(len(keys), 2000, 20261121)
io = np.array([i for i in range(n) if dsi[i] >= 0 and keep[dsi[i]] and absent[i, dsi[i]]]); wu = bw[:, rec[io]]; s = wu.sum(1)
print(mod, "eligible", len(io), "max |F - stored|, |A - stored|", par, "| max change of F by products", orth)


def rb(x, y):
    mx, my = wu @ x / s, wu @ y / s
    return np.r_[np.corrcoef(x, y)[0, 1], (wu @ (x * y) / s - mx * my) / np.sqrt((wu @ x**2 / s - mx**2) * (wu @ y**2 / s - my**2))]


def track(q):
    P = np.zeros(2001); k = 0
    for sn in X.SPECIES:
        c = sp.index(sn); m1 = (dsp == sn) & absent[:, c]; m0 = (dsp != sn) & absent[:, c]
        if m1.sum() < 20: continue
        k += 1; W = np.r_[np.ones((1, len(keys))), bw][:, rec]
        P += (W[:, m1] @ q[m1, c]) / W[:, m1].sum(1) - (W[:, m0] @ q[m0, c]) / W[:, m0].sum(1)
    assert k == 12; return P / k


row = lambda b: (float(b[0]), *X.ci(b[1:]))
R = []; V = {"F": F, "G1": G1, "G4": G4}
for a, an in enumerate(ARMS):
    x = {k: v[io, a, dsi[io]] for k, v in V.items()}; y = A[io, a, dsi[io]]; r = {k: rb(v, y) for k, v in x.items()}; tA = track(A[:, a])
    for k in V:
        e = x[k] - y; nz = (np.abs(x[k]) > 1e-9) & (np.abs(y) > 1e-9); eb = np.r_[e.mean(), wu @ e / s]; ab = np.r_[np.abs(e).mean(), wu @ np.abs(e) / s]
        a0 = np.abs(x["F"] - y); da = np.r_[(np.abs(e) - a0).mean(), wu @ (np.abs(e) - a0) / s]
        o = dict(model=mod, arm=an, estimate=k, n=len(io))
        for nm, b in (("r", r[k]), ("r_minus_rF", r[k] - r["F"]), ("mean_e", eb), ("mean_abs_e", ab), ("abs_e_minus_F", da), ("track_minus_A", track(V[k][:, a]) - tA)):
            o[nm], o[nm + "_lo"], o[nm + "_hi"] = row(b)
        o.update(median_abs_e=float(np.median(np.abs(e))), slope=float(np.polyfit(y, x[k], 1)[0]), sd=float(x[k].std()), sd_A=float(y.std()), n_nonzero=int(nz.sum()), sign=float((np.sign(x[k][nz]) == np.sign(y[nz])).mean()),
                 r2_cv=float(np.nanmedian(r2[io, ("F", "G1", "G4").index(k), a, dsi[io]])))
        R.append(o)
    for g, gn in enumerate(("0-2", "2-4", "4-7", "7-10")):
        v = gam[io, g, a, dsi[io]]; o = dict(model=mod, arm=an, estimate=f"gamma {gn}", n=len(io)); o["mean_e"], o["mean_e_lo"], o["mean_e_hi"] = row(np.r_[v.mean(), wu @ v / s]); o["median_abs_e"] = float(np.median(np.abs(v))); R.append(o)
D = pd.DataFrame(R); D.to_csv(O / f"rows_{mod}.csv", index=False)
np.savez(O / f"values_{mod}.npz", io=io, dsi=dsi, rec=rec, A=A, F=F, G1=G1, G4=G4, gamma=gam, r2=r2)
pd.set_option("display.width", 260); pd.set_option("display.max_columns", 50)
print(D[D.arm == "full-bm10"].drop(columns=["model", "arm"]).round(3).T.to_string())
