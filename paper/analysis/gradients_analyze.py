#!/usr/bin/env python
"""Gradient attributions of band H against its removal: same eligibility, species rules and recipient bootstrap (B = 2000,
seed 20261121) as masking.py and band_combinations_analyze.py. usage: gradients_analyze.py <model> [bag|win]"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "common")]
import numpy as np, pandas as pd, tp_common as X, masking as T
mod = sys.argv[1]; un = sys.argv[2] if len(sys.argv) > 2 else "bag"; fr = mod in T.FROZEN
O = X.OUT / "gradients"; T.SET = "heldout"
keys = T.fx_pre(mod)[0]["keys"]; us = [(k, r) for k in keys for r in T.ROUNDS]
q0 = np.load(X.OUT / "masking_heldout" / f"qarrays_{mod}_{'recording' if fr else 'window1'}.npz"); assert [str(k) for k in q0["keys"]] == [k for k, _ in us]
rec = np.array([keys.index(k) for k, _ in us]); n = len(us); keep, absent, dsp = q0["keep"].astype(bool), q0["absent"].astype(bool), q0["dsp"].astype(str)
sp = X.anura15(); dsi = np.array([sp.index(s) if s in sp else -1 for s in dsp]); Q = ("igS", "igS_total", "gxi", "igR", "f1", "f0", "fh")


def one(u):
    nm = f"{u[0]}__r{u[1]}.npz"
    if fr:
        z = np.load(O / mod / "units" / nm); return np.stack([z[f"{un}_{q}"].astype(float).reshape(2, 10, 15) for q in Q]), z["parity"].max()
    s = T.fn_spec(mod)[0]["seeds"]; g = [[np.load(O / mod / "fn" / f"{a}__s{k}" / nm) for k in s] for a in ("full", "bm10")]
    return np.stack([np.stack([np.stack([z[q].astype(float) for z in v]) for v in g]) for q in Q]), max(z["parity"].max() for v in g for z in v)


with ThreadPoolExecutor(8) as ex: R = list(ex.map(one, us))
par = max(r[1] for r in R); V = np.stack([r[0] for r in R]); q_ = {k: V[:, i] for i, k in enumerate(Q)}                 # [n, 2, seeds, 15]
gap = q_["f1"] - q_["f0"]; rel = np.abs(q_["igS_total"] - gap) / np.maximum(np.abs(gap), 1e-3); eR = np.abs(q_["igR"] - (q_["f1"] - q_["fh"]))
M = {k: v.mean(2) for k, v in q_.items()}; M["removal"] = M["f1"] - M["fh"]; M = {k: np.concatenate([v, v[:, :1] - v[:, 1:]], 1) for k, v in M.items()}
A = M["removal"]
if not fr or un == "bag":
    A0 = np.stack([q0[f"direct: tp - tp without band H|{a}"] for a in ("full", "bm10", "full-bm10")], 1); dA = float(np.abs(A - A0).max())
    MF = np.stack([q0[f"FreqRISE OLS (band H)|{a}"] for a in ("full", "bm10", "full-bm10")], 1); Sh = None
    if (p := X.OUT / "band_combinations" / f"values_{mod}.npz").exists():
        z = np.load(p); from math import factorial as f_; k = np.array([bin(s).count("1") for s in range(16)]); Sh = np.einsum("s,nsac->nac", np.array([f_(j) * f_(4 - j) / f_(5) for j in k]), z["Eff"])
else: dA, MF, Sh = float("nan"), None, None
bw = X.boot_weights(len(keys), 2000, 20261121); io = np.array([i for i in range(n) if dsi[i] >= 0 and keep[dsi[i]] and absent[i, dsi[i]]]); wu = bw[:, rec[io]]; s = wu.sum(1); assert len(io) == 369


def rb(x, y):
    mx, my = wu @ x / s, wu @ y / s
    return np.r_[np.corrcoef(x, y)[0, 1], (wu @ (x * y) / s - mx * my) / np.sqrt((wu @ x**2 / s - mx**2) * (wu @ y**2 / s - my**2))]


def track(q):
    P = np.zeros(2001); m = 0
    for sn in X.SPECIES:
        c = sp.index(sn); m1 = (dsp == sn) & absent[:, c]; m0 = (dsp != sn) & absent[:, c]
        if m1.sum() < 20: continue
        m += 1; w = np.r_[np.ones((1, len(keys))), bw][:, rec]; P += (w[:, m1] @ q[m1, c]) / w[:, m1].sum(1) - (w[:, m0] @ q[m0, c]) / w[:, m0].sum(1)
    assert m == 12; return P / m


row = lambda b: (float(b[0]), *X.ci(b[1:])); rows = []
for a, an in enumerate(("full", "bm10", "full-bm10")):
    d = lambda q: q[io, a, dsi[io]]; y = d(A); tA = track(A[:, a])
    E_ = {"igS": M["igS"], "gxi": M["gxi"], "igR": M["igR"], **({"masks500": MF} if MF is not None else {}), **({"shapley": Sh} if Sh is not None else {})}
    for nm, q in E_.items():
        x = d(q); nz = (np.abs(x) > 1e-9) & (np.abs(y) > 1e-9); tq = track(q[:, a]); o = dict(model=mod, unit=un if fr else "win", arm=an, estimate=nm, n=len(io))
        L = {"r_A": rb(x, y), "track": tq, "track_minus_A": tq - tA, "mean": np.r_[x.mean(), wu @ x / s]}
        if MF is not None: L["r_masks"] = rb(x, d(MF)); L["r_A_minus_masks"] = L["r_A"] - rb(d(MF), y)
        if Sh is not None: L["r_shapley"] = rb(x, d(Sh))
        for lab, b in L.items(): o[lab], o[lab + "_lo"], o[lab + "_hi"] = row(b)
        o.update(sd=float(x.std()), mean_A=float(y.mean()), sd_A=float(y.std()), track_A=float(tA[0]), n_nonzero=int(nz.sum()), sign=float((np.sign(x[nz]) == np.sign(y[nz])).mean()), max_abs_diff=float(np.abs(x - y).max())); rows.append(o)
D = pd.DataFrame(rows); tag = f"{mod}_{un if fr else 'win'}"; D.to_csv(O / f"rows_{tag}.csv", index=False); np.savez(O / f"values_{tag}.npz", io=io, dsi=dsi, rec=rec, **{k: M[k] for k in ("igS", "gxi", "igR", "removal")})
meta = dict(parity=par, max_A_diff=dA, n_inputs=n, completeness_rel_median=float(np.median(rel)), completeness_rel_p90=float(np.percentile(rel, 90)), igR_minus_removal_median=float(np.median(eR)), igR_minus_removal_max=float(eR.max()), share_f1f0_small=float((np.abs(gap) < 1e-3).mean()))
X.write_json(O / f"meta_{tag}.json", meta); print(mod, un, meta); pd.set_option("display.width", 250)
print(D[["arm", "estimate", "r_A", "r_A_lo", "r_A_hi", "sign", "n_nonzero", "track", "track_lo", "track_hi", "track_A", "mean", "mean_A", "sd", "sd_A"]].round(3).to_string())
