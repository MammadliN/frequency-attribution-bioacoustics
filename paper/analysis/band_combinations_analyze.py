#!/usr/bin/env python
"""Exact five-band Shapley value of band H against its removal and against the 500-mask regression, 500 held-out inputs.
Same eligibility, species rules and recipient bootstrap (B = 2000, seed 20261121) as masking.py.
v(S) = seed-mean score with the bands in S kept; H effect in context S = v(S + H) - v(S) for the 16 sets S of low bands.
  shapley  sum over S of |S|! (4-|S|)! / 5! x effect      banzhaf  plain mean of the 16 effects
  k0..k3   mean effect over the contexts with k low bands kept (k4 = removal A itself)
usage: band_combinations_analyze.py <model|birdnet_noclip>"""
import sys
from math import factorial as f_
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "common")]
import numpy as np, pandas as pd, tp_common as X, masking as T
from concurrent.futures import ThreadPoolExecutor
mod = sys.argv[1]; base = "birdnet" if mod == "birdnet_noclip" else mod
O = X.OUT / "band_combinations"; T.SET = "heldout"
keys = T.fx_pre(base)[0]["keys"]; us = [(k, r) for k in keys for r in T.ROUNDS]
unit = "recording" if base in T.FROZEN else "window1"
q0 = np.load(X.OUT / "masking_heldout" / f"qarrays_{base}_{unit}.npz")
assert [str(k) for k in q0["keys"]] == [k for k, _ in us]
rec = np.array([keys.index(k) for k, _ in us]); n = len(us)
keep, absent, dsp = q0["keep"].astype(bool), q0["absent"].astype(bool), q0["dsp"].astype(str)
sp = X.anura15(); dsi = np.array([sp.index(s) if s in sp else -1 for s in dsp])


def one(u):
    nm = f"{u[0]}__r{u[1]}.npz"
    if base in T.FROZEN:
        z = np.load(O / base / "units" / nm); v = z["k2" if mod == "birdnet_noclip" else "bag"]
        return v.reshape(32, 2, 10, 15).astype(float).mean(2), z["parity"].max()
    s = T.fn_spec(base)[0]["seeds"]
    q = [[np.load(O / base / "fn" / f"{a}__s{k}" / nm) for k in s] for a in ("full", "bm10")]
    return np.stack([np.mean([z["z"].astype(float) for z in g], 0) for g in q], 1), max(z["parity"].max() for g in q for z in g)


with ThreadPoolExecutor(8) as ex:
    R = list(ex.map(one, us))
V = np.stack([r[0] for r in R]); par = max(r[1] for r in R)                                        # [n, 32, 2, 15]
V = np.concatenate([V, V[:, :, :1] - V[:, :, 1:]], 2)                                             # + full-bm10
S = np.arange(16); k = np.array([bin(s).count("1") for s in S]); Eff = V[:, S + 16] - V[:, S]      # [n, 16, 3, 15]
w = np.array([f_(j) * f_(4 - j) / f_(5) for j in k]); assert abs(w.sum() - 1) < 1e-12
Q = {"shapley": np.einsum("s,nsac->nac", w, Eff), "banzhaf": Eff.mean(1), **{f"k{j}": Eff[:, k == j].mean(1) for j in range(4)}}
Q["no_7_10"] = Eff[:, 7]                                                                          # only the neighbour 7-10 kHz missing
A = Eff[:, 15]
F = np.stack([q0[f"FreqRISE OLS (band H)|{a}"] for a in ("full", "bm10", "full-bm10")], 1)
A0 = np.stack([q0[f"direct: tp - tp without band H|{a}"] for a in ("full", "bm10", "full-bm10")], 1)
if mod == "birdnet_noclip":
    z = np.load(X.OUT / "context_size" / "values_birdnet_noclip.npz"); F, A0 = z["F"], z["A"]
Q["masks500"] = F
# completeness: Shapley values of all five bands add up to v(all) - v(none)
tot = np.zeros_like(A)
for g in range(5):
    for c in range(32):
        if not c >> g & 1:
            j = bin(c).count("1"); tot += f_(j) * f_(4 - j) / f_(5) * (V[:, c | 1 << g] - V[:, c])
comp = float(np.abs(tot - (V[:, 31] - V[:, 0])).max())
print(mod, "inputs", n, "| parity with stored scores (single seeds)", par, "| max |A - stored A|", float(np.abs(A - A0).max()), "| completeness", comp)
bw = X.boot_weights(len(keys), 2000, 20261121)
io = np.array([i for i in range(n) if dsi[i] >= 0 and keep[dsi[i]] and absent[i, dsi[i]]]); wu = bw[:, rec[io]]; s = wu.sum(1); assert len(io) == 369


def rb(x, y):
    mx, my = wu @ x / s, wu @ y / s
    return np.r_[np.corrcoef(x, y)[0, 1], (wu @ (x * y) / s - mx * my) / np.sqrt((wu @ x**2 / s - mx**2) * (wu @ y**2 / s - my**2))]


def track(q, mp=20):
    P = np.zeros(2001); m = 0
    for sn in X.SPECIES:
        c = sp.index(sn); m1 = (dsp == sn) & absent[:, c]; m0 = (dsp != sn) & absent[:, c]
        if m1.sum() < mp: continue
        m += 1; W = np.r_[np.ones((1, len(keys))), bw][:, rec]
        P += (W[:, m1] @ q[m1, c]) / W[:, m1].sum(1) - (W[:, m0] @ q[m0, c]) / W[:, m0].sum(1)
    assert m == 12; return P / m


row = lambda b: (float(b[0]), *X.ci(b[1:])); rows = []
for a, an in enumerate(("full", "bm10", "full-bm10")):
    d = lambda q: q[io, a, dsi[io]]; y = d(A); tA = track(A[:, a]); f = d(F); rF = rb(f, y)
    for nm, q in Q.items():
        x = d(q); e = x - y; nz = (np.abs(x) > 1e-9) & (np.abs(y) > 1e-9); tq = track(q[:, a])
        o = dict(model=mod, arm=an, estimate=nm, n=len(io)); r_ = rb(x, y)
        for lab, b in (("r_A", r_), ("r_A_minus_masks", r_ - rF), ("r_masks", rb(x, f)), ("mean_e", np.r_[e.mean(), wu @ e / s]), ("track", tq), ("track_minus_A", tq - tA), ("track_minus_masks", tq - track(F[:, a]))):
            o[lab], o[lab + "_lo"], o[lab + "_hi"] = row(b)
        o.update(median_abs_e=float(np.median(np.abs(e))), mean=float(x.mean()), sd=float(x.std()), sd_A=float(y.std()), n_nonzero=int(nz.sum()), sign=float((np.sign(x[nz]) == np.sign(y[nz])).mean()))
        rows.append(o)
D = pd.DataFrame(rows); D.to_csv(O / f"rows_{mod}.csv", index=False)
np.savez(O / f"values_{mod}.npz", io=io, dsi=dsi, rec=rec, Eff=Eff, F=F, A=A)
X.write_json(O / f"meta_{mod}.json", {"parity": par, "max_A_diff": float(np.abs(A - A0).max()), "completeness": comp, "n_inputs": n})
pd.set_option("display.width", 260); print(D[D.arm == "full-bm10"].drop(columns=["model", "arm"]).round(3).T.to_string())
