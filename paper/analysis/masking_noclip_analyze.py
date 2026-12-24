#!/usr/bin/env python
"""ANALYZE stage of masking_noclip.py: BirdNET masking versus removal under K1 (stored rule), K2 and K4 (no clipping).
Same 500 held-out inputs, eligibility, species rules and recipient bootstrap (B = 2000, seed 20261121) as the main analysis."""
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "common")]
import numpy as np, pandas as pd
import tp_common as X, masking_noclip as Q, masking as T


class A: set = "heldout"


pre, Ms, rows, out = Q.setup(A)
keys = pre["keys"]; H = pre["groups"]["H"]
don = X.donors("heldout", T.ROUNDS).set_index(["key", "round"])
us = [(k, r) for k in keys for r in T.ROUNDS]
miss = [u for u in us if not (out / f"{u[0]}__r{u[1]}.npz").exists()]
print("inputs", len(us), "missing", len(miss)); assert not miss, miss[:5]
sp = X.anura15(); q0 = np.load(T.OUTA / "qarrays_birdnet_recording.npz")
keep, absent = q0["keep"].astype(bool), q0["absent"].astype(bool)
assert [str(k) for k in q0["keys"]] == [k for k, _ in us] and [int(r) for r in q0["rounds"]] == [r for _, r in us]
rec = np.array([keys.index(k) for k, _ in us])
dsp = np.array([don.loc[u, "donor_species"] for u in us]); dsi = np.array([sp.index(s) if s in sp else -1 for s in dsp])


def hvec(M):
    """weights w[N] with w @ y = sum of the OLS coefficients of band H (intercept + 32 indicators)"""
    D = np.column_stack([np.ones(len(M)), M.astype(np.float64)])
    return np.linalg.pinv(D)[1:][H].sum(0)


half = np.sort(np.random.default_rng(20261222).permutation(250)[:125]); h1 = np.r_[half, half + 250]
h2 = np.setdiff1d(np.arange(500), h1)
W = {k: (hvec(Ms[i]), hvec(Ms[i][h1]), hvec(Ms[i][h2])) for i, k in enumerate(keys)}
RULE = ("K1", "K2", "K4"); C = 15
val = {(c, m, a): np.empty((len(us), C)) for c in RULE for m in ("F", "F1", "F2", "A") for a in ("full", "bm10")}
worst = 0.0
for i, (k, r) in enumerate(us):
    z = np.load(out / f"{k}__r{r}.npz"); worst = max(worst, float(z["k1_max_abs_diff"]))
    for c in RULE:
        s = "4" if c == "K4" else "2"; g = (lambda v: np.clip(v, Q.FLOOR, -Q.FLOOR)) if c == "K1" else (lambda v: v)
        Z = g(z["Z" + s].astype(np.float64)).reshape(500, 2, 10, C).mean(2)
        d = (g(z[f"tp_K{s}"].astype(np.float64)) - g(z[f"hoff_K{s}"].astype(np.float64))).reshape(2, 10, C).mean(1)
        for j, a in enumerate(("full", "bm10")):
            val[(c, "F", a)][i] = W[k][0] @ Z[:, j]; val[(c, "F1", a)][i] = W[k][1] @ Z[h1, j]
            val[(c, "F2", a)][i] = W[k][2] @ Z[h2, j]; val[(c, "A", a)][i] = d[j]
for c in RULE:
    for m in ("F", "F1", "F2", "A"):
        val[(c, m, "full-bm10")] = val[(c, m, "full")] - val[(c, m, "bm10")]
st = {"F": "FreqRISE OLS (band H)", "A": "direct: tp - tp without band H"}
par = {m: float(np.abs(val[("K1", m, "full-bm10")] - q0[f"{st[m]}|full-bm10"]).max()) for m in st}
print("max K1 score difference", worst, "| max |K1 - stored| F, A:", par)
bw = X.boot_weights(len(keys), 2000, 20261121)
agg = lambda v, w: (np.bincount(rec, v * w, len(keys)), np.bincount(rec, w, len(keys)))


def track(q, mp):
    P, B, n = [], [], 0
    for s in X.SPECIES:
        c = sp.index(s); m1 = ((dsp == s) & absent[:, c]).astype(float); m0 = ((dsp != s) & absent[:, c]).astype(float)
        if m1.sum() < mp: continue
        (a, b), (e, f) = agg(q[:, c], m1), agg(q[:, c], m0); n += 1
        P.append(a.sum() / b.sum() - e.sum() / f.sum())
        with np.errstate(all="ignore"): B.append((bw @ a) / (bw @ b) - (bw @ e) / (bw @ f))
    return float(np.mean(P)), np.nanmean(np.stack(B), 0), n, P


ok = np.array([dsi[i] >= 0 and keep[dsi[i]] and absent[i, dsi[i]] for i in range(len(us))]); io = np.where(ok)[0]
wu = bw[:, rec[io]]


def corr(x, y):
    s = wu.sum(1); mx, my = wu @ x / s, wu @ y / s
    b = (wu @ (x * y) / s - mx * my) / np.sqrt((wu @ x**2 / s - mx**2) * (wu @ y**2 / s - my**2))
    return [float(np.corrcoef(x, y)[0, 1]), *X.ci(b)]


R1, R2 = [], []
for c in RULE:
    for a in ("full", "bm10", "full-bm10"):
        for mp in (20, 5):
            f, d = track(val[(c, "F", a)], mp), track(val[(c, "A", a)], mp)
            R1.append(dict(rule=c, arm=a, min_matches=mp, n_species=f[2], F=f[0], F_lo=X.ci(f[1])[0], F_hi=X.ci(f[1])[1], A=d[0], A_lo=X.ci(d[1])[0], A_hi=X.ci(d[1])[1],
                           F_minus_A=f[0] - d[0], lo=X.ci(f[1] - d[1])[0], hi=X.ci(f[1] - d[1])[1], mean_abs_species_diff=float(np.mean(np.abs(np.array(f[3]) - d[3])))))
        v = {m: val[(c, m, a)][io, dsi[io]] for m in ("F", "F1", "F2", "A")}
        e = v["F"] - v["A"]; nz = (np.abs(v["F"]) > 1e-9) & (np.abs(v["A"]) > 1e-9); fl = np.abs(v["A"]) <= 1e-9
        R2.append(dict(rule=c, arm=a, n=len(io), **dict(zip(("r_FA", "r_FA_lo", "r_FA_hi"), corr(v["F"], v["A"]))), **dict(zip(("r_halves", "r_halves_lo", "r_halves_hi"), corr(v["F1"], v["F2"]))),
                       r_F1A=corr(v["F1"], v["A"])[0], r_F2A=corr(v["F2"], v["A"])[0], mean_e=float(e.mean()), mean_e_lo=X.ci((wu @ e) / wu.sum(1))[0], mean_e_hi=X.ci((wu @ e) / wu.sum(1))[1],
                       median_abs_e=float(np.median(np.abs(e))), sd_F=float(v["F"].std()), sd_A=float(v["A"].std()), n_A_zero=int(fl.sum()), n_F_zero=int((np.abs(v["F"]) <= 1e-9).sum()),
                       n_nonzero=int(nz.sum()), sign_agreement=float(np.mean(np.sign(v["F"][nz]) == np.sign(v["A"][nz])))))
        if c == "K1": base = fl
o = out.parent
for nm, R in (("noclip_tracking", R1), ("noclip_donor_outputs", R2)):
    d = pd.DataFrame(R); d.to_csv(o / f"{nm}.csv", index=False); print(d.round(4).to_string())
np.savez(o / "noclip_values.npz", units=np.array([f"{k}__r{r}" for k, r in us])[io], **{f"{c}|{m}|{a}": val[(c, m, a)][io, dsi[io]] for c, m, a in val})
X.write_json(o / "noclip_meta.json", {"max_k1_score_diff": worst, "max_k1_vs_stored": par, "n_inputs": len(us), "n_donor_outputs": len(io)})
