#!/usr/bin/env python
"""Agreement with removal within species, by ranks, and under resampling of the donors.
Stored values only: 369 donor outputs of the 500 held-out inputs. Estimates: 500 masks, the two mask halves (first partition),
Shapley, contexts k0..k3, gradient attributions. Statistics per arm and for full - bm10:
  r        Pearson over all outputs          rw   Pearson after subtracting species means (recomputed in every draw)
  rho      Spearman (weighted mid-ranks)     rb   Pearson over the 14 species means (point only)
Resampling, B = 2000, all models and methods share the draws: rec = recipients (the stored rule); file = recipients x donor
files; group = recipients x recordist groups (product of the two multiplicities). Tracking needs matching and other donors
for each of the 12 species; draws without them are left out and counted."""
import sys
from math import factorial as f_
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "common")]
import numpy as np, pandas as pd, tp_common as X, masking as T, rev_lib as RL
O = X.OUT / "within_species"; O.mkdir(exist_ok=True); C_ = X.OUT / "context_size"; S_ = X.OUT / "band_combinations"; G_ = X.OUT / "gradients"
MODELS = sys.argv[1].split(",")
T.SET = "heldout"; sp = X.anura15(); B = 2000; ARM = ("full", "bm10", "full-bm10")
q0 = np.load(X.OUT / "masking_heldout" / "qarrays_perch2n_recording.npz"); keys = list(dict.fromkeys(q0["keys"].astype(str))); rec = np.array([keys.index(k) for k in q0["keys"].astype(str)]); rd = q0["rounds"].astype(int)
don = X.donors("heldout", T.ROUNDS).set_index(["key", "round"]); dk = np.array([don.loc[(keys[r], q), "donor_key"] for r, q in zip(rec, rd)])
gt = RL.load_group_table(X.CODE / "experiments" / "dev_rev" / "recordist_groups.csv"); gr = {k: gt[RL.recordist_of(k)] for k in np.unique(dk)}
files, fi = np.unique(dk, return_inverse=True); groups, gi = np.unique([gr[k] for k in dk], return_inverse=True)
W0 = X.boot_weights(len(keys), B, 20261121)[:, rec]; rng = np.random.default_rng(20261223)
mult = lambda m: np.stack([np.bincount(rng.integers(0, m, m), minlength=m) for _ in range(B)]).astype(float)
W = {"rec": W0, "file": W0 * mult(len(files))[:, fi], "group": W0 * mult(len(groups))[:, gi]}
p = np.sort(np.random.default_rng(20261222).permutation(250)[:125]); H1 = np.r_[p, p + 250]; H2 = np.setdiff1d(np.arange(500), H1); Hb = np.arange(20, 32)
shw = np.array([f_(bin(s).count("1")) * f_(4 - bin(s).count("1")) / f_(5) for s in range(16)]); kk = np.array([bin(s).count("1") for s in range(16)])


def pear(w, x, y, d=None):
    """weighted Pearson per row of w; d = species index -> after removing weighted species means"""
    s = w.sum(1); xy, xx, yy = w @ (x * y), w @ (x * x), w @ (y * y)
    for g in ([np.ones(len(x), bool)] if d is None else [d == c for c in np.unique(d)]):
        n = w[:, g].sum(1); a, b = w[:, g] @ x[g], w[:, g] @ y[g]
        with np.errstate(all="ignore"): xy = xy - np.where(n > 0, a * b / n, 0); xx = xx - np.where(n > 0, a * a / n, 0); yy = yy - np.where(n > 0, b * b / n, 0)
    with np.errstate(all="ignore"): return xy / np.sqrt(xx * yy)


def ranks(w, x):
    """weighted mid-ranks [B, n]"""
    o = np.argsort(x, kind="stable"); u, inv = np.unique(np.where(np.abs(x) <= 1e-9, 0, x), return_inverse=True); G = np.zeros((len(u), len(x))); G[inv, np.arange(len(x))] = 1
    n = w @ G.T; return (np.cumsum(n, 1) - n / 2)[:, inv]


def spear(w, x, y):
    a, b = ranks(w, x), ranks(w, y); s = w.sum(1); ma, mb = (w * a).sum(1) / s, (w * b).sum(1) / s; a, b = a - ma[:, None], b - mb[:, None]
    return (w * a * b).sum(1) / np.sqrt((w * a * a).sum(1) * (w * b * b).sum(1))


rows, tr, loo, dump = [], [], [], {}
for mod in MODELS:
    base = "birdnet" if mod == "birdnet_noclip" else mod; q = np.load(X.OUT / "masking_heldout" / f"qarrays_{base}_{'recording' if base in T.FROZEN else 'window1'}.npz")
    assert np.array_equal(q["keys"].astype(str), q0["keys"].astype(str)) and np.array_equal(q["rounds"], q0["rounds"]); keep, absent, dsp = q["keep"].astype(bool), q["absent"].astype(bool), q["dsp"].astype(str)
    v = np.load(S_ / f"values_{mod}.npz"); io, dsi = v["io"], v["dsi"]; assert len(io) == 369 and np.array_equal(v["rec"], rec); d = dsi[io]
    Eff = v["Eff"]; E = {"masks500": v["F"], "shapley": np.einsum("s,nsac->nac", shw, Eff), **{f"k{j}": Eff[:, kk == j].mean(1) for j in range(4)}}; A = v["A"]
    z = np.load(C_ / f"Z_{mod}.npz"); half = {n: np.empty((500, 3, 15)) for n in ("half1", "half2")}; worst = 0.0
    for i in range(500):
        M = z["M"][rec[i]].astype(float) if i == 0 else Mz[rec[i]].astype(float)
        if i == 0: Mz, Zz = z["M"], z["Z"]
        Y = Zz[i].astype(float).reshape(500, -1)
        for n, h in (("half1", H1), ("half2", H2), ("all", np.arange(500))):
            f = np.linalg.lstsq(np.column_stack([np.ones(len(h)), M[h]]), Y[h], rcond=None)[0][1:][Hb].sum(0).reshape(2, 15); f = np.concatenate([f, f[:1] - f[1:]])
            if n == "all": worst = max(worst, float(np.abs(f - v["F"][i]).max()))
            else: half[n][i] = f
    E.update(half)
    gp = G_ / f"values_{mod}_{'bag' if mod in T.FROZEN else 'win'}.npz"
    if gp.exists(): g = np.load(gp); assert np.array_equal(g["io"], io); E["igS"], E["gxi"] = g["igS"], g["gxi"]
    print(mod, "max |F refit - stored|", worst, "estimates", list(E))
    for a, an in enumerate(ARM):
        x = {n: e[io, a, d] for n, e in E.items()}; y = A[io, a, d]
        if an == "full-bm10": dump.update({f"{mod}|{n}": e for n, e in x.items()}); dump[f"{mod}|removal"] = y
        pairs = [(n, x[n], y) for n in E] + [("half1~half2", x["half1"], x["half2"])] + [(f"{n}~masks500", x[n], x["masks500"]) for n in ("igS", "shapley") if n in x]
        one = np.ones((1, 369)); keepb = {}
        for n, u, t in pairs:
            o = dict(model=mod, arm=an, pair=n if "~" in n else n + "~removal")
            for st, fn in (("r", lambda w: pear(w, u, t)), ("rw", lambda w: pear(w, u, t, d)), ("rho", lambda w: spear(w, u, t))):
                o[st] = float(fn(one)[0])
                for k in W:
                    if st == "rho" and k != "rec": continue
                    b = fn(W[k][:, io]); keepb[n, st, k] = b; o[f"{st}_{k}_lo"], o[f"{st}_{k}_hi"] = X.ci(b); o[f"{st}_{k}_n"] = int(np.isfinite(b).sum())
            mu = np.array([[u[d == c].mean(), t[d == c].mean()] for c in np.unique(d)]); o["rb"] = float(np.corrcoef(mu.T)[0, 1])
            o["share_between_x"], o["share_between_y"] = (float(1 - sum(((e[d == c] - e[d == c].mean()) ** 2).sum() for c in np.unique(d)) / ((e - e.mean()) ** 2).sum()) for e in (u, t)); rows.append(o)
            if an == "full-bm10":
                L = [pear(one[:, m], u[m], t[m])[0] for m in (gi[io] != g_ for g_ in np.unique(gi[io]))]; big = np.bincount(gi[io]).argmax(); loo.append(dict(model=mod, pair=o["pair"], r=o["r"], loo_min=min(L), loo_max=max(L), without_largest=float(pear(one[:, gi[io] != big], u[gi[io] != big], t[gi[io] != big])[0]), n_largest=int((gi[io] == big).sum())))
        for st in ("r", "rw"):
            o = dict(model=mod, arm=an, pair=f"k3-k0", stat=st, est=[q_[st] for q_ in rows if q_["model"] == mod and q_["arm"] == an and q_["pair"] == "k3~removal"][0] - [q_[st] for q_ in rows if q_["model"] == mod and q_["arm"] == an and q_["pair"] == "k0~removal"][0])
            for k in W: b = keepb["k3", st, k] - keepb["k0", st, k]; o[f"{k}_lo"], o[f"{k}_hi"] = X.ci(b); o[f"{k}_n"] = int(np.isfinite(b).sum())
            tr.append(o)
        for n in ("masks500", "igS"):                                                     # tracking F - A
            if n not in E: continue
            D = E[n][:, a] - A[:, a]; pt, R = [], {k: 0 for k in W}; m_ = 0
            for sn in X.SPECIES:
                c = sp.index(sn); m1, m0 = (dsp == sn) & absent[:, c], (dsp != sn) & absent[:, c]
                if m1.sum() < 20: continue
                m_ += 1; pt.append(D[m1, c].mean() - D[m0, c].mean())
                for k, w in W.items():
                    with np.errstate(all="ignore"): R[k] = R[k] + (w[:, m1] @ D[m1, c]) / w[:, m1].sum(1) - (w[:, m0] @ D[m0, c]) / w[:, m0].sum(1)
            assert m_ == 12; o = dict(model=mod, arm=an, pair=f"track {n} - removal", stat="C", est=float(np.mean(pt)))
            for k in W: b = R[k] / 12; o[f"{k}_lo"], o[f"{k}_hi"] = X.ci(b); o[f"{k}_n"] = int(np.isfinite(b).sum())
            tr.append(o)
tag = "_".join(MODELS); pd.DataFrame(rows).to_csv(O / f"corr_{tag}.csv", index=False); pd.DataFrame(tr).to_csv(O / f"track_{tag}.csv", index=False); pd.DataFrame(loo).to_csv(O / f"loo_{tag}.csv", index=False)
pd.DataFrame(dict(recipient=np.array(keys)[rec[io]], round=rd[io], donor=dk[io], group=groups[gi[io]], species=np.array(sp)[d], **dump)).to_csv(O / f"units_{tag}.csv", index=False)
print("files", len(files), "groups", len(groups), "| eligible files", len(set(dk[io])), "groups", len(set(gi[io]))); pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); R = pd.DataFrame(rows); R = R[R.arm == "full-bm10"]
print(R[["model", "pair", "r", "r_rec_lo", "r_rec_hi", "r_file_lo", "r_file_hi", "r_group_lo", "r_group_hi", "rw", "rw_rec_lo", "rw_rec_hi", "rw_group_lo", "rw_group_hi", "rho", "rb", "share_between_x", "share_between_y"]].round(2).to_string()); print(pd.DataFrame(tr).query("arm=='full-bm10'").round(3).to_string()); print(pd.DataFrame(loo).round(3).to_string())
