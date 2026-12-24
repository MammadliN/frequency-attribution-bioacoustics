"""ANALYZE stage of run_band.py (band-use XAI check). A-dev only.

Value = bag logit z (lin pooling) of the frozen heads, mean over the configured seeds inside every bootstrap resample.
Bootstrap = recordings (recipients) with replacement, the same resamples for every variant (paired), B from config.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

import band_ops as B


class Data:
    def __init__(self, ctx) -> None:
        self.ctx = ctx
        root = ctx.root
        self.plan = json.loads((root / "plan.json").read_text())
        self.keys = self.plan["keys"]
        self.n = len(self.keys)
        self.heads = json.loads((root / "scores" / "heads.json").read_text())
        self.sp = ctx.species
        self.C = len(self.sp)
        tr = np.load(ctx.u_run / "eval" / "val_truth.npz")
        idx = {str(k): i for i, k in enumerate(tr["keys"])}
        self.Y = tr["Y_bag"].astype(bool)[[idx[k] for k in self.keys]]
        self.keep = self.Y.sum(0) >= int(ctx.cfg["min_pos"])
        self.planted = np.array([s in ctx.planted for s in self.sp])
        self._z: Dict[str, np.ndarray] = {}
        Bn = int(ctx.cfg["bootstrap"])
        rng = np.random.default_rng(int(ctx.cfg["boot_seed"]))
        self.bidx = rng.integers(0, self.n, size=(Bn, self.n))
        self.bw = np.stack([np.bincount(r, minlength=self.n) for r in self.bidx]).astype(np.float64)  # [B, n]
        self.don = pd.read_csv(root / "donors.csv", keep_default_na=False)

    def raw(self, var: str) -> np.ndarray:
        if var not in self._z:
            self._z[var] = np.load(self.ctx.root / "scores" / f"{var}.npy")
        return self._z[var]

    def hid(self, arm: str, loss: str, ck: str) -> List[int]:
        return [j for j, h in enumerate(self.heads) if h["arm"] == arm and h["loss"] == loss and h["ck"] == ck]

    def z(self, var: str, arm: str, loss: str, ck: str) -> np.ndarray:
        """[n, seeds, C]"""
        return self.raw(var)[:, self.hid(arm, loss, ck), :].astype(np.float64)

    def groups(self) -> List[Tuple[str, str, str]]:
        g = []
        for h in self.heads:
            t = (h["arm"], h["loss"], h["ck"])
            if t not in g:
                g.append(t)
        return g


def ci(boot: np.ndarray) -> Tuple[float, float]:
    lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
    return lo, hi


def wmean(D: Data, x: np.ndarray, m: np.ndarray = None) -> Tuple[np.ndarray, np.ndarray]:
    """Point and bootstrap mean over recordings of x [n, ...] (optional 0/1 mask m [n, ...])."""
    if m is None:
        m = np.ones_like(x)
    m = m.astype(np.float64)
    num = np.nansum(x * m, 0)
    den = m.sum(0)
    pt = num / np.where(den > 0, den, np.nan)
    flat_x = np.nan_to_num(x * m).reshape(D.n, -1)
    flat_m = m.reshape(D.n, -1)
    bn = D.bw @ flat_x
    bd = D.bw @ flat_m
    bt = (bn / np.where(bd > 0, bd, np.nan)).reshape((D.bw.shape[0],) + x.shape[1:])
    return pt, bt


def species_rows(D: Data, eff: np.ndarray, base: Dict[str, Any], mask: np.ndarray = None) -> List[Dict[str, Any]]:
    """eff [n, C] -> per species rows + aggregates (kept / planted / non-planted / contrast)."""
    pt, bt = wmean(D, eff, mask)
    rows = []
    for c, s in enumerate(D.sp):
        lo, hi = ci(bt[:, c])
        rows.append({**base, "species": s, "planted": bool(D.planted[c]), "kept": bool(D.keep[c]),
                     "est": pt[c], "lo": lo, "hi": hi})
    agg = {"mean_kept": D.keep, "mean_planted": D.keep & D.planted, "mean_nonplanted": D.keep & ~D.planted}
    vals = {}
    for name, sel in agg.items():
        a, b = np.nanmean(pt[sel]), np.nanmean(bt[:, sel], 1)
        vals[name] = (a, b)
        lo, hi = ci(b)
        rows.append({**base, "species": name, "est": a, "lo": lo, "hi": hi})
    a = vals["mean_planted"][0] - vals["mean_nonplanted"][0]
    b = vals["mean_planted"][1] - vals["mean_nonplanted"][1]
    lo, hi = ci(b)
    rows.append({**base, "species": "planted_minus_nonplanted", "est": a, "lo": lo, "hi": hi})
    return rows


# --------------------------------------------------------------------------------------------------------------

def deletion(D: Data) -> pd.DataFrame:
    rows = []
    cb = list(D.ctx.cfg["ctrl_bands_hz"])
    for recip in ("clean", "cue"):
        base = f"{recip}_shap_31"
        K = len(D.ctx.cfg["edges_hz"])
        vs = {f"{recip}_shap_{2 ** (K - 1) - 1:02d}": "zero_H"}
        vs.update({f"{recip}_zero_{c}": f"zero_{c}" for c in cb})
        vs.update({f"{recip}_road_{c}": f"road_{c}" for c in ["H"] + cb})
        if recip == "clean":
            vs["clean_ttbm10"] = "ttbm10"
        for arm, loss, ck in D.groups():
            z0 = D.z(base, arm, loss, ck)
            for var, label in vs.items():
                eff = (D.z(var, arm, loss, ck) - z0).mean(1)
                rows += species_rows(D, eff, {"recip": recip, "op": label, "arm": arm, "loss": loss, "ck": ck})
    return pd.DataFrame(rows)


def cmap_keyvars(cfg: Dict[str, Any]) -> List[str]:
    """Variants of the cmAP table: the FNJV / field transplants of every configured round
    (fnjv_rounds, field_rounds)."""
    out = ["clean_shap_15", "clean_ttbm10", "clean_road_H", "clean_zero_c8", "clean_zero_c5", "clean_zero_c2"]
    for src, R in (("fnjv", int(cfg["fnjv_rounds"])), ("field", int(cfg["field_rounds"]))):
        for r in range(R):
            out += [f"clean_tp_{src}_r{r}", f"clean_tp_pr_{src}_r{r}"]
    return out


def cmap_delta(D: Data) -> pd.DataFrame:
    import devu_work as work

    keyvars = cmap_keyvars(D.ctx.cfg)
    have = {v["name"] for v in D.plan["variants"]}
    if set(keyvars) - have:
        raise RuntimeError(f"cmAP variants not in the plan: {sorted(set(keyvars) - have)[:4]}")
    kept = np.where(D.keep)[0]
    rows = []
    for arm in ("full", "bm10", D.ctx.cfg["pc_heads"]):
        for loss in D.ctx.cfg["losses"]:
            ck = "best_micro"

            def cm(var):
                Z = D.z(var, arm, loss, ck)            # [n, seeds, C]
                pt = np.mean([np.mean([work.ap(D.Y[:, c], Z[:, s, c]) for c in kept]) for s in range(Z.shape[1])])
                bt = np.array([np.mean([np.mean([work.ap(D.Y[ix, c], Z[ix, s, c]) for c in kept])
                                        for s in range(Z.shape[1])]) for ix in D.bidx])
                return pt, bt
            p0, b0 = cm("clean_shap_31")
            rows.append({"variant": "clean_shap_31 (original)", "arm": arm, "loss": loss, "ck": ck, "cmAP5": p0})
            for v in keyvars:
                p1, b1 = cm(v)
                lo, hi = ci(b1 - b0)
                rows.append({"variant": v, "arm": arm, "loss": loss, "ck": ck, "cmAP5": p1, "delta": p1 - p0,
                             "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def tracking(D: Data) -> pd.DataFrame:
    """Transplant: does the score of species s rise when the transplanted band comes from species s?"""
    rows = []
    cfg = D.ctx.cfg
    srcs = [("fnjv", int(cfg["fnjv_rounds"])), ("fnjvplant", int(cfg["fnjv_rounds"])), ("field", int(cfg["field_rounds"]))]
    kidx = {k: i for i, k in enumerate(D.keys)}
    for src, R in srcs:
        dsrc = "fnjv" if src == "fnjvplant" else src
        dd = D.don[D.don["src"] == dsrc]
        dsp = np.empty((D.n, R), dtype=object)
        for r in dd.itertuples():
            if int(r.round) < R:
                dsp[kidx[r.key], int(r.round)] = str(r.donor_species).split()
        HAS = np.array([[[s in (dsp[i, r] or []) for r in range(R)] for i in range(D.n)] for s in D.sp], float)  # C,n,R
        GRP = np.array([[any(x in D.ctx.planted for x in (dsp[i, r] or [])) for r in range(R)] for i in range(D.n)], float)
        for arm, loss, ck in D.groups():
            z0 = D.z("clean_shap_31", arm, loss, ck).mean(1)
            tot = np.stack([D.z(f"clean_tp_{src}_r{r}", arm, loss, ck).mean(1) - z0 for r in range(R)], 1)  # n,R,C
            con = np.stack([(D.z(f"clean_tp_{src}_r{r}", arm, loss, ck) - D.z(f"clean_tp_pr_{src}_r{r}", arm, loss, ck)
                             ).mean(1) for r in range(R)], 1)
            for ename, E in (("total", tot), ("content", con)):
                base = {"src": src, "effect": ename, "arm": arm, "loss": loss, "ck": ck}
                # mean effect over all pairs and kept species
                allm = E[:, :, D.keep].mean((1, 2))
                pt, bt = wmean(D, allm)
                lo, hi = ci(bt)
                rows.append({**base, "stat": "mean_effect_all_species", "species": "all", "est": pt, "lo": lo, "hi": hi})
                # species-specific tracking
                Ts, Tb, used = [], [], []
                for c, s in enumerate(D.sp):
                    has = HAS[c]
                    absent = (~D.Y[:, c]).astype(float)[:, None] * np.ones((1, R))
                    m1, m0 = has * absent, (1 - has) * absent
                    npairs = int(m1.sum())
                    if npairs < int(cfg["min_donor_pairs"]):
                        continue
                    e = E[:, :, c]
                    n1, d1 = (e * m1).sum(1), m1.sum(1)
                    n0, d0 = (e * m0).sum(1), m0.sum(1)
                    pt = n1.sum() / d1.sum() - n0.sum() / d0.sum()
                    bt = (D.bw @ n1) / (D.bw @ d1) - (D.bw @ n0) / (D.bw @ d0)
                    lo, hi = ci(bt)
                    rows.append({**base, "stat": "tracking_species", "species": s, "planted": bool(D.planted[c]),
                                 "n_pairs_donor_s": npairs, "est": pt, "lo": lo, "hi": hi})
                    if D.keep[c]:
                        Ts.append(pt)
                        Tb.append(bt)
                        used.append(s)
                if Ts:
                    lo, hi = ci(np.mean(Tb, 0))
                    rows.append({**base, "stat": "tracking_species_mean", "species": " ".join(used), "est": np.mean(Ts),
                                 "lo": lo, "hi": hi})
                # group tracking for the planted cue (donor in planted species vs not), planted species as targets
                if src != "field":
                    grp = GRP
                    Gp, Gb = [], []
                    for c in np.where(D.keep & D.planted)[0]:
                        absent = (~D.Y[:, c]).astype(float)[:, None] * np.ones((1, R))
                        m1, m0 = grp * absent, (1 - grp) * absent
                        e = E[:, :, c]
                        n1, d1, n0, d0 = (e * m1).sum(1), m1.sum(1), (e * m0).sum(1), m0.sum(1)
                        Gp.append(n1.sum() / d1.sum() - n0.sum() / d0.sum())
                        Gb.append((D.bw @ n1) / (D.bw @ d1) - (D.bw @ n0) / (D.bw @ d0))
                    lo, hi = ci(np.mean(Gb, 0))
                    rows.append({**base, "stat": "tracking_planted_group", "species": "planted (kept)",
                                 "est": float(np.mean(Gp)), "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def shapley(D: Data) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    K = len(D.ctx.cfg["edges_hz"])
    names = [f"B{k + 1}" for k in range(K - 1)] + ["H"]
    rows, faith, rnd = [], [], []
    orders = B.all_orders(K)
    phis: Dict[Tuple, np.ndarray] = {}
    for recip in ("clean", "cue"):
        for arm, loss, ck in D.groups():
            V = np.stack([D.z(f"{recip}_shap_{m:02d}", arm, loss, ck) for m in range(2 ** K)])   # 32,n,S,C
            for meth, fn in (("shapley", B.shapley_from_table), ("banzhaf_rise", B.banzhaf_from_table)):
                phi = fn(V).mean(2)                                                               # K,n,C
                if meth == "shapley":
                    phis[(recip, arm, loss, ck)] = fn(V).mean(1)                                   # K,S,C (rand check)
                for k in range(K):
                    base = {"recip": recip, "method": meth, "band": names[k], "arm": arm, "loss": loss, "ck": ck}
                    rows += species_rows(D, phi[k], base)
                pm = phi.mean(1)                                                                   # K,C
                share = pm[-1] / np.abs(pm).sum(0)
                for c, s in enumerate(D.sp):
                    rows.append({"recip": recip, "method": meth, "band": "H_share_of_abs", "arm": arm, "loss": loss,
                                 "ck": ck, "species": s, "planted": bool(D.planted[c]), "kept": bool(D.keep[c]),
                                 "est": share[c]})
                if meth != "shapley":
                    continue
                vbar = V.mean((1, 2))                                                              # 32,C
                for c, s in enumerate(D.sp):
                    if not D.keep[c]:
                        continue
                    o = tuple(np.argsort(-pm[:, c]))
                    del_all = np.array([B.curve_auc(B.deletion_curve(vbar[:, c], od)) for od in orders])
                    ins_all = np.array([B.curve_auc(B.insertion_curve(vbar[:, c], od)) for od in orders])
                    ds = B.curve_auc(B.deletion_curve(vbar[:, c], o))
                    is_ = B.curve_auc(B.insertion_curve(vbar[:, c], o))
                    faith.append({"recip": recip, "arm": arm, "loss": loss, "ck": ck, "species": s,
                                  "planted": bool(D.planted[c]), "order": " ".join(names[k] for k in o),
                                  "del_auc_shap": ds, "del_auc_random_mean": del_all.mean(),
                                  "del_frac_orders_le": float((del_all <= ds + 1e-12).mean()),
                                  "ins_auc_shap": is_, "ins_auc_random_mean": ins_all.mean(),
                                  "ins_frac_orders_ge": float((ins_all >= is_ - 1e-12).mean())})
    # model randomisation: Spearman between trained and randomised-head Shapley profiles (bands x kept species)
    from scipy.stats import spearmanr

    for recip, arm in (("clean", "full"), ("cue", D.ctx.cfg["pc_heads"]), ("clean", D.ctx.cfg["pc_heads"])):
        tr = phis[(recip, arm, "bce", "best_micro")]
        ra = phis[(recip, f"rand_{arm}", "bce", "best_micro")]
        S = tr.shape[1]
        rho_tr_rand = [spearmanr(tr[:, s, D.keep].ravel(), ra[:, s, D.keep].ravel())[0] for s in range(S)]
        rho_seeds = [spearmanr(tr[:, s, D.keep].ravel(), tr[:, (s + 1) % S, D.keep].ravel())[0] for s in range(S)]
        rnd.append({"recip": recip, "arm": arm, "rho_trained_vs_random_mean": float(np.mean(rho_tr_rand)),
                    "rho_trained_vs_random_max": float(np.max(rho_tr_rand)),
                    "rho_between_trained_seeds_mean": float(np.mean(rho_seeds)),
                    "pass_randomisation": bool(np.max(rho_tr_rand) < 0.8)})
    return pd.DataFrame(rows), pd.DataFrame(faith), pd.DataFrame(rnd)


def tcav(D: Data) -> pd.DataFrame:
    import pamwsl.birdnet as bn

    ctx = D.ctx
    train, _ = ctx.tables()

    def dirs(arm):
        return [Path(ctx.paths["data_root"]) / "cache" / ctx.ucfg["cache_folder"] / "full" / ctx.encoder / arm]

    def fmean(arm, keys):
        out = []
        ds = dirs(arm)
        for k in keys:
            f = next(d / bn.npz_name(k) for d in ds if (d / bn.npz_name(k)).exists())
            out.append(bn.load_npz(f)[0].mean(0))
        return np.stack(out)
    allk = list(train["key"].astype(str))
    plk = list(train.loc[train["label_code"].isin(ctx.planted), "key"].astype(str))
    Ff, Fb = fmean("full", allk), fmean("bm10", allk)
    Pp, Pb = fmean(ctx.cfg["pc_heads"], plk), fmean("bm10", plk)
    unit = lambda v: v / np.linalg.norm(v)   # noqa: E731
    cavs = {"cav_highband": unit((Ff - Fb).mean(0)), "cav_cue": unit((Pp - Pb).mean(0))}
    rng = np.random.default_rng(B.seed_of("tcav", ctx.encoder))
    rnd = []
    for _ in range(int(ctx.cfg["tcav_random"])):
        p = rng.permutation(len(Ff))
        h = len(p) // 2
        rnd.append(unit(Ff[p[:h]].mean(0) - Ff[p[h:]].mean(0)))
    rnd = np.stack(rnd)
    # bag factor g [heads, n, C]: dz/d(eps) = (W v)_c * g_c
    heads = D.heads
    hsel = [j for j, h in enumerate(heads) if h["ck"] == "best_micro"]
    import torch

    Ws, bs = [], []
    for j in hsel:
        h = heads[j]
        if h["path"] == "random":
            Ws.append(None)
            bs.append(None)
            continue
        st = torch.load(h["path"], map_location="cpu", weights_only=True)
        Ws.append(st["linear.weight"].numpy().astype(np.float64))
        bs.append(st["linear.bias"].numpy().astype(np.float64))
    bags = [bn.load_npz(ctx.root / "emb" / "clean_shap_31" / f"{k}.npz")[0].astype(np.float64) for k in D.keys]
    rows = []
    groups = {}
    for jj, j in enumerate(hsel):
        if Ws[jj] is None:
            continue
        groups.setdefault((heads[j]["arm"], heads[j]["loss"]), []).append(jj)
    for (arm, loss), members in groups.items():
        G = []        # per seed [n, C]
        for jj in members:
            W, b = Ws[jj], bs[jj]
            g = np.empty((D.n, D.C))
            for i, E in enumerate(bags):
                L = E @ W.T + b
                p = 1 / (1 + np.exp(-L))
                S1, S2 = p.sum(0) + 1e-8, (p * p).sum(0)
                bp = S2 / S1
                dbp = (p * (1 - p) * (2 * p * S1 - S2) / S1 ** 2).sum(0)
                inside = (bp > 1e-6) & (bp < 1 - 1e-6)
                g[i] = np.where(inside, dbp / (bp * (1 - bp)), 0.0)
            G.append(g)
        Wm = [Ws[jj] for jj in members]
        for cname, v in cavs.items():
            for c, s in enumerate(D.sp):
                pos = D.Y[:, c]
                if pos.sum() < int(ctx.cfg["min_pos"]):
                    continue
                d = np.stack([G[t][pos, c] * (Wm[t][c] @ v) for t in range(len(members))])     # seeds, npos
                mag = float(d.mean())
                score = float((d > 0).mean())
                nul = np.array([np.mean([G[t][pos, c].mean() * (Wm[t][c] @ r) for t in range(len(members))])
                                for r in rnd])
                pval = float((1 + np.sum(np.abs(nul) >= abs(mag))) / (1 + len(nul)))
                cos = float(np.mean([Wm[t][c] @ v / np.linalg.norm(Wm[t][c]) for t in range(len(members))]))
                rows.append({"cav": cname, "arm": arm, "loss": loss, "species": s, "planted": bool(D.planted[c]),
                             "tcav_score": score, "magnitude": mag, "null_abs_q95": float(np.quantile(np.abs(nul), 0.95)),
                             "p_random": pval, "cos_w_cav": cos})
    return pd.DataFrame(rows)


def ig_summary(D: Data, p: Path = None) -> pd.DataFrame:
    p = p or D.ctx.root / "analysis" / "ig.npz"
    if not p.exists():
        return pd.DataFrame()
    z = np.load(p, allow_pickle=True)
    ig, z1, z0, recip = z["ig"], z["z1"], z["z0"], z["recip"]
    arms = list(z["arms"])
    C = D.C
    comp = np.abs(ig.sum(2) - (z1 - z0)) / (np.abs(z1 - z0) + 1e-6)
    rows = [{"stat": "completeness_rel_error_median", "est": float(np.median(comp))}]
    kidx = {k: i for i, k in enumerate(D.keys)}
    for r in ("clean", "cue"):
        sel = recip == r
        rec_i = np.array([kidx[k] for k in z["keys"][sel]])
        for a, arm in enumerate(arms):
            igH = ig[sel][:, a * C:(a + 1) * C, -1]                          # windows, C
            share = np.abs(ig[sel][:, a * C:(a + 1) * C, -1]).sum(0) / np.abs(ig[sel][:, a * C:(a + 1) * C, :]).sum((0, 2))
            # bootstrap over windows (one per recording) by recording weights
            w = D.bw[:, rec_i]
            bt = (w @ igH) / w.sum(1, keepdims=True)
            pt = igH.mean(0)
            pl, npl = D.keep & D.planted, D.keep & ~D.planted
            cpt = pt[pl].mean() - pt[npl].mean()
            cb = bt[:, pl].mean(1) - bt[:, npl].mean(1)
            lo, hi = ci(cb)
            rows.append({"stat": "IG_H_planted_minus_nonplanted", "recip": r, "arm": arm, "est": cpt, "lo": lo, "hi": hi})
            lo, hi = ci(bt[:, D.keep].mean(1))
            rows.append({"stat": "IG_H_mean_kept", "recip": r, "arm": arm, "est": pt[D.keep].mean(), "lo": lo, "hi": hi})
            rows.append({"stat": "IG_H_share_of_abs_mean_kept", "recip": r, "arm": arm, "est": float(share[D.keep].mean())})
    return pd.DataFrame(rows)


def run_cmap(ctx) -> None:
    """Rewrite only analysis/cmap_delta.csv (all rounds) on finished scores; the other ANALYZE files
    are not touched."""
    import os

    D = Data(ctx)
    out = ctx.root / "analysis"
    cm = cmap_delta(D)
    tmp = out / "cmap_delta.csv.tmp"
    cm.to_csv(tmp, index=False)
    os.replace(tmp, out / "cmap_delta.csv")
    ctx.log(f"CMAP: cmap_delta.csv rewritten ({cm['variant'].nunique()} variants)")


def run(ctx) -> None:
    D = Data(ctx)
    out = ctx.root / "analysis"
    res: Dict[str, Any] = {"encoder": ctx.encoder, "n_recordings": D.n, "kept_species": [s for s, k in zip(D.sp, D.keep) if k]}
    de = deletion(D)
    de.to_csv(out / "deletion.csv", index=False)
    ctx.log("ANALYZE: deletion done")
    tr = tracking(D)
    tr.to_csv(out / "transplant_tracking.csv", index=False)
    ctx.log("ANALYZE: tracking done")
    sh, fa, rnd = shapley(D)
    sh.to_csv(out / "shapley_banzhaf.csv", index=False)
    fa.to_csv(out / "faithfulness.csv", index=False)
    rnd.to_csv(out / "randomisation.csv", index=False)
    ctx.log("ANALYZE: shapley done")
    tc = tcav(D)
    tc.to_csv(out / "tcav.csv", index=False)
    ctx.log("ANALYZE: tcav done")
    ig = ig_summary(D)
    ig.to_csv(out / "ig_summary.csv", index=False)
    for extra in sorted(ctx.root.glob("analysis_ig*/ig.npz")):     # IG reruns with more steps
        ig_summary(D, extra).to_csv(out / f"ig_summary_{extra.parent.name}.csv", index=False)
    cm = cmap_delta(D)
    cm.to_csv(out / "cmap_delta.csv", index=False)
    ctx.log("ANALYZE: cmAP done")
    # ---- positive-control flags (plant heads, bce and asl, best_micro) ----
    pc = ctx.cfg["pc_heads"]
    flags = []
    for loss in ctx.cfg["losses"]:
        q = de[(de.recip == "cue") & (de.op == "zero_H") & (de.arm == pc) & (de.loss == loss) & (de.ck == "best_micro")
               & (de.species == "planted_minus_nonplanted")].iloc[0]
        flags.append({"method": "deletion_zero_H", "loss": loss, "est": q.est, "lo": q.lo, "hi": q.hi, "pass": bool(q.hi < 0)})
        q = de[(de.recip == "cue") & (de.op == "road_H") & (de.arm == pc) & (de.loss == loss) & (de.ck == "best_micro")
               & (de.species == "planted_minus_nonplanted")].iloc[0]
        flags.append({"method": "deletion_road_H", "loss": loss, "est": q.est, "lo": q.lo, "hi": q.hi, "pass": bool(q.hi < 0)})
        q = tr[(tr.src == "fnjvplant") & (tr.effect == "total") & (tr.arm == pc) & (tr.loss == loss) & (tr.ck == "best_micro")
               & (tr.stat == "tracking_planted_group")].iloc[0]
        flags.append({"method": "transplant_tracking", "loss": loss, "est": q.est, "lo": q.lo, "hi": q.hi, "pass": bool(q.lo > 0)})
        for meth in ("shapley", "banzhaf_rise"):
            q = sh[(sh.recip == "cue") & (sh.method == meth) & (sh.band == "H") & (sh.arm == pc) & (sh.loss == loss)
                   & (sh.ck == "best_micro") & (sh.species == "planted_minus_nonplanted")].iloc[0]
            flags.append({"method": meth, "loss": loss, "est": q.est, "lo": q.lo, "hi": q.hi, "pass": bool(q.lo > 0)})
        f = fa[(fa.recip == "cue") & (fa.arm == pc) & (fa.loss == loss) & (fa.ck == "best_micro") & fa.planted]
        d = float((f.del_auc_shap - f.del_auc_random_mean).mean())
        flags.append({"method": "faithfulness_deletion_curve", "loss": loss, "est": d, "pass": bool(d < 0)})
        t = tc[(tc.cav == "cav_cue") & (tc.arm == pc) & (tc.loss == loss) & tc.planted]
        flags.append({"method": "tcav_cue", "loss": loss, "est": float(t.magnitude.mean()),
                      "n_species_sig_pos": int(((t.p_random < 0.05) & (t.magnitude > 0)).sum()), "n_species": len(t),
                      "pass": bool(((t.p_random < 0.05) & (t.magnitude > 0)).mean() > 0.5)})
    if len(ig):
        q = ig[(ig.stat == "IG_H_planted_minus_nonplanted") & (ig.recip == "cue") & (ig.arm == pc)]
        if len(q):
            q = q.iloc[0]
            flags.append({"method": "integrated_gradients", "loss": "bce", "est": q.est, "lo": q.lo, "hi": q.hi,
                          "pass": bool(q.lo > 0)})
    pd.DataFrame(flags).to_csv(out / "positive_control_flags.csv", index=False)
    res["positive_control"] = flags
    res["randomisation"] = rnd.to_dict("records")
    (out / "summary.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    ctx.log(f"ANALYZE: positive control {[(f['method'], f['loss'], f['pass']) for f in flags]}")
