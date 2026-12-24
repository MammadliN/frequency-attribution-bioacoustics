#!/usr/bin/env python
"""Split-half stability of the FreqRISE estimate: two halves of 250 of the stored 500 masks per recording.

Uses only stored masked scores (units/*/chunk_*.npz, fn/*/*.npz) and the stored mask matrices (development:
dev_rev/freq_xai/birdnet/masks.npz; held-out: the same matrices rebuilt from the recorded rule and seed, checked per
unit by reproducing the stored 500-mask F). No model is run.

Splits:
  SPLIT_SEEDS = 20261222, 20261223, ..., 20261231; PRIMARY = 20261222 (the other nine: sensitivity only).
  Each split takes numpy default_rng(seed).permutation(250)[:125] of the 250 antithetic mask pairs (mask j and its
  complement j + 250). Half 1 = these 125 draws and their 125 complements, half 2 = the other 125 pairs, so every
  band is kept in exactly 125 of the 250 masks of each half (as in the full design). The same mask indices are used
  for every unit, recording, head, arm and model.
Read-out: exactly the stored one (freq_xai_lib.rise_design 'ols': intercept + centred 0/1 band masks, least squares;
heads / checkpoints of an arm averaged first, then the design applied; band H = sum of the 12 coefficients >= 10 kHz).
A = stored direct removal (logit of the transplanted input minus the same input with band H removed).
A half uses 250 masks and is noisier than the 500-mask estimate: agreement between halves describes the stability
of the mask estimate, not its correctness. The ten splits reuse the same masks and units: they are not independent
repetitions. Run after agreement_tables.py (its tables are read for a comparison)."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import locations as L  # noqa: E402

RUNS = L.RUNS
OUTX = L.OUT
OUT = OUTX / "split_half"
FIRST = OUTX / "agreement_tables"                   # tables of agreement_tables.py (for comparison)
CODE = L.CODE
sys.path[:0] = [str(CODE / "experiments" / "dev_rev"), str(CODE / "experiments" / "dev_band")]
import freq_xai_lib as FL  # noqa: E402
import yaml  # noqa: E402

FX = RUNS / "dev_rev" / "freq_xai"
HELD = RUNS / "heldout"
SPLIT_SEEDS = list(range(20261222, 20261232))
PRIMARY = SPLIT_SEEDS[0]
B, SEED = int(os.environ.get("AUDIT_B", "2000")), 20261121
MODELS = [("birdnet", "recording"), ("perch2n", "recording"), ("perch_ft_partial", "window1"),
          ("perch_ft_full", "window1")]
FROZEN = ("birdnet", "perch2n")
FM, AM = "FreqRISE OLS (band H)", "direct: tp - tp without band H"
ARMS = ("full", "bm10", "full-bm10")
SPECIES = ["DENMIN", "BOARAN", "DENNAN", "LEPFUS", "PHYALB", "PHYCUV", "PHYNAT", "BOAFAB", "BOABIS", "LEPPOD",
           "LEPLAT", "SPHSUR", "SCIPER", "PITAZU"]
CLIP = float(np.log(1e-6 / (1 - 1e-6)))
TOL_CLIP = 1e-3
TOL0 = 1e-9               # |x| <= 1e-9 counts as zero in the sign tables (as in agreement_tables.py)
TOL_REP = 1e-8            # a unit reproduces if every stored 500-mask F (15 outputs x 2 arms) is matched to 1e-8
T0 = time.perf_counter()
PRE = {m: json.loads((FX / m / "pre.json").read_text()) for m, _ in MODELS}
SP15 = list(PRE["birdnet"]["species"])
H = PRE["birdnet"]["groups"]["H"]
HEADS = {m: json.loads((FX / m / "heads.json").read_text()) for m in FROZEN}
CFG = yaml.safe_load(open(CODE / "experiments" / "dev_rev" / "config_freqxai.yaml", encoding="utf-8"))


def log(m):
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] [{time.perf_counter() - T0:7.1f}s] {m}", flush=True)


def save(rows, name):
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    df.to_csv(OUT / name, index=False, float_format="%.6g")
    log(f"wrote {name} ({len(df)} rows)")


def boot_weights(n, B_, seed):
    idx = np.random.default_rng(int(seed)).integers(0, n, size=(int(B_), int(n)))
    return np.stack([np.bincount(r, minlength=n) for r in idx]).astype(np.float64)


def pct(b):
    b = np.asarray(b, np.float64)
    b = b[np.isfinite(b)]
    return (np.nan, np.nan) if b.size < 10 else tuple(float(x) for x in np.percentile(b, [2.5, 97.5]))


def sgn(x):
    return np.where(np.abs(x) <= TOL0, 0, np.sign(x)).astype(int)


def split_idx(seed):
    p = np.sort(np.random.default_rng(seed).permutation(250)[:125])
    i1 = np.concatenate([p, p + 250])
    return i1, np.setdiff1d(np.arange(500), i1), p


SPLITS = {s: split_idx(s) for s in SPLIT_SEEDS}


def head_groups(m):
    return {arm: [j for j, h in enumerate(HEADS[m]) if (h["arm"], h["loss"], h["ck"]) == (arm, "bce", "best_micro")]
            for arm in ("full", "bm10")}


def heldout_keys():
    pooled = [str(x["key"]) for x in json.loads((HELD / "plan" / "recipients.json").read_text())["pooled"]]
    return FL.pick_subset(pooled, 250, SEED)


def raw_scores(base, m, k, r):
    """{arm: [500, 15] float64} arm-averaged masked logits, plus tp / hoff [15] per arm (stored)."""
    if m in FROZEN:
        ud = base / m / "units" / f"{k}__r{r}"
        nh = len(HEADS[m])
        Fz = np.full((500, nh * 15), np.nan, np.float32)
        for c in range(5):
            q = np.load(ud / f"chunk_{c:02d}.npz")
            a0 = int(q["first"])
            Fz[a0:a0 + q["bag"].shape[0]] = q["bag"]
        Fz = Fz.reshape(500, nh, 15)
        z = np.load(ud / "ref.npz")
        tp, hf = z["tp_bag"].astype(np.float64).reshape(nh, 15), z["hoff_bag"].astype(np.float64).reshape(nh, 15)
        g = head_groups(m)
        return ({a: Fz[:, g[a], :].astype(np.float64).mean(1) for a in g},
                {a: (tp[g[a]], hf[g[a]]) for a in g})
    out, ref = {}, {}
    for a in ("full", "bm10"):
        zs = [np.load(base / m / "fn" / f"{a}__s{sd}" / f"{k}__r{r}.npz") for sd in CFG["fn_models"][m]["seeds"]]
        out[a] = np.mean([z["z"].astype(np.float64) for z in zs], 0)
        ref[a] = (np.stack([z["tp"].astype(np.float64) for z in zs]), np.stack([z["hoff"].astype(np.float64) for z in zs]))
    return out, ref


def wcorr(Wt, x, y):
    Ws = Wt.sum(1)
    mx, my = (Wt @ x) / Ws, (Wt @ y) / Ws
    cov = (Wt @ (x * y)) / Ws - mx * my
    vx, vy = (Wt @ (x * x)) / Ws - mx ** 2, (Wt @ (y * y)) / Ws - my ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        return cov / np.sqrt(vx * vy)


def pair_stats(x, y, Wt=None):
    """Agreement of two per-unit vectors (first minus second)."""
    d = x - y
    sx, sy = sgn(x), sgn(y)
    nz = (sx != 0) & (sy != 0)
    ag = int(((sx == sy) & nz).sum())
    o = {"n": int(len(x)),
         "pearson_r": float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 and x.std() > 0 and y.std() > 0 else np.nan,
         "mean_diff": float(d.mean()), "mean_abs_diff": float(np.abs(d).mean()),
         "median_abs_diff": float(np.median(np.abs(d))), "zero_tolerance": TOL0,
         "sign_denominator_both_nonzero": int(nz.sum()), "sign_agree": ag,
         "sign_agreement": ag / int(nz.sum()) if nz.any() else np.nan,
         "n_zero_first": int((sx == 0).sum()), "n_zero_second": int((sy == 0).sum()),
         "n_both_zero": int(((sx == 0) & (sy == 0)).sum())}
    if Wt is not None:
        Ws = Wt.sum(1)
        o["pearson_r_lo"], o["pearson_r_hi"] = pct(wcorr(Wt, x, y))
        o["mean_diff_lo"], o["mean_diff_hi"] = pct((Wt @ d) / Ws)
        with np.errstate(invalid="ignore", divide="ignore"):
            o["sign_agreement_lo"], o["sign_agreement_hi"] = pct((Wt[:, nz] @ (sx[nz] == sy[nz]).astype(float)) / Wt[:, nz].sum(1))
    return o


def tracking(S, q, ok, sl, with_boot):
    """Species-mean tracking over the fixed list sl; units with ok == False carry no weight."""
    pts, bts = [], []
    for s in sl:
        c = SP15.index(s)
        qq = np.where(ok, q[:, c], 0.0)
        m1 = ((S["dsp"] == s) & S["absent"][:, c] & ok).astype(float)
        m0 = ((S["dsp"] != s) & S["absent"][:, c] & ok).astype(float)
        n1, d1, n0, d0 = (np.zeros(S["nrec"]) for _ in range(4))
        np.add.at(n1, S["rec_of"], qq * m1)
        np.add.at(d1, S["rec_of"], m1)
        np.add.at(n0, S["rec_of"], qq * m0)
        np.add.at(d0, S["rec_of"], m0)
        pts.append(n1.sum() / d1.sum() - n0.sum() / d0.sum())
        if with_boot:
            with np.errstate(invalid="ignore", divide="ignore"):
                bts.append((S["bw"] @ n1) / (S["bw"] @ d1) - (S["bw"] @ n0) / (S["bw"] @ d0))
    pt = float(np.mean(pts))
    if not with_boot:
        return pt, None
    Bt = np.stack(bts)
    return pt, np.where(np.isfinite(Bt).all(0), Bt.mean(0), np.nan)


def main():
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    OUT.mkdir(parents=True, exist_ok=True)
    log(f"start; OUT={OUT}; splits {SPLIT_SEEDS} (primary {PRIMARY}); B={B}; job={os.environ.get('SLURM_JOB_ID', 'local')}")
    save([{"split_seed": s, "primary": s == PRIMARY, "n_masks_half1": len(SPLITS[s][0]), "n_masks_half2": len(SPLITS[s][1]),
           "half1_pair_ids": " ".join(map(str, SPLITS[s][2]))} for s in SPLIT_SEEDS], "split_definitions.csv")
    design_rows, rep_rows, hh, hd, tr, sens_raw, sign_rows = [], [], [], [], [], [], []
    first_ua = pd.read_csv(FIRST / "s2_unit_agreement.csv") if (FIRST / "s2_unit_agreement.csv").exists() else None
    first_tr = pd.read_csv(FIRST / "s2_F_A_by_model_rule.csv") if (FIRST / "s2_F_A_by_model_rule.csv").exists() else None
    for nm in ("dev", "heldout"):
        base = OUTX / ("masking" if nm == "dev" else "masking_heldout")
        Q = {m: dict(np.load(base / f"qarrays_{m}_{u}.npz")) for m, u in MODELS}
        r0 = Q["birdnet"]
        keys = [str(k) for k in r0["keys"]]
        uk = list(dict.fromkeys(keys))
        pos = {k: i for i, k in enumerate(uk)}
        S = {"keys": keys, "rounds": r0["rounds"].astype(int), "dsp": r0["dsp"].astype(str),
             "absent": r0["absent"].astype(bool), "keep": r0["keep"].astype(bool), "nrec": len(uk),
             "rec_of": np.array([pos[k] for k in keys])}
        for m, _ in MODELS:
            assert all(np.array_equal(Q[m][f], r0[f]) for f in ("keys", "rounds", "dsp", "absent")), m
        S["bw"] = boot_weights(S["nrec"], B, SEED)
        dsi = np.array([SP15.index(s) if s in SP15 else -1 for s in S["dsp"]])
        elig = np.array([d >= 0 and bool(S["keep"][d]) and bool(S["absent"][i, d]) for i, d in enumerate(dsi)])
        nmatch = {s: int(((S["dsp"] == s) & S["absent"][:, SP15.index(s)]).sum()) for s in SPECIES}
        sets = {mp: [s for s in SPECIES if nmatch[s] >= mp] for mp in (5, 20)}
        U = len(keys)
        if nm == "dev":
            masks = np.load(FX / "birdnet" / "masks.npz")["masks"]
            mkeys = list(PRE["birdnet"]["keys"])
            msrc = "stored masks.npz"
        else:
            mkeys = heldout_keys()
            masks, _ = FL.recording_masks(mkeys, 500, 32, 0.5, SEED, True)
            msrc = "rebuilt from the recorded rule (seed 20261121, per-key seed_of)"
        assert mkeys == uk, "mask keys differ from the stored unit order"
        rep_rows.append({"set": nm, "model": "all", "item": "mask matrices", "detail":
                         f"{msrc}; shape {masks.shape}; antithetic {bool(np.all(masks[:, :250] + masks[:, 250:] == 1))}; "
                         f"every band in 250/500 {bool(np.all(masks.sum(1) == 250))}"})
        # designs: H-summed OLS read-out vectors for 500 masks and for every half
        dv = {}
        for j, k in enumerate(uk):
            M = masks[j]
            dv[(k, "all")] = FL.rise_design(M, 0.5)["ols"][H].sum(0)
            X = np.concatenate([np.ones((500, 1)), M.astype(float) - 0.5], 1)
            design_rows.append({"set": nm, "split_seed": "all 500", "half": "all", "key": k,
                                "rank": int(np.linalg.matrix_rank(X)), "cond": float(np.linalg.cond(X))})
            for s in SPLIT_SEEDS:
                for h in (1, 2):
                    idx = SPLITS[s][h - 1]
                    dv[(k, s, h)] = FL.rise_design(M[idx], 0.5)["ols"][H].sum(0)
                    X = np.concatenate([np.ones((250, 1)), M[idx].astype(float) - 0.5], 1)
                    design_rows.append({"set": nm, "split_seed": s, "half": h, "key": k,
                                        "rank": int(np.linalg.matrix_rank(X)), "cond": float(np.linalg.cond(X))})
        log(f"{nm}: designs built for {len(uk)} recordings")
        for m, u in MODELS:
            F500 = {a: np.full((U, 15), np.nan) for a in ("full", "bm10")}
            Fh = {(s, h, a): np.full((U, 15), np.nan) for s in SPLIT_SEEDS for h in (1, 2) for a in ("full", "bm10")}
            floor = {a: np.zeros(U, bool) for a in ("full", "bm10")}
            ok = np.zeros(U, bool)
            maxd, maxA, excl = 0.0, 0.0, []
            for i, (k, r) in enumerate(zip(keys, S["rounds"])):
                try:
                    Sc, ref = raw_scores(base, m, k, r)
                except FileNotFoundError as ex:
                    excl.append(f"{k}__r{r} (missing {Path(str(ex.filename)).name})")
                    continue
                dd = 0.0
                for a in ("full", "bm10"):
                    F500[a][i] = dv[(k, "all")] @ Sc[a]
                    dd = max(dd, float(np.max(np.abs(F500[a][i] - Q[m][f"{FM}|{a}"][i]))))
                    tp, hf = ref[a]
                    maxA = max(maxA, float(np.max(np.abs((tp.mean(0) - hf.mean(0)) - Q[m][f"{AM}|{a}"][i]))))
                    if dsi[i] >= 0:
                        floor[a][i] = bool(((tp[:, dsi[i]] <= CLIP + TOL_CLIP) & (hf[:, dsi[i]] <= CLIP + TOL_CLIP)).all())
                    for s in SPLIT_SEEDS:
                        for h in (1, 2):
                            Fh[(s, h, a)][i] = dv[(k, s, h)] @ Sc[a][SPLITS[s][h - 1]]
                maxd = max(maxd, dd)
                if dd <= TOL_REP:
                    ok[i] = True
                else:
                    excl.append(f"{k}__r{r} (500-mask F differs by {dd:.3g})")
            rep_rows.append({"set": nm, "model": m, "item": "500-mask F rebuilt from stored masked scores vs stored F",
                             "n_units": U, "n_reproduced": int(ok.sum()), "max_abs_diff": maxd, "tolerance": TOL_REP,
                             "n_excluded": len(excl), "excluded_units": "; ".join(excl)})
            rep_rows.append({"set": nm, "model": m, "item": "A from stored tp / hoff logits vs stored A", "n_units": U,
                             "max_abs_diff": maxA})
            log(f"{nm} {m}: {int(ok.sum())}/{U} units reproduced (max |diff| {maxd:.3g})")
            for s in SPLIT_SEEDS:
                for h in (1, 2):
                    Fh[(s, h, "full-bm10")] = Fh[(s, h, "full")] - Fh[(s, h, "bm10")]
            F500["full-bm10"] = F500["full"] - F500["bm10"]
            floor["full-bm10"] = floor["full"] & floor["bm10"]
            for arm in ARMS:
                A = Q[m][f"{AM}|{arm}"]
                subsets = [("all eligible", elig & ok)]
                if m == "birdnet":
                    subsets.append(("excluding units with both A scores at the clip floor in every head",
                                    elig & ok & ~floor[arm]))
                for lab, sel in subsets:
                    idx = np.where(sel)[0]
                    c = dsi[idx]
                    Wt = S["bw"][:, S["rec_of"][idx]]
                    a_ = A[idx, c]
                    f5 = F500[arm][idx, c]
                    base_row = {"set": nm, "model": m, "read_out": u, "arm": arm, "subset": lab}
                    for s in SPLIT_SEEDS:
                        prim = s == PRIMARY
                        f1, f2 = Fh[(s, 1, arm)][idx, c], Fh[(s, 2, arm)][idx, c]
                        st = pair_stats(f1, f2, Wt if prim else None)
                        sign_rows.append({**base_row, "split_seed": s, "comparison": "half 1 vs half 2",
                                          **{k_: v for k_, v in st.items() if k_.startswith(("n", "sign", "zero"))}})
                        sens_raw.append({**base_row, "split_seed": s, "measure": "half 1 vs half 2: Pearson r", "value": st["pearson_r"]})
                        sens_raw.append({**base_row, "split_seed": s, "measure": "half 1 vs half 2: mean |difference|", "value": st["mean_abs_diff"]})
                        sens_raw.append({**base_row, "split_seed": s, "measure": "half 1 vs half 2: median |difference|", "value": st["median_abs_diff"]})
                        sens_raw.append({**base_row, "split_seed": s, "measure": "half 1 vs half 2: sign agreement", "value": st["sign_agreement"]})
                        if prim:
                            hh.append({**base_row, "split_seed": s, **st})
                        for h, fh in ((1, f1), (2, f2)):
                            sd = pair_stats(fh, a_, Wt if prim else None)
                            sign_rows.append({**base_row, "split_seed": s, "comparison": f"half {h} vs A",
                                              **{k_: v for k_, v in sd.items() if k_.startswith(("n", "sign", "zero"))}})
                            for meas, key_ in (("half vs A: Pearson r", "pearson_r"), ("half vs A: mean F - A", "mean_diff"),
                                               ("half vs A: mean |F - A|", "mean_abs_diff"),
                                               ("half vs A: median |F - A|", "median_abs_diff"),
                                               ("half vs A: sign agreement", "sign_agreement")):
                                sens_raw.append({**base_row, "split_seed": s, "half": h, "measure": meas, "value": sd[key_]})
                            if prim:
                                hd.append({**base_row, "split_seed": s, "estimate": f"half {h} (250 masks)", **sd})
                    s5 = pair_stats(f5, a_, Wt)
                    sign_rows.append({**base_row, "split_seed": "all 500", "comparison": "500 masks vs A",
                                      **{k_: v for k_, v in s5.items() if k_.startswith(("n", "sign", "zero"))}})
                    row5 = {**base_row, "split_seed": "all 500", "estimate": "500 masks (stored F)", **s5}
                    if first_ua is not None:
                        x = first_ua[(first_ua["set"] == nm) & (first_ua["model"] == m) & (first_ua["arm"] == arm)
                                     & (first_ua["subset"] == lab)]
                        if len(x):
                            row5["first_check_pearson_r"] = x.iloc[0]["pearson_r"]
                            row5["first_check_mean_F_minus_A"] = x.iloc[0]["mean_F_minus_A"]
                            row5["first_check_sign_agreement"] = x.iloc[0]["sign_agreement_nonzero_pairs"]
                            row5["first_check_n"] = x.iloc[0]["n"]
                    hd.append(row5)
                # tracking (all units with reproduced F; fixed species lists)
                for mp in (5, 20):
                    sl = sets[mp]
                    if not sl:
                        tr.append({"set": nm, "model": m, "arm": arm, "rule_min_matched_units": mp, "n_species": 0,
                                   "note": "not computable: no species reaches the rule in this set (nothing started for it)"})
                        continue
                    pA, bA = tracking(S, A, ok, sl, True)
                    for est, q in [("500 masks (stored F)", F500[arm])] + \
                                  [(f"half {h} (250 masks), split {PRIMARY}", Fh[(PRIMARY, h, arm)]) for h in (1, 2)]:
                        pF, bF = tracking(S, q, ok, sl, True)
                        row = {"set": nm, "model": m, "arm": arm, "rule_min_matched_units": mp, "n_species": len(sl),
                               "estimate": est, "F": pF, "F_lo": pct(bF)[0], "F_hi": pct(bF)[1], "A": pA,
                               "A_lo": pct(bA)[0], "A_hi": pct(bA)[1], "F_minus_A": pF - pA,
                               "F_minus_A_lo": pct(bF - bA)[0], "F_minus_A_hi": pct(bF - bA)[1],
                               "n_valid_replicates": int(np.isfinite(bF - bA).sum()), "n_units_used": int(ok.sum())}
                        if est.startswith("500") and first_tr is not None:
                            x = first_tr[(first_tr["set"] == nm) & (first_tr["model"] == m) & (first_tr["arm"] == arm)
                                         & (first_tr["rule_min_matched_units"] == mp)]
                            if len(x):
                                row["first_check_F"], row["first_check_F_minus_A"] = x.iloc[0]["F"], x.iloc[0]["F_minus_A"]
                        tr.append(row)
                    for s in SPLIT_SEEDS:
                        for h in (1, 2):
                            pF, _ = tracking(S, Fh[(s, h, arm)], ok, sl, False)
                            sens_raw.append({"set": nm, "model": m, "read_out": u, "arm": arm, "subset": "tracking units",
                                             "split_seed": s, "half": h, "measure": f"tracking F (>= {mp})", "value": pF})
                            sens_raw.append({"set": nm, "model": m, "read_out": u, "arm": arm, "subset": "tracking units",
                                             "split_seed": s, "half": h, "measure": f"tracking F - A (>= {mp})", "value": pF - pA})
            log(f"{nm} {m}: comparisons done")
    dr = pd.DataFrame(design_rows)
    save(dr.groupby(["set", "split_seed", "half"], sort=False).agg(
        n_recordings=("key", "size"), n_masks=("half", lambda x: 500 if x.iloc[0] == "all" else 250),
        min_rank=("rank", "min"), n_rank_below_33=("rank", lambda x: int((x < 33).sum())),
        median_cond=("cond", "median"), max_cond=("cond", "max")).reset_index(), "split_design.csv")
    save(rep_rows, "split_reproduction.csv")
    save(hh, "split_half_vs_half.csv")
    save(hd, "split_half_vs_direct.csv")
    save(tr, "split_tracking.csv")
    save(sign_rows, "split_sign_counts.csv")
    sr = pd.DataFrame(sens_raw)
    sv = sr.groupby(["set", "model", "arm", "subset", "measure"], sort=False)["value"].agg(
        n_values="count", min="min", median="median", max="max").reset_index()
    pv = sr[sr["split_seed"] == PRIMARY].groupby(["set", "model", "arm", "subset", "measure"], sort=False)["value"] \
        .agg(lambda x: " / ".join(f"{v:.4g}" for v in x)).rename("primary_split_value(s)").reset_index()
    save(sv.merge(pv, on=["set", "model", "arm", "subset", "measure"], how="left"), "split_sensitivity.csv")
    log("finished OK")


if __name__ == "__main__":
    main()
