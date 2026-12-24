#!/usr/bin/env python
"""Agreement tables of the band-H attributions on transplanted inputs (FreqRISE OLS against direct band-H removal), and
the rows for the planted 11.5-14.5 kHz cue and for the band-H deletion.

Reads only stored outputs: per-unit FreqRISE / removal arrays (masking*/qarrays_*.npz), stored raw masked scores
(units/*/chunk_*.npz, fn/*/*.npz), stored masks and run tables of the audit (dev_rev, dev_band, heldout). Writes CSV
tables into <AUDIT_PAPER_OUT>/agreement_tables.

Notation: F = FreqRISE OLS importance of band H (sum of the 12 band coefficients >= 10 kHz) of a logit;
A = logit(transplanted input) - logit(same input with band H removed); F - A is always F minus A.
Tracking of species s (per method, per arm) = mean over units whose donor is s minus mean over units whose donor is
another species, both restricted to recipients that lack s; species mean over a fixed species set."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import locations as L  # noqa: E402

RUNS = L.RUNS
OUTX = L.OUT
OUT = OUTX / "agreement_tables"
CODE = L.CODE
sys.path[:0] = [str(CODE / "experiments" / "dev_rev"), str(CODE / "experiments" / "dev_band")]
import freq_xai_lib as FL  # noqa: E402  (numpy only: masks, OLS design, subset and window rules)

FX = RUNS / "dev_rev" / "freq_xai"
HELD = RUNS / "heldout"
MAXU = int(os.environ.get("AUDIT_MAX_UNITS", "0"))      # > 0 only in local tests (limits raw-score reads)
B = int(os.environ.get("AUDIT_B", "2000"))
SEED = 20261121
MODELS = [("birdnet", "recording"), ("perch2n", "recording"), ("perch_ft_partial", "window1"),
          ("perch_ft_full", "window1")]
FROZEN = ("birdnet", "perch2n")
FM, AM = "FreqRISE OLS (band H)", "direct: tp - tp without band H"
ARMS = ("full", "bm10", "full-bm10")
SPECIES = ["DENMIN", "BOARAN", "DENNAN", "LEPFUS", "PHYALB", "PHYCUV", "PHYNAT", "BOAFAB", "BOABIS", "LEPPOD",
           "LEPLAT", "SPHSUR", "SCIPER", "PITAZU"]
RULES = (5, 20)
CLIP = float(np.log(1e-6 / (1 - 1e-6)))               # lin-pooling clip of the bag logit: -13.8155
TOL_CLIP = 1e-3
TOL0 = 1e-9                                           # |x| <= TOL0 counts as zero in the sign tables
T0 = time.perf_counter()


def log(m):
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] [{time.perf_counter() - T0:7.1f}s] {m}", flush=True)


def save(rows, name):
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    df.to_csv(OUT / name, index=False, float_format="%.6g")
    log(f"wrote {name} ({len(df)} rows)")


def sha(a) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def boot_weights(n, B_, seed):
    """[B, n] recipient multiplicities (same construction and seed as the stored FreqRISE intervals)."""
    idx = np.random.default_rng(int(seed)).integers(0, n, size=(int(B_), int(n)))
    return np.stack([np.bincount(r, minlength=n) for r in idx]).astype(np.float64)


def pct(b):
    b = np.asarray(b, np.float64)
    b = b[np.isfinite(b)]
    if b.size < 10:
        return np.nan, np.nan
    lo, hi = np.percentile(b, [2.5, 97.5])
    return float(lo), float(hi)


def sgn(x):
    return np.where(np.abs(x) <= TOL0, 0, np.sign(x)).astype(int)


def per_rec(v, w, rec_of, nrec):
    num, den = np.zeros(nrec), np.zeros(nrec)
    np.add.at(num, rec_of, v * w)
    np.add.at(den, rec_of, w)
    return num, den


# ------------------------------------------------------------------------------------------------------ loading
PRE = {m: json.loads((FX / m / "pre.json").read_text()) for m, _ in MODELS}
SP15 = list(PRE["birdnet"]["species"])
HEADS = {m: json.loads((FX / m / "heads.json").read_text()) for m in FROZEN}
CFG = yaml.safe_load(open(CODE / "experiments" / "dev_rev" / "config_freqxai.yaml", encoding="utf-8"))


def head_groups(m):
    return {arm: [j for j, h in enumerate(HEADS[m]) if (h["arm"], h["loss"], h["ck"]) == (arm, "bce", "best_micro")]
            for arm in ("full", "bm10", "plant_m20")}


def heldout_keys():
    pooled = [str(x["key"]) for x in json.loads((HELD / "plan" / "recipients.json").read_text())["pooled"]]
    return FL.pick_subset(pooled, 250, SEED)


def donors_table(name):
    p = (RUNS / "dev_band" / "birdnet" / "donors.csv") if name == "dev" else (HELD / "plan" / "donors.csv")
    d = pd.read_csv(p, keep_default_na=False, dtype={"key": str, "donor_key": str})
    d = d[(d["src"] == "fnjv") & (d["round"].astype(int).isin([0, 1]))].copy()
    d["round"] = d["round"].astype(int)
    return d


def load_set(name):
    base = OUTX / ("masking" if name == "dev" else "masking_heldout")
    Q = {}
    for m, u in MODELS:
        z = np.load(base / f"qarrays_{m}_{u}.npz", allow_pickle=False)
        Q[m] = {k: z[k] for k in z.files}
    r = Q["birdnet"]
    keys = [str(k) for k in r["keys"]]
    uk = list(dict.fromkeys(keys))
    pos = {k: i for i, k in enumerate(uk)}
    S = {"name": name, "base": base, "Q": Q, "keys": keys, "rounds": r["rounds"].astype(int), "uk": uk,
         "rec_of": np.array([pos[k] for k in keys]), "nrec": len(uk), "dsp": r["dsp"].astype(str),
         "absent": r["absent"].astype(bool), "keep": r["keep"].astype(bool)}
    S["bw"] = boot_weights(S["nrec"], B, SEED)
    S["dsi"] = np.array([SP15.index(s) if s in SP15 else -1 for s in S["dsp"]])
    S["elig"] = np.array([d >= 0 and bool(S["keep"][d]) and bool(S["absent"][i, d]) for i, d in enumerate(S["dsi"])])
    S["n_matched"] = {s: int(((S["dsp"] == s) & S["absent"][:, SP15.index(s)]).sum()) for s in SPECIES}
    S["sets"] = {mp: [s for s in SPECIES if S["n_matched"][s] >= mp] for mp in RULES}
    # masks of the recipients (dev: stored masks.npz; held-out: rebuilt from the stored rule)
    if name == "dev":
        S["masks"] = np.load(FX / "birdnet" / "masks.npz")["masks"]
        S["mask_keys"] = list(PRE["birdnet"]["keys"])
    else:
        hk = heldout_keys()
        S["masks"], _ = FL.recording_masks(hk, 500, 32, 0.5, SEED, True)
        S["mask_keys"] = hk
    S["mask_row"] = {k: i for i, k in enumerate(S["mask_keys"])}
    S["design"] = {}
    return S


def design(S, key):
    if key not in S["design"]:
        S["design"][key] = FL.rise_design(S["masks"][S["mask_row"][key]], 0.5)["ols"]      # [K, N]
    return S["design"][key]


def level(S, m, k, r):
    p = (S["base"] / m / "units" / f"{k}__r{r}" / "level.json") if m in FROZEN else \
        (S["base"] / m / "levels" / f"{k}__r{r}.json")
    return json.loads(p.read_text())


def frozen_ref(S, m, k, r):
    z = np.load(S["base"] / m / "units" / f"{k}__r{r}" / "ref.npz")
    nh = len(HEADS[m])
    return {nm: z[f"{nm}_bag"].astype(np.float64).reshape(nh, 15) for nm in ("tp", "hoff")}, int(z["widx"])


def frozen_masked(S, m, k, r):
    ud = S["base"] / m / "units" / f"{k}__r{r}"
    nh = len(HEADS[m])
    Fz = np.full((500, nh * 15), np.nan, np.float32)
    for c in range(5):
        q = np.load(ud / f"chunk_{c:02d}.npz")
        a0 = int(q["first"])
        bag = q["bag"]
        Fz[a0:a0 + bag.shape[0]] = bag
    return Fz.reshape(500, nh, 15)


def ft_seeds(m):
    return list(CFG["fn_models"][m]["seeds"])


def ft_unit(S, m, k, r):
    out = {}
    for arm in ("full", "bm10"):
        zs = [np.load(S["base"] / m / "fn" / f"{arm}__s{sd}" / f"{k}__r{r}.npz") for sd in ft_seeds(m)]
        out[arm] = {"z": np.mean([z["z"].astype(np.float64) for z in zs], 0),
                    "tp": np.mean([z["tp"].astype(np.float64) for z in zs], 0),
                    "hoff": np.mean([z["hoff"].astype(np.float64) for z in zs], 0),
                    "widx": [int(z["widx"]) for z in zs]}
    return out


# ------------------------------------------------------------------------------------------------------ tracking
def species_tracking(S, q):
    out = {}
    for s in SPECIES:
        c = SP15.index(s)
        m1 = ((S["dsp"] == s) & S["absent"][:, c]).astype(float)
        m0 = ((S["dsp"] != s) & S["absent"][:, c]).astype(float)
        n1, d1 = per_rec(q[:, c], m1, S["rec_of"], S["nrec"])
        n0, d0 = per_rec(q[:, c], m0, S["rec_of"], S["nrec"])
        with np.errstate(invalid="ignore", divide="ignore"):
            bt = (S["bw"] @ n1) / (S["bw"] @ d1) - (S["bw"] @ n0) / (S["bw"] @ d0)
        mm = n1.sum() / d1.sum() if d1.sum() > 0 else np.nan
        mo = n0.sum() / d0.sum() if d0.sum() > 0 else np.nan
        cells = S["absent"][:, c]
        out[s] = {"pt": mm - mo, "bt": bt, "matched_mean": mm, "other_mean": mo,
                  "overall_mean": float(q[cells, c].mean()) if cells.any() else np.nan,
                  "n_cells": int(cells.sum()), "n_matched": int(m1.sum()), "n_other": int(m0.sum()),
                  "n_matched_rec": int((d1 > 0).sum()), "n_other_rec": int((d0 > 0).sum())}
    return out


def species_mean(trF, trA, sl):
    """Point values and replicates of the species mean of F, A and F - A over a fixed species list."""
    BF = np.stack([trF[s]["bt"] for s in sl])
    BA = np.stack([trA[s]["bt"] for s in sl])
    valid = np.isfinite(BF).all(0) & np.isfinite(BA).all(0)
    with np.errstate(invalid="ignore"):
        presentF, presentA = np.nanmean(BF, 0), np.nanmean(BA, 0)      # species mean over the species present in a replicate
    pF = float(np.mean([trF[s]["pt"] for s in sl]))
    pA = float(np.mean([trA[s]["pt"] for s in sl]))
    return {"F": pF, "A": pA, "D": pF - pA, "bF": np.where(valid, BF.mean(0), np.nan),
            "bA": np.where(valid, BA.mean(0), np.nan), "bD": np.where(valid, (BF - BA).mean(0), np.nan),
            "presentF": presentF, "presentA": presentA, "presentD": presentF - presentA, "n_valid": int(valid.sum()),
            "n_rep_missing": int((~valid).sum())}


def p_two(b):
    b = np.asarray(b, np.float64)
    b = b[np.isfinite(b)]
    if b.size == 0:
        return np.nan
    return float(min(1.0, 2 * min((1 + np.sum(b <= 0)) / (1 + b.size), (1 + np.sum(b >= 0)) / (1 + b.size))))


# ------------------------------------------------------------------------------------------------------ main
def main():
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    OUT.mkdir(parents=True, exist_ok=True)
    log(f"start; OUT={OUT}; B={B}; MAXU={MAXU}; host={os.uname().nodename if hasattr(os, 'uname') else '?'}; "
        f"job={os.environ.get('SLURM_JOB_ID', 'local')}")
    sets = {nm: load_set(nm) for nm in ("dev", "heldout")}
    log("sets loaded: " + ", ".join(f"{k}: {len(S['keys'])} units / {S['nrec']} recipients" for k, S in sets.items()))

    # ============================================================== 1. sample, pairs, rules, identity
    s1, s1sp, s1site, ident = [], [], [], []
    adev_pos = None
    vt = RUNS / "dev_used" / "full" / "birdnet" / "eval" / "val_truth.npz"
    if vt.exists():
        z = np.load(vt)
        Yv = z["Y_bag"].astype(bool)
        adev_pos = dict(zip(SP15, Yv.sum(0).astype(int)))
    hz = np.load(HELD / "birdnet" / "truth_pooled.npz")
    hpos = dict(zip(SP15, hz["Y_bag"].astype(bool).sum(0).astype(int)))
    for nm, S in sets.items():
        don = donors_table(nm)
        don = don[don["key"].isin(S["uk"])]
        n_not14 = int(sum(d < 0 or not S["keep"][d] for d in S["dsi"]))
        n_has = int(sum(d >= 0 and S["keep"][d] and not S["absent"][i, d] for i, d in enumerate(S["dsi"])))
        sites = pd.Series([k.split("_")[0] for k in S["keys"]])
        el_keys = [k for k, e in zip(S["keys"], S["elig"]) if e]
        s1.append({"set": nm, "n_units": len(S["keys"]), "n_unique_recipients": S["nrec"],
                   "units_round0": int((S["rounds"] == 0).sum()), "units_round1": int((S["rounds"] == 1).sum()),
                   "n_unique_donor_files": int(don["donor_key"].nunique()),
                   "n_unique_donor_species": int(pd.Series(S["dsp"]).nunique()),
                   "n_recipient_sites": int(sites.nunique()), "recipient_sites": " ".join(sorted(sites.unique())),
                   "n_units_donor_species_not_in_14": n_not14,
                   "donor_species_not_in_14": " ".join(sorted(set(s for s, d in zip(S["dsp"], S["dsi"])
                                                                   if d < 0 or not S["keep"][d]))),
                   "n_units_recipient_already_has_donor_species": n_has,
                   "n_eligible_donor_outputs": int(S["elig"].sum()),
                   "n_recipients_with_eligible_unit": len(set(el_keys)),
                   "n_unique_donor_files_eligible": int(don.set_index(["key", "round"]).loc[
                       [(k, r) for k, r, e in zip(S["keys"], S["rounds"], S["elig"]) if e], "donor_key"].nunique()),
                   "n_species_rule_ge5_matched": len(S["sets"][5]), "n_species_rule_ge20_matched": len(S["sets"][20])})
        for site, g in pd.DataFrame({"site": sites, "key": S["keys"], "elig": S["elig"]}).groupby("site"):
            s1site.append({"set": nm, "site": site, "n_recipients": int(g["key"].nunique()), "n_units": len(g),
                           "n_eligible_donor_outputs": int(g["elig"].sum())})
        tr = species_tracking(S, S["Q"]["birdnet"][f"{FM}|full-bm10"])
        for s in SPECIES:
            c = SP15.index(s)
            s1sp.append({"set": nm, "species": s, "n_units_donor_is_species": int((S["dsp"] == s).sum()),
                         "n_recipients_lacking_species": int(np.unique(S["rec_of"][S["absent"][:, c]]).size),
                         "n_cells_recipient_lacks_species": tr[s]["n_cells"],
                         "n_matched_units": tr[s]["n_matched"], "n_matched_recipients": tr[s]["n_matched_rec"],
                         "n_other_units": tr[s]["n_other"], "n_other_recipients": tr[s]["n_other_rec"],
                         "n_eligible_donor_outputs_of_species": int(((S["dsp"] == s) & S["elig"]).sum()),
                         "in_rule_ge5_matched": tr[s]["n_matched"] >= 5, "in_rule_ge20_matched": tr[s]["n_matched"] >= 20,
                         "adev_positive_recordings": adev_pos.get(s) if adev_pos else np.nan,
                         "heldout_pooled_positive_recordings": hpos.get(s)})
        if nm == "dev":
            for s in [x for x in SP15 if x not in SPECIES]:
                s1sp.append({"set": nm, "species": s, "n_units_donor_is_species": int((S["dsp"] == s).sum()),
                             "adev_positive_recordings": adev_pos.get(s) if adev_pos else np.nan,
                             "heldout_pooled_positive_recordings": hpos.get(s),
                             "in_rule_ge5_matched": False, "in_rule_ge20_matched": False})
        # ---- identity across models
        r0 = S["Q"]["birdnet"]
        for m, _ in MODELS[1:]:
            q = S["Q"][m]
            for fld in ("keys", "rounds", "dsp", "absent", "keep"):
                ident.append({"set": nm, "check": f"qarrays {fld} identical", "compared": f"birdnet vs {m}",
                              "result": bool(np.array_equal(q[fld], r0[fld])), "detail": ""})
        lev = {m: [level(S, m, k, r) for k, r in zip(S["keys"], S["rounds"])] for m, _ in MODELS}
        for m, _ in MODELS:
            same = all(l["donor_key"] == d0["donor_key"] and l["donor_species"] == d0["donor_species"]
                       and int(l["round"]) == int(d0["round"]) and l["key"] == d0["key"]
                       for l, d0 in zip(lev[m], lev["birdnet"]))
            dsp_ok = all(l["donor_species"] == s for l, s in zip(lev[m], S["dsp"]))
            ident.append({"set": nm, "check": "pair identity (key, round, donor file, donor species) per unit",
                          "compared": f"{m} level files vs birdnet level files", "result": bool(same and dsp_ok),
                          "detail": f"{len(lev[m])} units"})
        dmap = don.set_index(["key", "round"])
        ok = all(dmap.loc[(l["key"], int(l["round"])), "donor_key"] == l["donor_key"] for l in lev["birdnet"])
        ident.append({"set": nm, "check": "level files match the donor plan (rounds 0-1, FNJV)", "compared":
                      "birdnet level files vs " + ("dev_band/birdnet/donors.csv" if nm == "dev" else "heldout/plan/donors.csv"),
                      "result": bool(ok), "detail": f"{len(don)} plan rows for these recipients"})
        g = {m: np.array([l["gain"] for l in lev[m]]) for m, _ in MODELS}
        for a_, b_ in (("perch2n", "perch_ft_partial"), ("perch2n", "perch_ft_full")):
            rel = float(np.max(np.abs(g[a_] - g[b_]) / np.abs(g[b_])))
            ident.append({"set": nm, "check": "transplant gain per unit identical (both 32 kHz)", "compared": f"{a_} vs {b_}",
                          "result": bool(rel < 1e-9), "detail": f"max relative difference {rel:.3g}"})
        rel = float(np.max(np.abs(g["birdnet"] - g["perch2n"]) / np.abs(g["perch2n"])))
        ident.append({"set": nm, "check": "transplant gain per unit, BirdNET 48 kHz vs Perch 32 kHz (same pair; gain is "
                      "computed at each model's input rate, so small differences are expected)", "compared": "birdnet vs perch2n",
                      "result": bool(rel < 0.01), "detail": f"max relative difference {rel:.3g}"})
        # windows: fine-tuned = selected 5-s window (widx), frozen = whole-recording bag
        n_ft = len(S["keys"]) if not MAXU else min(MAXU, len(S["keys"]))
        wid = {}
        for m in ("perch_ft_partial", "perch_ft_full"):
            ws = []
            for k, r in list(zip(S["keys"], S["rounds"]))[:n_ft]:
                w = [int(np.load(S["base"] / m / "fn" / f"{arm}__s{sd}" / f"{k}__r{r}.npz")["widx"])
                     for arm in ("full", "bm10") for sd in ft_seeds(m)]
                ws.append((len(set(w)) == 1, w[0], int(level(S, m, k, r)["widx"])))
            wid[m] = ws
            ident.append({"set": nm, "check": "fine-tuned window index identical over the 20 checkpoints (10 seeds x 2 arms)",
                          "compared": m, "result": all(x[0] for x in ws), "detail": f"{len(ws)} units"})
            ident.append({"set": nm, "check": "fine-tuned window index = level file widx", "compared": m,
                          "result": all(x[1] == x[2] for x in ws), "detail": f"{len(ws)} units"})
        same_pf = all(a[1] == b[1] for a, b in zip(wid["perch_ft_partial"], wid["perch_ft_full"]))
        ident.append({"set": nm, "check": "same window in partial and full fine-tuned Perch", "compared":
                      "perch_ft_partial vs perch_ft_full", "result": bool(same_pf), "detail": f"{len(wid['perch_ft_full'])} units"})
        rk = {}
        for (k, r), x in zip(zip(S["keys"], S["rounds"]), wid["perch_ft_full"]):
            rk.setdefault(k, set()).add(x[1])
        ident.append({"set": nm, "check": "same window for both donor rounds of a recipient", "compared": "perch_ft_full",
                      "result": all(len(v) == 1 for v in rk.values()), "detail": f"{len(rk)} recipients"})
        eqf, eqr = [], []
        for (k, r), x in zip(list(zip(S["keys"], S["rounds"]))[:n_ft], wid["perch_ft_full"]):
            zf = np.load(S["base"] / "perch2n" / "units" / f"{k}__r{r}" / "ref.npz")
            nwin = int(zf["emb_tp"].shape[0])
            eqf.append(int(zf["widx"]) == x[1])
            eqr.append(FL.window_index(k, nwin) == int(zf["widx"]))
        ident.append({"set": nm, "check": "fine-tuned 5-s window = frozen Perch window1 (rule default_rng(seed_of('igwin', key)))",
                      "compared": "perch_ft_full vs perch2n ref.npz widx", "result": bool(all(eqf)),
                      "detail": f"{sum(eqf)}/{len(eqf)} equal; frozen widx reproduces the rule in {sum(eqr)}/{len(eqr)}"})
        ident.append({"set": nm, "check": "read-out used for F and A", "compared": "all models",
                      "result": True, "detail": "frozen: bag logit of the 60-s recording (qarrays_*_recording); "
                      "fine-tuned: logit of the selected 5-s window (qarrays_*_window1); F and A of a unit come from the "
                      "same stored file and the same heads / checkpoints"})
        bwh = sha(S["bw"])
        ident.append({"set": nm, "check": "bootstrap draws shared by models, methods and arms", "compared": "all",
                      "result": True, "detail": f"recipient multiplicities default_rng({SEED}).integers(0, {S['nrec']}, "
                      f"({B}, {S['nrec']})); sha256[:16] {bwh}; donors of one recipient move together"})
    for m in FROZEN:
        gr = head_groups(m)
        sf = sorted(HEADS[m][j]["seed"] for j in gr["full"])
        sb = sorted(HEADS[m][j]["seed"] for j in gr["bm10"])
        hsh = hashlib.sha256((FX / m / "heads.npz").read_bytes()).hexdigest()[:16] if (FX / m / "heads.npz").exists() else "n/a"
        ident.append({"set": "dev+heldout", "check": "head weights: unfiltered and bm10 heads (BCE, best_micro), equal seed weights",
                      "compared": m, "result": bool(sf == sb and len(sf) == 10),
                      "detail": f"{len(sf)} + {len(sb)} heads, seeds {sf}; heads.npz sha256[:16] {hsh} (same file for dev and held-out)"})
    for m in ("perch_ft_partial", "perch_ft_full"):
        labs = sorted(os.listdir(OUTX / "masking_heldout" / m / "fn"))
        ident.append({"set": "dev+heldout", "check": "fine-tuned checkpoints: unfiltered and bm10, equal seed weights",
                      "compared": m, "result": len(labs) == 2 * len(ft_seeds(m)),
                      "detail": f"seeds {ft_seeds(m)}; checkpoint folders {len(labs)}"})
    ident.append({"set": "dev+heldout", "check": "tracking weights", "compared": "all", "result": True,
                  "detail": "each unit weight 1 inside its species' matched / other mean (ratio of sums over recipients); "
                  "species mean with equal weights 1 / n_species"})
    save(s1, "s1_sample_pairs.csv")
    save(s1sp, "s1_species_pairs.csv")
    save(s1site, "s1_sites.csv")
    save(ident, "s1_identity_checks.csv")

    # ============================================================== 2./3. tracking per species, species means
    TR = {}
    for nm, S in sets.items():
        for m, _ in MODELS:
            for arm in ARMS:
                TR[(nm, m, arm, "F")] = species_tracking(S, S["Q"][m][f"{FM}|{arm}"])
                TR[(nm, m, arm, "A")] = species_tracking(S, S["Q"][m][f"{AM}|{arm}"])
    log("species tracking done")
    s2, wide, smeta, sdelta, ssum, sloo, smo = [], [], [], [], [], [], []
    for nm, S in sets.items():
        for mp in RULES:
            sl = S["sets"][mp]
            for m, u in MODELS:
                res_arm = {}
                for arm in ARMS:
                    trF, trA = TR[(nm, m, arm, "F")], TR[(nm, m, arm, "A")]
                    row = {"set": nm, "model": m, "read_out": u, "arm": arm, "rule_min_matched_units": mp,
                           "n_species": len(sl), "species": " ".join(sl)}
                    if not sl:
                        row["note"] = "no species reaches the rule in this set"
                        s2.append(row)
                        continue
                    R = species_mean(trF, trA, sl)
                    res_arm[arm] = R
                    lo_, hi_ = pct(R["bD"])
                    row.update({"F": R["F"], "F_lo": pct(R["bF"])[0], "F_hi": pct(R["bF"])[1],
                                "A": R["A"], "A_lo": pct(R["bA"])[0], "A_hi": pct(R["bA"])[1],
                                "F_minus_A": R["D"], "F_minus_A_lo": lo_, "F_minus_A_hi": hi_,
                                "p_boot_F_minus_A": p_two(R["bD"]), "B": B, "n_valid_replicates": R["n_valid"],
                                "F_lo_present": pct(R["presentF"])[0], "F_hi_present": pct(R["presentF"])[1],
                                "A_lo_present": pct(R["presentA"])[0], "A_hi_present": pct(R["presentA"])[1],
                                "F_minus_A_lo_present": pct(R["presentD"])[0], "F_minus_A_hi_present": pct(R["presentD"])[1]})
                    s2.append(row)
                    smeta.append({"set": nm, "model": m, "arm": arm, "rule_min_matched_units": mp, "n_species": len(sl),
                                  "B": B, "seed": SEED, "n_recipients": S["nrec"], "n_valid_replicates_fixed_set":
                                  R["n_valid"], "n_replicates_with_a_missing_species": R["n_rep_missing"],
                                  "missing_by_species": " ".join(f"{s}:{int((~np.isfinite(trF[s]['bt'])).sum())}"
                                                                 for s in sl if (~np.isfinite(trF[s]["bt"])).any()),
                                  "bootstrap_sha256_16": sha(S["bw"])})
                    # mean |delta|, leave-one-species-out
                    Dl = {s: trF[s]["pt"] - trA[s]["pt"] for s in sl}
                    BD = np.stack([trF[s]["bt"] - trA[s]["bt"] for s in sl])
                    valid = np.isfinite(BD).all(0)
                    mad_bt = np.where(valid, np.abs(BD).mean(0), np.nan)
                    loo = {}
                    if len(sl) > 1:
                        for s in sl:
                            sub = [x for x in sl if x != s]
                            Rl = species_mean(trF, trA, sub)
                            loo[s] = Rl["D"]
                            l1, h1 = pct(Rl["bD"])
                            sloo.append({"set": nm, "model": m, "arm": arm, "rule_min_matched_units": mp,
                                         "dropped_species": s, "n_species": len(sub), "F": Rl["F"], "A": Rl["A"],
                                         "F_minus_A": Rl["D"], "F_minus_A_lo": l1, "F_minus_A_hi": h1,
                                         "n_valid_replicates": Rl["n_valid"]})
                    ml, mh = pct(mad_bt)
                    ssum.append({"set": nm, "model": m, "arm": arm, "rule_min_matched_units": mp, "n_species": len(sl),
                                 "F_minus_A_all_species": R["D"], "mean_abs_delta": float(np.mean(np.abs(list(Dl.values())))),
                                 "mean_abs_delta_lo": ml, "mean_abs_delta_hi": mh,
                                 "loo_min": min(loo.values()) if loo else np.nan,
                                 "loo_min_dropped": min(loo, key=loo.get) if loo else "",
                                 "loo_max": max(loo.values()) if loo else np.nan,
                                 "loo_max_dropped": max(loo, key=loo.get) if loo else "",
                                 "n_valid_replicates": int(valid.sum())})
                if len(res_arm) == 3:
                    w = {"set": nm, "model": m, "rule_min_matched_units": mp, "n_species": len(sl)}
                    for arm in ARMS:
                        for k_ in ("F", "A", "D"):
                            w[f"{'F_minus_A' if k_ == 'D' else k_}_{arm}"] = res_arm[arm][k_]
                    for k_ in ("F", "A", "D"):
                        nmk = "F_minus_A" if k_ == "D" else k_
                        w[f"{nmk}_full_minus_bm10_from_arms"] = res_arm["full"][k_] - res_arm["bm10"][k_]
                        w[f"{nmk}_check_abs_diff"] = abs(w[f"{nmk}_full_minus_bm10_from_arms"] - res_arm["full-bm10"][k_])
                        lo_, hi_ = pct(res_arm["full"]["b" + k_] - res_arm["bm10"]["b" + k_])
                        w[f"{nmk}_full_minus_bm10_lo"], w[f"{nmk}_full_minus_bm10_hi"] = lo_, hi_
                    wide.append(w)
        # per-species delta and matched / other means (all species of the >= 5 list)
        for m, _ in MODELS:
            for arm in ARMS:
                trF, trA = TR[(nm, m, arm, "F")], TR[(nm, m, arm, "A")]
                for s in SPECIES:
                    bd = trF[s]["bt"] - trA[s]["bt"]
                    lo_, hi_ = pct(bd)
                    sdelta.append({"set": nm, "model": m, "arm": arm, "species": s,
                                   "n_matched_units": trF[s]["n_matched"], "n_other_units": trF[s]["n_other"],
                                   "in_rule_ge5": trF[s]["n_matched"] >= 5, "in_rule_ge20": trF[s]["n_matched"] >= 20,
                                   "tracking_F": trF[s]["pt"], "tracking_A": trA[s]["pt"],
                                   "delta_F_minus_A": trF[s]["pt"] - trA[s]["pt"], "delta_lo": lo_, "delta_hi": hi_,
                                   "n_valid_replicates": int(np.isfinite(bd).sum())})
                    for meth, tr in (("F", trF), ("A", trA)):
                        smo.append({"set": nm, "model": m, "arm": arm, "method": meth, "species": s,
                                    "n_cells": tr[s]["n_cells"], "n_matched": tr[s]["n_matched"],
                                    "n_other": tr[s]["n_other"], "overall_mean": tr[s]["overall_mean"],
                                    "matched_mean": tr[s]["matched_mean"], "other_mean": tr[s]["other_mean"],
                                    "tracking": tr[s]["pt"]})
    save(s2, "s2_F_A_by_model_rule.csv")
    save(wide, "s2_arms_unfiltered_bm10.csv")
    save(sdelta, "s3_species_delta.csv")
    save(ssum, "s3_species_summary.csv")
    save(sloo, "s3_leave_one_species_out.csv")
    save(smo, "s3_matched_other.csv")
    save(smeta, "s3_bootstrap_meta.csv")

    # ---- weights of the common 12 species (held-out; full - bm10)
    S = sets["heldout"]
    s20, s5 = S["sets"][20], S["sets"][5]
    wrows, bb = [], []
    for m, _ in MODELS:
        trF, trA = TR[("heldout", m, "full-bm10", "F")], TR[("heldout", m, "full-bm10", "A")]
        d = {s: trF[s]["pt"] - trA[s]["pt"] for s in s5}
        for s in s5:
            wrows.append({"set": "heldout", "model": m, "arm": "full-bm10", "species": s, "delta_F_minus_A": d[s],
                          "weight_rule_ge20": 1 / len(s20) if s in s20 else 0.0, "weight_rule_ge5": 1 / len(s5),
                          "contribution_ge20": d[s] / len(s20) if s in s20 else 0.0, "contribution_ge5": d[s] / len(s5),
                          "n_matched_units": trF[s]["n_matched"]})
        m20 = float(np.mean([d[s] for s in s20]))
        m5 = float(np.mean([d[s] for s in s5]))
        ex = [s for s in s5 if s not in s20]
        mex = float(np.mean([d[s] for s in ex])) if ex else np.nan
        wrows.append({"set": "heldout", "model": m, "arm": "full-bm10", "species": "SUM (species mean)",
                      "delta_F_minus_A": np.nan, "weight_rule_ge20": 1.0, "weight_rule_ge5": 1.0,
                      "contribution_ge20": m20, "contribution_ge5": m5,
                      "decomposition_holds": abs(m5 - (len(s20) * m20 + len(ex) * mex) / len(s5)) < 1e-12,
                      "note": f"mean_ge5 = ({len(s20)}/{len(s5)}) mean_ge20 + ({len(ex)}/{len(s5)}) mean({' '.join(ex)}); "
                              "per-species values and unit weights inside a species do not depend on the rule"})
        # species with 5 to 19 matched units
        for s in ex:
            bd = trF[s]["bt"] - trA[s]["bt"]
            lo_, hi_ = pct(bd)
            bb.append({"set": "heldout", "model": m, "arm": "full-bm10", "row": s, "n_cells": trF[s]["n_cells"],
                       "n_matched": trF[s]["n_matched"], "n_other": trF[s]["n_other"],
                       "F_overall": trF[s]["overall_mean"], "F_matched": trF[s]["matched_mean"],
                       "F_other": trF[s]["other_mean"], "A_overall": trA[s]["overall_mean"],
                       "A_matched": trA[s]["matched_mean"], "A_other": trA[s]["other_mean"],
                       "tracking_F": trF[s]["pt"], "tracking_A": trA[s]["pt"], "delta": d[s], "delta_lo": lo_,
                       "delta_hi": hi_})
        if ex:
            bd = np.mean([trF[s]["bt"] - trA[s]["bt"] for s in ex], 0)
            lo_, hi_ = pct(bd)
            r20 = [x for x in s2 if x["set"] == "heldout" and x["model"] == m and x["arm"] == "full-bm10"
                   and x["rule_min_matched_units"] == 20][0]["F_minus_A"]
            r5 = [x for x in s2 if x["set"] == "heldout" and x["model"] == m and x["arm"] == "full-bm10"
                  and x["rule_min_matched_units"] == 5][0]["F_minus_A"]
            bb.append({"set": "heldout", "model": m, "arm": "full-bm10", "row": "mean of " + " and ".join(ex),
                       "delta": mex, "delta_lo": lo_, "delta_hi": hi_,
                       "aggregate_ge5": r5, "aggregate_ge20": r20})
    save(wrows, "s3_weights_12_species.csv")
    save(bb, "s3_species_below_20_pairs.csv")

    # ============================================================== 2. unit-level agreement, sign tables, BirdNET clip floor
    floor = {}
    fl_rows, ua, ct, parity = [], [], [], []
    gr = head_groups("birdnet")
    t_raw = {}
    for nm, S in sets.items():
        U = len(S["keys"])
        both_all = {a: np.zeros((U, 15), bool) for a in ("full", "bm10")}
        both_any = {a: np.zeros((U, 15), bool) for a in ("full", "bm10")}
        cnt = {a: np.zeros((U, 15), int) for a in ("full", "bm10")}
        ceil_any = {a: np.zeros((U, 15), bool) for a in ("full", "bm10")}
        maxA = 0.0
        idx_ref = range(U) if not MAXU else range(min(MAXU, U))
        for i in idx_ref:
            ref, _ = frozen_ref(S, "birdnet", S["keys"][i], S["rounds"][i])
            for a in ("full", "bm10"):
                tpf = ref["tp"][gr[a]] <= CLIP + TOL_CLIP
                hff = ref["hoff"][gr[a]] <= CLIP + TOL_CLIP
                b = tpf & hff
                both_all[a][i], both_any[a][i], cnt[a][i] = b.all(0), b.any(0), b.sum(0)
                ceil_any[a][i] = ((ref["tp"][gr[a]] >= -CLIP - TOL_CLIP) | (ref["hoff"][gr[a]] >= -CLIP - TOL_CLIP)).any(0)
                Ar = ref["tp"][gr[a]].mean(0) - ref["hoff"][gr[a]].mean(0)
                maxA = max(maxA, float(np.max(np.abs(Ar - S["Q"]["birdnet"][f"{AM}|{a}"][i]))))
        parity.append({"set": nm, "model": "birdnet", "what": "A from stored tp / hoff bag logits vs qarrays",
                       "n_units": len(idx_ref), "max_abs_diff": maxA})
        # masked scores of the eligible units: floor counts and FreqRISE reconstruction
        el = np.where(S["elig"])[0]
        if MAXU:
            el = el[:MAXU]
        mfloor = {a: np.zeros(U, bool) for a in ("full", "bm10")}
        mfloor_cells = {a: 0 for a in ("full", "bm10")}
        maxF, t1 = 0.0, time.perf_counter()
        H = PRE["birdnet"]["groups"]["H"]
        for i in el:
            k, r = S["keys"][i], S["rounds"][i]
            Mz = frozen_masked(S, "birdnet", k, r)
            c = S["dsi"][i]
            Dz = design(S, k)
            for a in ("full", "bm10"):
                ph = (Mz[:, gr[a], c] <= CLIP + TOL_CLIP).all(0)            # per head: all 500 masked at floor
                mfloor[a][i] = bool(ph.all())
                mfloor_cells[a] += int(ph.sum())
                Fr = (Dz @ Mz[:, gr[a], :].astype(np.float64).mean(1))[H].sum(0)
                maxF = max(maxF, float(np.max(np.abs(Fr - S["Q"]["birdnet"][f"{FM}|{a}"][i]))))
        t_raw[("birdnet", nm)] = (time.perf_counter() - t1) / max(len(el), 1)
        parity.append({"set": nm, "model": "birdnet", "what": "F rebuilt from stored masked scores and the mask rule vs qarrays",
                       "n_units": len(el), "max_abs_diff": maxF, "seconds_per_unit": t_raw[("birdnet", nm)]})
        floor[nm] = (both_all, both_any, mfloor)
        ci_ = S["dsi"]
        for scope, sel_cells in (("eligible donor-species outputs", "elig"), ("tracking cells (recipient lacks species; 14 species)", "cells"),
                                 ("matched tracking cells (donor is the species)", "matched")):
            for a in ("full", "bm10", "both arms"):
                if sel_cells == "elig":
                    idx = el if MAXU else np.where(S["elig"])[0]
                    vals_all = [both_all["full"][i, ci_[i]] & both_all["bm10"][i, ci_[i]] if a == "both arms"
                                else both_all[a][i, ci_[i]] for i in idx]
                    vals_any = [(both_any["full"][i, ci_[i]] | both_any["bm10"][i, ci_[i]]) if a == "both arms"
                                else both_any[a][i, ci_[i]] for i in idx]
                    ncell = [(cnt["full"][i, ci_[i]] + cnt["bm10"][i, ci_[i]]) if a == "both arms" else cnt[a][i, ci_[i]]
                             for i in idx]
                    mf = [(mfloor["full"][i] & mfloor["bm10"][i]) if a == "both arms" else mfloor[a][i] for i in idx]
                    z_A = [abs(S["Q"]["birdnet"][f"{AM}|{'full-bm10' if a == 'both arms' else a}"][i, ci_[i]]) <= TOL0 for i in idx]
                    z_F = [abs(S["Q"]["birdnet"][f"{FM}|{'full-bm10' if a == 'both arms' else a}"][i, ci_[i]]) <= TOL0 for i in idx]
                    fl_rows.append({"set": nm, "scope": scope, "arm": a, "n": len(idx),
                                    "n_both_scores_at_floor_all_heads": int(np.sum(vals_all)),
                                    "n_both_scores_at_floor_any_head": int(np.sum(vals_any)),
                                    "n_head_cells_both_at_floor": int(np.sum(ncell)),
                                    "n_head_cells": len(idx) * (20 if a == "both arms" else 10),
                                    "n_all_masked_scores_at_floor_all_heads": int(np.sum(mf)),
                                    "n_head_cells_all_masked_at_floor": (mfloor_cells["full"] + mfloor_cells["bm10"])
                                    if a == "both arms" else mfloor_cells[a],
                                    "n_A_zero": int(np.sum(z_A)), "n_F_zero": int(np.sum(z_F)),
                                    "n_both_F_and_A_zero": int(np.sum(np.array(z_A) & np.array(z_F))),
                                    "n_any_head_at_ceiling": int(np.sum([(ceil_any["full"][i, ci_[i]] | ceil_any["bm10"][i, ci_[i]])
                                                                         if a == "both arms" else ceil_any[a][i, ci_[i]] for i in idx]))})
                else:
                    tot = n_all = n_any = 0
                    for s in SPECIES:
                        c = SP15.index(s)
                        sel = S["absent"][:, c] & ((S["dsp"] == s) if sel_cells == "matched" else True)
                        if MAXU:
                            sel = sel & (np.arange(U) < MAXU)
                        tot += int(sel.sum())
                        if a == "both arms":
                            n_all += int((both_all["full"][sel, c] & both_all["bm10"][sel, c]).sum())
                            n_any += int((both_any["full"][sel, c] | both_any["bm10"][sel, c]).sum())
                        else:
                            n_all += int(both_all[a][sel, c].sum())
                            n_any += int(both_any[a][sel, c].sum())
                    fl_rows.append({"set": nm, "scope": scope, "arm": a, "n": tot,
                                    "n_both_scores_at_floor_all_heads": n_all, "n_both_scores_at_floor_any_head": n_any})
        log(f"BirdNET clip-floor counts done ({nm})")
        # ---- unit-level agreement
        for m, u_ in MODELS:
            st_ua = pd.read_csv(S["base"] / f"unit_agreement_{m}.csv")
            st_ua = st_ua[st_ua["unit"] == u_]
            for arm in ARMS:
                subsets = [("all eligible", np.ones(U, bool))]
                if m == "birdnet":
                    if arm == "full-bm10":
                        ex = np.array([both_all["full"][i, S["dsi"][i]] & both_all["bm10"][i, S["dsi"][i]] if S["dsi"][i] >= 0
                                       else False for i in range(U)])
                    else:
                        ex = np.array([both_all[arm][i, S["dsi"][i]] if S["dsi"][i] >= 0 else False for i in range(U)])
                    subsets.append(("excluding units with both A scores at the clip floor in every head", ~ex))
                for lab, sel in subsets:
                    idx = np.where(S["elig"] & sel)[0]
                    c = S["dsi"][idx]
                    f = S["Q"][m][f"{FM}|{arm}"][idx, c]
                    a = S["Q"][m][f"{AM}|{arm}"][idx, c]
                    d = f - a
                    sf, sa = sgn(f), sgn(a)
                    Wt = S["bw"][:, S["rec_of"][idx]]
                    Ws = Wt.sum(1)
                    md = (Wt @ d) / Ws
                    mf_, ma_ = (Wt @ f) / Ws, (Wt @ a) / Ws
                    cov = (Wt @ (f * a)) / Ws - mf_ * ma_
                    vf = (Wt @ (f * f)) / Ws - mf_ ** 2
                    va = (Wt @ (a * a)) / Ws - ma_ ** 2
                    with np.errstate(invalid="ignore", divide="ignore"):
                        rb = cov / np.sqrt(vf * va)
                    nz = (sf != 0) & (sa != 0)
                    agree_nz = (sf[nz] == sa[nz]).astype(float)
                    with np.errstate(invalid="ignore", divide="ignore"):
                        ab = (Wt[:, nz] @ agree_nz) / Wt[:, nz].sum(1)
                    st = st_ua[st_ua["arm"] == arm]
                    row = {"set": nm, "model": m, "arm": arm, "subset": lab, "n": len(idx),
                           "n_recipients": int(np.unique(S["rec_of"][idx]).size),
                           "mean_F": float(f.mean()), "mean_A": float(a.mean()),
                           "mean_F_minus_A": float(d.mean()), "mean_F_minus_A_lo": pct(md)[0],
                           "mean_F_minus_A_hi": pct(md)[1], "mean_abs_F_minus_A": float(np.abs(d).mean()),
                           "median_abs_F_minus_A": float(np.median(np.abs(d))),
                           "pearson_r": float(np.corrcoef(f, a)[0, 1]) if f.std() > 0 and a.std() > 0 else np.nan,
                           "pearson_r_lo": pct(rb)[0], "pearson_r_hi": pct(rb)[1],
                           "sign_agreement_nonzero_pairs": float(agree_nz.mean()) if nz.any() else np.nan,
                           "sign_agreement_lo": pct(ab)[0], "sign_agreement_hi": pct(ab)[1],
                           "n_nonzero_pairs": int(nz.sum()), "n_F_zero": int((sf == 0).sum()), "n_A_zero": int((sa == 0).sum()),
                           "sign_agreement_np_sign": float(np.mean(np.sign(f) == np.sign(a)))}
                    if lab == "all eligible" and len(st):
                        row["stored_pearson_r"] = st.iloc[0]["pearson_r_donor_species"]
                        row["stored_sign_agreement"] = st.iloc[0]["sign_agreement_donor_species"]
                        row["stored_n"] = st.iloc[0]["n_donor_species_units"]
                    ua.append(row)
                    for vF in (-1, 0, 1):
                        for vA in (-1, 0, 1):
                            ct.append({"set": nm, "model": m, "arm": arm, "subset": lab,
                                       "sign_F": {-1: "minus", 0: "zero", 1: "plus"}[vF],
                                       "sign_A": {-1: "minus", 0: "zero", 1: "plus"}[vA],
                                       "count": int(((sf == vF) & (sa == vA)).sum())})
        # ---- parity of the other models on a fixed sample of units (every 25th unit)
        samp = list(range(0, U, 25))[: (MAXU or 10 ** 9)]
        for m in ("perch2n", "perch_ft_partial", "perch_ft_full"):
            mxF = mxA = 0.0
            t1 = time.perf_counter()
            Hm = PRE[m]["groups"]["H"]
            for i in samp:
                k, r = S["keys"][i], S["rounds"][i]
                Dz = design(S, k)
                if m in FROZEN:
                    g2 = head_groups(m)
                    Mz = frozen_masked(S, m, k, r)
                    ref, _ = frozen_ref(S, m, k, r)
                    for a in ("full", "bm10"):
                        Fr = (Dz @ Mz[:, g2[a], :].astype(np.float64).mean(1))[Hm].sum(0)
                        Ar = ref["tp"][g2[a]].mean(0) - ref["hoff"][g2[a]].mean(0)
                        mxF = max(mxF, float(np.max(np.abs(Fr - S["Q"][m][f"{FM}|{a}"][i]))))
                        mxA = max(mxA, float(np.max(np.abs(Ar - S["Q"][m][f"{AM}|{a}"][i]))))
                else:
                    fu = ft_unit(S, m, k, r)
                    for a in ("full", "bm10"):
                        Fr = (Dz @ fu[a]["z"])[Hm].sum(0)
                        Ar = fu[a]["tp"] - fu[a]["hoff"]
                        mxF = max(mxF, float(np.max(np.abs(Fr - S["Q"][m][f"{FM}|{a}"][i]))))
                        mxA = max(mxA, float(np.max(np.abs(Ar - S["Q"][m][f"{AM}|{a}"][i]))))
            t_raw[(m, nm)] = (time.perf_counter() - t1) / max(len(samp), 1)
            parity.append({"set": nm, "model": m, "what": "F rebuilt from stored masked scores and the mask rule vs qarrays",
                           "n_units": len(samp), "max_abs_diff": mxF, "seconds_per_unit": t_raw[(m, nm)]})
            parity.append({"set": nm, "model": m, "what": "A from stored tp / hoff logits vs qarrays",
                           "n_units": len(samp), "max_abs_diff": mxA})
        log(f"unit agreement and parity done ({nm})")
    save(ua, "s2_unit_agreement.csv")
    save(ct, "s2_crosstab.csv")
    save(fl_rows, "s2_birdnet_clip_floor.csv")

    # ============================================================== 4. bands, masks, definitions
    bm = []
    for m, _ in MODELS:
        p = PRE[m]
        e = p["edges_hz"]
        bands = p["bands_hz"]
        bm.append({"check": "band layout", "set": "dev+heldout", "model": m, "result":
                   bool(p["K"] == 32 and e[20] == 10000.0 and e[23] == 11500.0 and e[29] == 14500.0
                        and p["groups"]["H"] == list(range(20, 32)) and p["groups"]["plant"] == list(range(23, 29))),
                   "detail": f"K={p['K']}, sr={p['sr']}, 31 bands of 500 Hz from 0 to 15.5 kHz + last band {bands[-1]}; "
                             f"H = bands 20-31 = {bands[20][0]:.0f} Hz to {bands[-1][1]:.0f} Hz (Nyquist); "
                             f"planted group = bands 23-28 = {bands[23][0]:.0f}-{bands[28][1]:.0f} Hz"})
    same_edges = all(PRE[m]["edges_hz"] == PRE["birdnet"]["edges_hz"] for m, _ in MODELS)
    bm.append({"check": "lower band edges identical for the four models", "set": "dev+heldout", "model": "all",
               "result": bool(same_edges), "detail": "only the upper edge of the last band differs (Nyquist 24 kHz vs 16 kHz)"})
    uc = yaml.safe_load(open(CODE / "experiments" / "dev_used" / "config.yaml", encoding="utf-8"))["plant"]
    bm.append({"check": "planted cue band", "set": "dev", "model": "all", "result": list(uc["band_hz"]) == [11500, 14500],
               "detail": f"band {uc['band_hz']} Hz, level re RMS in {uc['ref_band_hz']} Hz, levels {uc.get('levels_db')}, "
                         f"Butterworth order {uc['order']}; FreqRISE planted group covers it exactly (bands 23-28)"})
    bm.append({"check": "band H removed in A (direct deletion)", "set": "dev+heldout", "model": "all", "result": True,
               "detail": "same soft 32-band FreqRISE gains with bands 20-31 set to 0 (masking.py hoff), i.e. the "
                         "same band H as in F; transplant band H = 10 kHz-Nyquist of the 5-band dev_band layout (tp_common.EDGES5)"})
    Ms = {m: np.load(FX / m / "masks.npz") for m, _ in MODELS}
    same_m = all(np.array_equal(Ms[m]["masks"], Ms["birdnet"]["masks"]) for m, _ in MODELS)
    dev = sets["dev"]
    regen, _ = FL.recording_masks(PRE["birdnet"]["keys"], 500, 32, 0.5, SEED, True)
    for nm, S in sets.items():
        M = S["masks"]
        anti = bool(np.all(M[:, :250] + M[:, 250:] == 1))
        bal = bool(np.all(M.sum(1) == 250))
        bm.append({"check": "mask rule: 500 per recording = 250 Bernoulli(0.5)^32 draws + their complements", "set": nm,
                   "model": "all", "result": anti and bal,
                   "detail": f"masks {M.shape}; antithetic {anti}; every band kept in exactly 250 of 500 masks {bal}; "
                             f"seed = seed_of('{SEED}', 'freqxai_mask', key); sha256[:16] {sha(M)}"})
    bm.append({"check": "stored dev masks identical for the four models and equal to the regenerated rule", "set": "dev",
               "model": "all", "result": bool(same_m and np.array_equal(regen, Ms["birdnet"]["masks"])),
               "detail": f"identical across models {same_m}; regenerated == stored {np.array_equal(regen, Ms['birdnet']['masks'])}; "
                         f"pre.json keys identical {all(PRE[m]['keys'] == PRE['birdnet']['keys'] for m, _ in MODELS)}"})
    hk = sets["heldout"]["mask_keys"]
    bm.append({"check": "held-out masks: not stored on disk; rebuilt with the same rule for the 250 recipients",
               "set": "heldout", "model": "all", "result": hk == sets["heldout"]["uk"],
               "detail": "recipients = pick_subset(510 pooled held-out keys, 250, 20261121); order equals the stored per-unit arrays: "
                         f"{hk == sets['heldout']['uk']}; dev mask rule reused (masking.heldout_pre)"})
    bm.append({"check": "mask sharing across arms", "set": "dev+heldout", "model": "all", "result": True,
               "detail": "frozen: each masked signal is embedded once and scored by all 120 stored heads (one chunk row), so "
                         "unfiltered and bm10 heads see identical masked inputs; fine-tuned: the masked 5-s windows are built "
                         "once per unit and scored by every checkpoint (masking.stage_fn); confirmed numerically by the "
                         "F rebuild below for both arms"})
    for p_ in parity:
        bm.append({"check": f"parity: {p_['what']}", "set": p_["set"], "model": p_["model"],
                   "result": bool(p_["max_abs_diff"] < 1e-6), "detail": f"units {p_['n_units']}; max |diff| {p_['max_abs_diff']:.3g}"
                   + (f"; {p_['seconds_per_unit']:.2f} s per unit to read and rebuild" if "seconds_per_unit" in p_ else "")})
    save(bm, "s4_band_mask_checks.csv")

    log("finished OK")


if __name__ == "__main__":
    main()
