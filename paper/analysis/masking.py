#!/usr/bin/env python
"""Random frequency masks (FreqRISE) on transplanted recordings, against the direct removal of band H.

Inputs. --set adev: the 100 development recordings of experiments/dev_rev/freq_xai.py (subset seed 20261121); --set
heldout: 250 of the 510 held-out recordings (fixed random subset, seed 20261121). Each recording gets the band H of its
donors of rounds 0 and 1 with the transplant of the audit (donors.csv, gain = donor's own band-H-to-1-10-kHz ratio).
For every (recipient, round) = one unit:
  tp      the transplanted recording, all 32 bands kept (reference)
  hoff    the same input with band H removed (the 12 mask bands >= 10 kHz masked)       -> direct removal
  clean   the recipient without transplant, all bands kept                              -> transplant effect
  masks   the 500 random masks of that recording (common random numbers over models and arms)
Models and read-outs: frozen BirdNET / Perch 2.0 with the stored linear heads (bag logit of the recording and of one
window), fine-tuned Perch 2.0 (partial, full) on that window with every seed of the full and bm10 arms.

Stages: EMB (frozen; --model birdnet|perch2n; sharded) / FN (fine-tuned; sharded) / ANALYZE (all models)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "common")]
import tp_common as X  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

ROUNDS = (0, 1)
OUTA = X.OUT / "masking"
SET = "adev"
N_HELDOUT = 250                     # held-out recipients (fixed random subset of the 510, seed 20261121)
FX = X.RUNS / "dev_rev" / "freq_xai"
FROZEN = ("birdnet", "perch2n")
FT = ("perch_ft_partial", "perch_ft_full")
CHUNK = 100


def fx_pre(model: str):
    pre = json.loads((FX / model / "pre.json").read_text())
    if SET == "heldout":
        return heldout_pre(pre)
    mz = np.load(FX / model / "masks.npz")
    if X.SMOKE_MASKS:
        return pre, mz["masks"][:, :X.SMOKE_MASKS], mz["pair"][:X.SMOKE_MASKS]
    return pre, mz["masks"], mz["pair"]


def heldout_pre(dev_pre: dict):
    """Held-out recipients: a fixed random subset of the 510 pooled held-out recordings (freq_xai_lib.pick_subset,
    seed 20261121), the dev band layout and the dev mask rule (one Bernoulli(0.5) antithetic mask set per recording,
    freq_xai_lib.recording_masks, seed 20261121, N = 500)."""
    import freq_xai_lib as F

    keys = F.pick_subset(X.plan_keys("heldout"), N_HELDOUT, 20261121)
    pre = dict(dev_pre, keys=keys)
    M, pair = F.recording_masks(keys, 500, int(dev_pre["K"]), 0.5, 20261121, True)
    if X.SMOKE_MASKS:
        return pre, M[:, :X.SMOKE_MASKS], pair[:X.SMOKE_MASKS]
    return pre, M, pair


def units(keys, shard, nshards):
    u = [(k, r) for k in keys for r in ROUNDS]
    return [x for i, x in enumerate(u) if i % nshards == shard]


def unit_signals(key: str, r: int, sr: int, edges, d: dict):
    """(Masker of the transplanted recording, Masker of the clean recording, level dict); d = donors.csv row."""
    import freq_xai_lib as F

    assert str(d["key"]) == key and int(d["round"]) == r
    x = X.mono(X.audio_path(key), key, sr)
    dd = X.mono(d["donor_path"], d["donor_key"], sr)
    tp = X.transplant(x, dd, sr)
    lev = {k: v for k, v in tp.items() if not isinstance(v, np.ndarray)}
    lev.update({"donor_key": d["donor_key"], "donor_species": d["donor_species"], "round": r, "key": key})
    return F.Masker(tp["tp"].astype(np.float64), sr, edges), F.Masker(x, sr, edges), lev


# ---------------------------------------------------------------------------------------------- frozen encoders
def frozen_unit(task):
    import freq_xai_lib as F

    t0 = time.perf_counter()
    enc, key, r = task["model"], task["key"], int(task["round"])
    sr = X.SR[enc]
    od = Path(task["out"]) / f"{key}__r{r}"
    hz = np.load(task["heads"])
    Wall, ball = hz["W"].astype(np.float64), hz["b"].astype(np.float64)
    mk, mc, lev = unit_signals(key, r, sr, task["edges"], task["donor"])
    M = np.asarray(task["M"], np.uint8)
    K = M.shape[1]
    hoff = np.ones(K)
    hoff[task["H"]] = 0.0
    ref_p = od / "ref.npz"
    if ref_p.exists():
        widx = int(np.load(ref_p)["widx"])
    else:
        e, _, _ = X.embed(mk.apply(np.ones(K)), enc, key)
        widx = F.window_index(key, e.shape[0])
        eh, _, _ = X.embed(mk.apply(hoff), enc, key)
        ec, _, _ = X.embed(mc.apply(np.ones(K)), enc, key)
        out = {"widx": widx, "emb_tp": e}
        for nm, ee in (("tp", e), ("hoff", eh), ("clean", ec)):
            out[f"{nm}_bag"] = F.heads_bag_logits(ee, Wall, ball).astype(np.float32)
            out[f"{nm}_win"] = F.heads_bag_logits(ee[widx:widx + 1], Wall, ball).astype(np.float32)
        X.atomic_npz(ref_p, **out)
        X.write_json(od / "level.json", lev)
    for c0 in range(0, M.shape[0], CHUNK):
        p = od / f"chunk_{c0 // CHUNK:02d}.npz"
        if p.exists():
            continue
        bags, wins = [], []
        for m in M[c0:c0 + CHUNK]:
            e, _, _ = X.embed(mk.apply(m), enc, key)
            bags.append(F.heads_bag_logits(e, Wall, ball))
            wins.append(F.heads_bag_logits(e[widx:widx + 1], Wall, ball))
        X.atomic_npz(p, bag=np.stack(bags).astype(np.float32), win=np.stack(wins).astype(np.float32), first=c0)
    return {"unit": f"{key}__r{r}", "seconds": time.perf_counter() - t0}


def unit_done(od: Path, N: int) -> bool:
    return (od / "ref.npz").exists() and all((od / f"chunk_{c:02d}.npz").exists() for c in range(-(-N // CHUNK)))


def stage_emb(a) -> None:
    pre, Ms, _ = fx_pre(a.model)
    keys = pre["keys"]
    row = {k: i for i, k in enumerate(keys)}
    out = OUTA / a.model / "units"
    don = X.donors(SET, ROUNDS)
    don = don[don["key"].isin(keys)]
    dj = OUTA / a.model / "donors_subset.json"
    if not dj.exists():
        X.write_json(dj, don.to_dict("records"))
    todo = [(k, r) for k, r in units(keys, a.shard, a.nshards) if not unit_done(out / f"{k}__r{r}", Ms.shape[1])]
    drow = {(str(d["key"]), int(d["round"])): d for d in don.to_dict("records")}
    tasks = [{"model": a.model, "key": k, "round": r, "out": str(out), "heads": str(FX / a.model / "heads.npz"),
              "donor": drow[(k, r)], "M": Ms[row[k]].tolist(), "edges": pre["edges_hz"], "H": pre["groups"]["H"]}
             for k, r in todo]
    lg = OUTA / a.model / "logs" / f"emb_shard{a.shard}.log"
    gr = X.gpu_record()
    X.write_json(OUTA / a.model / "logs" / f"gpu_emb_shard{a.shard}_{gr['job']}.json", gr)
    X.log(lg, f"EMB {a.model} shard {a.shard}/{a.nshards}: {len(tasks)} units; gpu {gr['gpus']}")
    t0 = time.perf_counter()
    if a.model == "perch2n" or a.workers <= 1:
        X.init_encoder(a.model)
        for t in tasks:
            X.log(lg, f"  {frozen_unit(t)}")
    else:
        from pamwsl.birdnet import init_extract_worker
        from pamwsl.units import run_pool

        outs = run_pool(frozen_unit, tasks, workers=a.workers, initializer=init_extract_worker,
                        initargs=X.init_args(a.model), log=lambda m: X.log(lg, m))
        for o in outs:
            if not o.ok:
                X.log(lg, f"FAILED {tasks[o.index]['key']} r{tasks[o.index]['round']}: {o.error}")
    miss = [u for u in units(keys, a.shard, a.nshards) if not unit_done(out / f"{u[0]}__r{u[1]}", Ms.shape[1])]
    X.log(lg, f"EMB shard {a.shard} done in {time.perf_counter() - t0:.0f}s; incomplete {len(miss)}")
    if miss:
        raise SystemExit(1)


# ---------------------------------------------------------------------------------------------- fine-tuned models
def fn_spec(model: str):
    cfg = yaml.safe_load(open(X.CODE / "experiments" / "dev_rev" / "config_freqxai.yaml", encoding="utf-8"))
    return cfg["fn_models"][model], cfg["ft_roots"]["pegasus"]


def stage_fn(a) -> None:
    import freq_xai_lib as F
    import ft_common
    from pamwsl.windows import make_grid

    spec, ft_root = fn_spec(a.model)
    pre, Ms, _ = fx_pre(a.model)
    keys = pre["keys"]
    row = {k: i for i, k in enumerate(keys)}
    K = Ms.shape[2]
    hoff = np.ones(K)
    hoff[pre["groups"]["H"]] = 0.0
    sp = X.anura15()
    don = X.donors(SET, ROUNDS)
    ck = [(arm, sd) for arm in ("full", "bm10") for sd in spec["seeds"]]
    out = OUTA / a.model / "fn"
    lg = OUTA / a.model / "logs" / f"fn_shard{a.shard}.log"
    gr = X.gpu_record()
    X.write_json(OUTA / a.model / "logs" / f"gpu_fn_shard{a.shard}_{gr['job']}.json", gr)
    my = units(keys, a.shard, a.nshards)
    X.log(lg, f"FN {a.model} shard {a.shard}/{a.nshards}: {len(my)} units x {len(ck)} checkpoints; gpu {gr['gpus']}")
    t0 = time.perf_counter()
    grid_n = None
    block = int(a.block)
    for b0 in range(0, len(my), block):
        blk = [u for u in my[b0:b0 + block]
               if not all((out / f"{arm}__s{sd}" / f"{u[0]}__r{u[1]}.npz").exists() for arm, sd in ck)]
        if not blk:
            continue
        rows, levs = {}, {}
        for k, r in blk:
            d = don[(don["key"] == k) & (don["round"] == r)].iloc[0].to_dict()
            mk, mc, lev = unit_signals(k, r, 32000, pre["edges_hz"], d)
            if grid_n is None or grid_n[0] != mk.n:
                tmp = F.ScoreFnModel(lambda z: z, 32000, spec, sp, make_grid=make_grid)
                grid_n = (mk.n, tmp.grid(mk.n))
            g = grid_n[1]
            widx = F.window_index(k, len(g))
            s_, e_ = g[widx]
            sl = slice(s_, e_)
            R_ = np.empty((Ms.shape[1] + 3, e_ - s_), np.float32)
            R_[0] = mk.apply(np.ones(K), sl)
            R_[1] = mk.apply(hoff, sl)
            R_[2] = mc.apply(np.ones(K), sl)
            for j, m in enumerate(Ms[row[k]]):
                R_[j + 3] = mk.apply(m, sl)
            rows[(k, r)] = (R_, widx)
            lev["widx"] = widx
            levs[(k, r)] = lev
            X.write_json(OUTA / a.model / "levels" / f"{k}__r{r}.json", lev)
        X.log(lg, f"  block {b0}: {len(blk)} units prepared ({time.perf_counter() - t0:.0f}s)")
        for arm, sd in ck:
            label = f"{arm}__s{sd}"
            need = [u for u in blk if not (out / label / f"{u[0]}__r{u[1]}.npz").exists()]
            if not need:
                continue
            p = Path(str(spec["ckpt"]).format(ft_root=ft_root, arm=arm, seed=sd))
            h = ft_common.load_handle(str(p))
            m = F.ScoreFnModel(h["score_fn"], int(h["sr"]), spec, sp, make_grid=make_grid, fn_species=h.get("species"))
            for u in need:
                R_, widx = rows[u]
                Z = m._call(R_)
                X.atomic_npz(out / label / f"{u[0]}__r{u[1]}.npz", tp=Z[0].astype(np.float32),
                             hoff=Z[1].astype(np.float32), clean=Z[2].astype(np.float32),
                             z=Z[3:].astype(np.float32), widx=widx)
            del m, h
            X.log(lg, f"  {label}: {len(need)} units ({time.perf_counter() - t0:.0f}s)")
    X.log(lg, f"FN shard {a.shard} done in {time.perf_counter() - t0:.0f}s")


# ---------------------------------------------------------------------------------------------- ANALYZE
def load_frozen(model: str, keys, N: int):
    """{unit: {'bag'|'win': (F [U, N, Hh, C], tp, hoff, clean [U, Hh, C])}} with Hh = all 120 stored heads."""
    meta = json.loads((FX / model / "heads.json").read_text())
    C = 15
    us = [(k, r) for k in keys for r in ROUNDS]
    res = {}
    for u in ("bag", "win"):
        Fz = np.empty((len(us), N, len(meta), C), np.float32)
        ref = {nm: np.empty((len(us), len(meta), C), np.float32) for nm in ("tp", "hoff", "clean")}
        for i, (k, r) in enumerate(us):
            od = OUTA / model / "units" / f"{k}__r{r}"
            z = np.load(od / "ref.npz")
            for nm in ref:
                ref[nm][i] = z[f"{nm}_{u}"].reshape(len(meta), C)
            for c in range(-(-N // CHUNK)):
                q = np.load(od / f"chunk_{c:02d}.npz")
                a0 = int(q["first"])
                Fz[i, a0:a0 + q[u].shape[0]] = q[u].reshape(q[u].shape[0], len(meta), C)
        res["recording" if u == "bag" else "window1"] = (Fz, ref)
    groups = {}
    for j, h in enumerate(meta):
        groups.setdefault((h["arm"], h["loss"], h["ck"]), []).append(j)
    return res, groups, us


def load_ft(model: str, keys, N: int, seeds):
    us = [(k, r) for k in keys for r in ROUNDS]
    labs = [f"{arm}__s{sd}" for arm in ("full", "bm10") for sd in seeds]
    Fz = np.empty((len(us), N, len(labs), 15), np.float32)
    ref = {nm: np.empty((len(us), len(labs), 15), np.float32) for nm in ("tp", "hoff", "clean")}
    for i, (k, r) in enumerate(us):
        for j, lab in enumerate(labs):
            z = np.load(OUTA / model / "fn" / lab / f"{k}__r{r}.npz")
            Fz[i, :, j] = z["z"]
            for nm in ref:
                ref[nm][i, j] = z[nm]
    groups = {("full", "-", "-"): [j for j, l in enumerate(labs) if l.startswith("full__")],
              ("bm10", "-", "-"): [j for j, l in enumerate(labs) if l.startswith("bm10__")]}
    return {"window1": (Fz, ref)}, groups, us


def clean_s9(model: str, unit: str, design, H, keep, groups_ft=None):
    """The contrast on clean audio (full - bm10, H, mean over kept species, OLS) recomputed from the stored
    FreqRISE scores of dev_rev/freq_xai: parity check of this analysis code."""
    import freq_xai_lib as F

    pre = json.loads((FX / model / "pre.json").read_text())
    keys = pre["keys"]
    if model in FROZEN:
        meta = json.loads((FX / model / "heads.json").read_text())
        z = np.load(FX / model / "scores" / "clean.npz")
        Z = z["bag" if unit == "recording" else "win"].astype(np.float64)
        Z = Z.reshape(Z.shape[0], Z.shape[1], len(meta), 15)
        jf = [j for j, h in enumerate(meta) if (h["arm"], h["loss"], h["ck"]) == ("full", "bce", "best_micro")]
        jb = [j for j, h in enumerate(meta) if (h["arm"], h["loss"], h["ck"]) == ("bm10", "bce", "best_micro")]
        D = Z[:, :, jf].mean(2) - Z[:, :, jb].mean(2)
    else:
        spec, _ = fn_spec(model)
        D = 0
        for arm, sign in (("full", 1), ("bm10", -1)):
            Zs = np.stack([np.stack([np.load(FX / model / "fn_scores" / f"{arm}__s{sd}" / "clean" / f"{k}.npz")["z"]
                                     for k in keys]) for sd in spec["seeds"]], 0).astype(np.float64).mean(0)
            D = D + sign * Zs
    I = F.apply_design(design, D)                     # [n, K, C]
    q = I[:, H, :].sum(1)[:, keep].mean(1)
    bw = F.boot_counts(len(keys), 1000, 20261121)
    pt, bt = F.boot_mean(q, bw)
    lo, hi = F.ci(bt)
    return float(pt), float(lo), float(hi)


def stage_analyze(a) -> None:
    import freq_xai_lib as F

    for model in a.models.split(","):
        rows, unit_rows = [], []
        pre, Ms, _ = fx_pre(model)
        keys = pre["keys"]
        N, K = Ms.shape[1], Ms.shape[2]
        if not model_complete(model, keys, N):
            X.log(OUTA / "analyze.log", f"ANALYZE {model}: outputs incomplete, skipped")
            if a.if_complete:
                continue
            raise SystemExit(f"{model}: outputs incomplete")
        H = pre["groups"]["H"]
        sp = X.anura15()
        tz = np.load(FX / "perch_ft_full" / "truth.npz")          # dev: same 100 keys for all four models
        keep = tz["keep"].astype(bool)                            # the 14 kept species (dev rule, fixed)
        if SET == "heldout":
            th = np.load(X.HELDOUT / "birdnet" / "truth_pooled.npz")
            ixh = {str(k): i for i, k in enumerate(th["keys"])}
            Yk = th["Y_bag"].astype(bool)[[ixh[k] for k in keys]]
        else:
            assert [str(k) for k in tz["keys"]] == list(keys)
            Yk = tz["Y"].astype(bool)
        ols1 = F.recording_designs(Ms, 0.5)["ols"]                  # [n_rec, K, N]
        # comparison with the stored contrast on clean audio
        units_ = ["recording", "window1"] if model in FROZEN else ["window1"]
        for u in (units_ if SET != "heldout" else []):
            pt, lo, hi = clean_s9(model, u, ols1, H, keep)
            rows.append({"model": model, "unit": u, "inputs": "clean (recomputed)", "measure": "FreqRISE OLS",
                         "statistic": "mean over kept species", "est": pt, "lo": lo, "hi": hi, "B": 1000})
        if model in FROZEN:
            data, groups, us = load_frozen(model, keys, N)
            gf, gb = groups[("full", "bce", "best_micro")], groups[("bm10", "bce", "best_micro")]
        else:
            spec, _ = fn_spec(model)
            data, groups, us = load_ft(model, keys, N, spec["seeds"])
            gf, gb = groups[("full", "-", "-")], groups[("bm10", "-", "-")]
        rec_of = np.array([keys.index(k) for k, _ in us])
        A_u = ols1[rec_of]                                         # [U, K, N] design of each unit's recording
        don = X.donors(SET, ROUNDS).set_index(["key", "round"])
        dsp = np.array([don.loc[(k, r), "donor_species"] for k, r in us])
        dsi = np.array([sp.index(s) if s in sp else -1 for s in dsp])
        absent = ~Yk[rec_of]                                       # [U, C] recipient lacks species c
        lev = []
        for k, r in us:
            pth = (OUTA / model / "units" / f"{k}__r{r}" / "level.json") if model in FROZEN else \
                  (OUTA / model / "levels" / f"{k}__r{r}.json")
            lev.append(json.loads(pth.read_text()))
        rows_extra = {"n_units": len(us), "n_recipients": len(keys)}
        bw = X.boot_weights(len(keys), 2000, 20261121)            # recipients resampled (rounds stay with recipient)
        for u, (Fz, ref) in data.items():
            Fz = Fz.astype(np.float64)
            arms = {"full": Fz[:, :, gf].mean(2), "bm10": Fz[:, :, gb].mean(2)}
            refs = {nm: {"full": ref[nm][:, gf].astype(np.float64).mean(1), "bm10": ref[nm][:, gb].astype(np.float64).mean(1)}
                    for nm in ref}
            meas = {}
            for arm in ("full", "bm10"):
                I = np.einsum("ukn,unc->ukc", A_u, arms[arm])        # OLS FreqRISE importance [U, K, C]
                meas[("FreqRISE OLS (band H)", arm)] = I[:, H, :].sum(1)
                meas[("direct: tp - tp without band H", arm)] = refs["tp"][arm] - refs["hoff"][arm]
                meas[("transplant effect: tp - clean", arm)] = refs["tp"][arm] - refs["clean"][arm]
                meas[("tp without band H - clean", arm)] = refs["hoff"][arm] - refs["clean"][arm]
                # FreqRISE completeness check: the mask-mean prediction of the all-kept value
            names = sorted({m for m, _ in meas})
            stats = {}
            for nm in names:
                for arm in ("full", "bm10", "full-bm10"):
                    q = meas[(nm, "full")] - meas[(nm, "bm10")] if arm == "full-bm10" else meas[(nm, arm)]
                    stats[(nm, arm)] = q
            X.atomic_npz(OUTA / f"qarrays_{model}_{u}.npz", keys=np.array([k for k, _ in us]),
                         rounds=np.array([r for _, r in us]), dsp=dsp.astype(str), absent=absent, keep=keep,
                         **{f"{nm2}|{arm2}": v for (nm2, arm2), v in stats.items()})
            # per-recipient aggregation helpers ---------------------------------------------------------------
            def per_recipient(v, w):
                """v, w [U] -> numerator / denominator per recipient (sum over its units)."""
                num = np.zeros(len(keys))
                den = np.zeros(len(keys))
                np.add.at(num, rec_of, v * w)
                np.add.at(den, rec_of, w)
                return num, den

            def ratio_boot(num, den):
                return float(num.sum() / den.sum()), (bw @ num) / (bw @ den)

            res = {}
            for (nm, arm), q in stats.items():
                # (1) mean over kept species, all units
                num, den = per_recipient(q[:, keep].mean(1), np.ones(len(us)))
                res[(nm, arm, "mean over kept species")] = ratio_boot(num, den)
                # (2) donor-species logit, units whose donor species is kept and absent from the recipient
                ok = np.array([dsi[i] >= 0 and keep[dsi[i]] and absent[i, dsi[i]] for i in range(len(us))])
                v = np.array([q[i, dsi[i]] if ok[i] else 0.0 for i in range(len(us))])
                num, den = per_recipient(v, ok.astype(float))
                res[(nm, arm, "donor-species logit")] = ratio_boot(num, den)
                # (3) tracking (as Tr / L): per species, donor of that species minus donor of another species,
                # recipients lacking the species; species mean over the 14 species with >= 5 matched units
                pts, bts, used = [], [], []
                for s in X.SPECIES:
                    c = sp.index(s)
                    m1 = (dsp == s) & absent[:, c]
                    m0 = (dsp != s) & absent[:, c]
                    if m1.sum() < 5:
                        continue
                    n1, d1 = per_recipient(q[:, c], m1.astype(float))
                    n0, d0 = per_recipient(q[:, c], m0.astype(float))
                    pts.append(n1.sum() / d1.sum() - n0.sum() / d0.sum())
                    with np.errstate(invalid="ignore", divide="ignore"):
                        bts.append((bw @ n1) / (bw @ d1) - (bw @ n0) / (bw @ d0))
                    used.append(s)
                res[(nm, arm, "tracking (species mean)")] = (float(np.mean(pts)), np.nanmean(np.stack(bts), 0))
                rows_extra[f"tracking_species_{u}"] = " ".join(used)
            for (nm, arm, st), (pt, bt) in res.items():
                lo, hi = X.ci(bt)
                rows.append({"model": model, "unit": u, "inputs": "transplanted (rounds 0-1)", "measure": nm,
                             "arm": arm, "statistic": st, "est": pt, "lo": lo, "hi": hi, "p_boot": X.p_two_sided(bt),
                             "B": 2000, "n_units": len(us)})
            # agreement FreqRISE vs direct, full - bm10 contrast (and per arm): ratio, difference, sign
            for st in ("mean over kept species", "donor-species logit", "tracking (species mean)"):
                for arm in ("full-bm10", "full", "bm10"):
                    pf, bf = res[("FreqRISE OLS (band H)", arm, st)]
                    pdd, bd = res[("direct: tp - tp without band H", arm, st)]
                    lo, hi = X.ci(bf - bd)
                    with np.errstate(invalid="ignore", divide="ignore"):
                        rlo, rhi = X.ci(bf / bd)
                    rows.append({"model": model, "unit": u, "inputs": "transplanted (rounds 0-1)",
                                 "measure": "FreqRISE - direct", "arm": arm, "statistic": st, "est": pf - pdd,
                                 "lo": lo, "hi": hi, "p_boot": X.p_two_sided(bf - bd), "B": 2000,
                                 "ratio_FreqRISE_over_direct": pf / pdd if pdd != 0 else np.nan,
                                 "ratio_lo": rlo, "ratio_hi": rhi,
                                 "share_boot_same_sign": float(np.mean(np.sign(bf) == np.sign(bd))),
                                 "point_same_sign": bool(np.sign(pf) == np.sign(pdd))})
            # unit-level agreement on the donor-species logit (full - bm10 and per arm): Pearson r, sign agreement
            ok = np.array([dsi[i] >= 0 and keep[dsi[i]] and absent[i, dsi[i]] for i in range(len(us))])
            for arm in ("full-bm10", "full", "bm10"):
                f_ = np.array([stats[("FreqRISE OLS (band H)", arm)][i, dsi[i]] for i in np.where(ok)[0]])
                d_ = np.array([stats[("direct: tp - tp without band H", arm)][i, dsi[i]] for i in np.where(ok)[0]])
                allf = stats[("FreqRISE OLS (band H)", arm)][:, keep].ravel()
                alld = stats[("direct: tp - tp without band H", arm)][:, keep].ravel()
                unit_rows.append({"model": model, "unit": u, "arm": arm, "n_donor_species_units": int(ok.sum()),
                                  "pearson_r_donor_species": float(np.corrcoef(f_, d_)[0, 1]),
                                  "sign_agreement_donor_species": float(np.mean(np.sign(f_) == np.sign(d_))),
                                  "pearson_r_all_kept_logits": float(np.corrcoef(allf, alld)[0, 1]),
                                  "sign_agreement_all_kept_logits": float(np.mean(np.sign(allf) == np.sign(alld))),
                                  "slope_FreqRISE_on_direct_all": float(np.polyfit(alld, allf, 1)[0])})
            # per-unit table (donor-species logit) for figures
            pu = pd.DataFrame({"key": [k for k, _ in us], "round": [r for _, r in us], "donor_species": dsp,
                               "donor_species_scored": ok})
            for nm in names:
                for arm in ("full", "bm10", "full-bm10"):
                    pu[f"{nm} | {arm}"] = [stats[(nm, arm)][i, dsi[i]] if dsi[i] >= 0 else np.nan for i in range(len(us))]
            pu["gain"] = [l["gain"] for l in lev]
            pu["rho_d_db"] = [10 * np.log10(l["rho_d"]) for l in lev]
            csv_atomic(pu, OUTA / f"units_{model}_{u}.csv")
        X.write_json(OUTA / f"meta_{model}.json", rows_extra)
        csv_atomic(pd.DataFrame(rows), OUTA / f"results_{model}.csv")
        csv_atomic(pd.DataFrame(unit_rows), OUTA / f"unit_agreement_{model}.csv")
        X.log(OUTA / "analyze.log", f"ANALYZE {model}: {len(rows)} rows")


def csv_atomic(df: pd.DataFrame, p: Path) -> None:
    tmp = p.with_name(f"_tmp_{os.getpid()}_{p.name}")
    df.to_csv(tmp, index=False)
    os.replace(tmp, p)


def model_complete(model: str, keys, N: int) -> bool:
    us = [(k, r) for k in keys for r in ROUNDS]
    if model in FROZEN:
        return all(unit_done(OUTA / model / "units" / f"{k}__r{r}", N) for k, r in us)
    spec, _ = fn_spec(model)
    return all((OUTA / model / "fn" / f"{arm}__s{sd}" / f"{k}__r{r}.npz").exists()
               for arm in ("full", "bm10") for sd in spec["seeds"] for k, r in us)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["EMB", "FN", "ANALYZE"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--models", default="birdnet,perch2n,perch_ft_partial,perch_ft_full")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--block", type=int, default=8)
    ap.add_argument("--if-complete", action="store_true")
    ap.add_argument("--set", default="adev", choices=["adev", "heldout"])
    a = ap.parse_args()
    if a.shard < 0:                      # array job: shard = SLURM_ARRAY_TASK_ID
        a.shard = int(os.environ["SLURM_ARRAY_TASK_ID"])
    global SET, OUTA
    SET = a.set
    if SET == "heldout":
        OUTA = X.OUT / "masking_heldout"
        X.heldout_access()
    if a.stage == "EMB":
        stage_emb(a)
    elif a.stage == "FN":
        stage_fn(a)
    else:
        stage_analyze(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
