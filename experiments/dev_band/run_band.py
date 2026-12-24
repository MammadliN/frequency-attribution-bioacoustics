#!/usr/bin/env python
"""Band-use XAI check: do the frozen FNJV heads USE the >10 kHz band? A-dev only.

Stages (one encoder per job, --encoder birdnet | perch2n):
  PLAN     donor assignment (FNJV and field donors, fixed seed) and the variant list -> plan.json, donors.csv
  EMB      embed every (variant, A-dev recording); --shard i --nshards n splits the recordings (array jobs)
  SCORE    frozen U heads (+ randomised heads) on every variant -> scores/<variant>.npy [rec, head, species]
  IG       Perch only: feasibility of gradients through the SavedModel; if possible Integrated Gradients over
           band gains (one window per recording, clean and planted-cue audio)
  ANALYZE  deletion, transplant tracking, Shapley/Banzhaf(=RISE), faithfulness curves, randomisation, TCAV,
           positive-control flags -> analysis/*.csv, analysis/summary.json
  CMAP     analysis/cmap_delta.csv only, transplants of every configured donor round
The A-rep table and the AnuraSet test split are never read (only the A-dev table of load_tables).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parents[1]
for _p in (str(CODE_ROOT), str(HERE), str(CODE_ROOT / "experiments" / "dev_used")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

import band_ops as B  # noqa: E402


# --------------------------------------------------------------------------------------------------------------
# context
# --------------------------------------------------------------------------------------------------------------

class Ctx:
    def __init__(self, a: argparse.Namespace) -> None:
        from pamwsl.paths import load_paths
        from pamwsl.species import get_species_set

        self.cfg = B.expand_cfg(yaml.safe_load(open(a.config, encoding="utf-8")))
        self.ucfg = yaml.safe_load(open(CODE_ROOT / self.cfg["devu_config"], encoding="utf-8"))
        self.encoder = a.encoder
        self.enc = self.ucfg["encoders"][a.encoder]
        self.native = bool(self.enc.get("native_windows"))
        self.sr = int(self.enc["sample_rate"])
        self.dim = int(self.enc["dim"])
        self.paths = load_paths(None)
        self.sset = get_species_set(self.cfg["species_set"])
        self.species = list(self.sset.species)
        self.planted = list(self.ucfg["plant"]["planted_species"])
        self.root = Path(self.paths["runs_root"]) / self.cfg["experiment"] / self.encoder
        for d in ("logs", "emb", "scores", "analysis"):
            (self.root / d).mkdir(parents=True, exist_ok=True)
        self.u_run = Path(self.cfg["u_runs"][self.encoder])
        if self.native:
            from devu_native import use_native_validation

            use_native_validation()

    def log(self, msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] [{os.environ.get('SLURM_JOB_ID', 'local')}] {msg}"
        print(line, flush=True)
        with open(self.root / "logs" / "driver.log", "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def tables(self):
        import devu_work as work

        train, val, test_keys = work.load_tables(self.paths, self.sset, check_audio=True)
        work.assert_not_test(val["key"], test_keys)
        return train.reset_index(drop=True), val.reset_index(drop=True)

    def plant_spec(self) -> Dict[str, Any]:
        p = self.ucfg["plant"]
        return {"band_hz": list(p["band_hz"]), "ref_band_hz": list(p["ref_band_hz"]), "order": int(p["order"]),
                "seed": int(p["seed"]), "level_db": float(self.cfg["pc_level_db"])}

    def bm10_spec(self) -> Dict[str, Any]:
        return {"kind": "filt", "via_sr": int(self.ucfg["arms"]["bm10"]["via_sr"])}


def variants(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The fixed variant list (89). keep-mask bit k = Shapley band k kept (bit 4 = H)."""
    K = len(cfg["edges_hz"])
    out = []
    for recip in ("clean", "cue"):
        for m in range(2 ** K):
            out.append({"name": f"{recip}_shap_{m:02d}", "recip": recip, "op": "keep", "mask": m})
        for c in cfg["ctrl_bands_hz"]:
            out.append({"name": f"{recip}_zero_{c}", "recip": recip, "op": "zero", "band": c})
        for c in ["H"] + list(cfg["ctrl_bands_hz"]):
            out.append({"name": f"{recip}_road_{c}", "recip": recip, "op": "road", "band": c})
    out.append({"name": "clean_ttbm10", "recip": "clean", "op": "ttbm10"})
    for src, rounds in (("fnjv", cfg["fnjv_rounds"]), ("field", cfg["field_rounds"]), ("fnjvplant", cfg["fnjv_rounds"])):
        for r in range(int(rounds)):
            for op in ("tp", "tp_pr"):
                out.append({"name": f"clean_{op}_{src}_r{r}", "recip": "clean", "op": op, "band": "H", "donor": src,
                            "round": r})
    return out


# --------------------------------------------------------------------------------------------------------------
# PLAN
# --------------------------------------------------------------------------------------------------------------

def stage_plan(ctx: Ctx) -> None:
    train, val = ctx.tables()
    seed = str(ctx.cfg["donor_seed"])
    sp_list = sorted(train["label_code"].astype(str).unique())
    rows = []
    for key, site in zip(val["key"].astype(str), val["collection"].astype(str)):
        for r in range(int(ctx.cfg["fnjv_rounds"])):
            rng = np.random.default_rng(B.seed_of(seed, "fnjv", key, str(r)))
            s = sp_list[int(rng.integers(len(sp_list)))]
            cand = train[train["label_code"].astype(str) == s].reset_index(drop=True)
            d = cand.iloc[int(rng.integers(len(cand)))]
            rows.append({"key": key, "src": "fnjv", "round": r, "donor_key": str(d["key"]),
                         "donor_path": str(d["audio_path"]), "donor_species": s})
        for r in range(int(ctx.cfg["field_rounds"])):
            rng = np.random.default_rng(B.seed_of(seed, "field", key, str(r)))
            cand = val[val["collection"].astype(str) != site].reset_index(drop=True)
            d = cand.iloc[int(rng.integers(len(cand)))]
            labs = sorted({e[2] for e in d["strong_events"]})
            rows.append({"key": key, "src": "field", "round": r, "donor_key": str(d["key"]),
                         "donor_path": str(d["audio_path"]), "donor_species": " ".join(labs)})
    don = pd.DataFrame(rows)
    don.to_csv(ctx.root / "donors.csv", index=False)
    plan = {"variants": variants(ctx.cfg), "keys": list(val["key"].astype(str)), "fnjv_species": sp_list,
            "sr": ctx.sr, "encoder": ctx.encoder}
    (ctx.root / "plan.json").write_text(json.dumps(plan, indent=1), encoding="utf-8")
    ctx.log(f"PLAN: {len(plan['variants'])} variants x {len(val)} A-dev recordings; donors.csv {len(don)} rows; "
            f"FNJV donor species {len(sp_list)}")


# --------------------------------------------------------------------------------------------------------------
# EMB
# --------------------------------------------------------------------------------------------------------------

def _mono(path: str, key: str, sr: int, arm: Dict[str, Any]) -> np.ndarray:
    from devu_audio import arm_audio

    m, _ = arm_audio(Path(path), key, sr, arm)
    return m.reshape(-1).numpy().astype(np.float64)


def build_signals(task: Dict[str, Any]):
    """Yield (name, waveform float32 at the encoder sr) for the names in task['todo'], one at a time (memory:
    holding all 89 waveforms at once ran out of memory)."""
    from devu_audio import add_plant

    sr, key, cfg = int(task["sr"]), task["key"], task["cfg"]
    todo = set(task["todo"])
    vs = [v for v in task["variants"] if v["name"] in todo]
    x = _mono(task["audio_path"], key, sr, {"kind": "direct"})
    n = x.size
    f = np.fft.rfftfreq(n, 1.0 / sr)
    nyq = sr / 2.0
    W = B.partition_weights(f, cfg["edges_hz"], nyq)
    wb = {"H": W[-1]}
    for c, (lo, hi) in cfg["ctrl_bands_hz"].items():
        wb[c] = B.band_weight(f, float(lo), float(hi), nyq)
    X = {"clean": np.fft.rfft(x)}
    if any(v["recip"] == "cue" for v in vs):
        xc, _ = add_plant(x, sr, key, task["plant"])
        X["cue"] = np.fft.rfft(xc)
    donors = {}
    for d in task["donors"]:
        tag = f"{d['src']}_r{d['round']}"
        r = int(d["round"])
        if any(v.get("donor") == d["src"] and v.get("round") == r for v in vs):
            donors[tag] = _mono(d["donor_path"], d["donor_key"], sr, {"kind": "direct"})
        if d["src"] == "fnjv" and any(v.get("donor") == "fnjvplant" and v.get("round") == r for v in vs):
            base = task["bm10"]
            arm = ({"kind": "plant", "base": base, "plant": task["plant_donor"]} if d["donor_species"] in task["planted"]
                   else base)
            donors[f"fnjvplant_r{d['round']}"] = _mono(d["donor_path"], d["donor_key"], sr, arm)
    D, G = {}, {}
    pref = B.ref_power(X["clean"], f)
    for tag, dd in donors.items():
        Dd = np.fft.rfft(B.fit_length(dd, n))
        D[tag] = Dd
        G[tag] = float(np.sqrt(pref / max(B.ref_power(Dd, f), 1e-30)))
    for v in vs:
        name = v["name"]
        Xr = X[v["recip"]]
        if v["op"] == "keep":
            w = sum(W[k] for k in range(W.shape[0]) if v["mask"] >> k & 1) if v["mask"] else np.zeros_like(f)
            Y = Xr * w
        elif v["op"] in ("zero", "road"):
            Y = B.apply_op(Xr, wb[v["band"]], v["op"], seed=B.seed_of("road", name, key))
        elif v["op"] == "ttbm10":
            yield name, _mono(task["audio_path"], key, sr, task["bm10"]).astype(np.float32)
            continue
        else:
            tag = f"{v['donor']}_r{v['round']}"
            Y = B.apply_op(Xr, wb["H"], v["op"], seed=B.seed_of("tppr", name, key), D=D[tag], gain=G[tag])
        y = np.fft.irfft(Y, n=n).astype(np.float32)
        del Y
        yield name, y


def emb_task(task: Dict[str, Any]) -> Dict[str, Any]:
    import torch

    import pamwsl.birdnet as bn
    from pamwsl.audio import birdnet_batch

    t0 = time.perf_counter()
    emb = bn._WORKER_EMBEDDER
    if emb is None:
        raise RuntimeError("worker not initialised")
    count = 0
    for name, y in build_signals(task):
        count += 1
        out = Path(task["out_root"]) / name / f"{task['key']}.npz"
        if task["native"]:
            from devu_native import perch_native, validate_native

            e, s, n, _ = perch_native(emb, torch.from_numpy(y).reshape(1, -1), int(task["sr"]))
            check = validate_native
        else:
            batch, s, n = birdnet_batch(torch.from_numpy(y).reshape(1, -1), int(task["sr"]))
            e = emb.embed(batch)
            check = bn.validate_segments
        e = np.asarray(e, np.float32)
        check(e, s, n, dim=emb.dim, where=str(out))
        bn.save_npz(out, e, s, n)
    return {"key": task["key"], "n": count, "seconds": time.perf_counter() - t0}


def stage_emb(ctx: Ctx, shard: int, nshards: int) -> None:
    from pamwsl.birdnet import init_extract_worker
    from pamwsl.units import run_pool

    plan = json.loads((ctx.root / "plan.json").read_text())
    don = pd.read_csv(ctx.root / "donors.csv", keep_default_na=False)
    _, val = ctx.tables()
    vlist = plan["variants"]
    paths = dict(zip(val["key"].astype(str), val["audio_path"].astype(str)))
    keys = [k for i, k in enumerate(plan["keys"]) if i % nshards == shard]
    out_root = ctx.root / "emb"
    pd_ = ctx.plant_spec()
    tasks = []
    for k in keys:
        todo = [v["name"] for v in vlist if not (out_root / v["name"] / f"{k}.npz").exists()]
        if not todo:
            continue
        tasks.append({"key": k, "audio_path": paths[k], "sr": ctx.sr, "cfg": ctx.cfg, "variants": vlist, "todo": todo,
                      "plant": pd_, "plant_donor": pd_, "bm10": ctx.bm10_spec(), "planted": ctx.planted,
                      "donors": don[don["key"] == k].to_dict("records"), "out_root": str(out_root),
                      "native": ctx.native})
    e = ctx.enc
    if e.get("perch"):
        initargs = (str(ctx.paths[e["model_key"]]), e.get("model_sha256"), 1, None, "perch2", int(e["microbatch"]))
    else:
        initargs = (str(ctx.paths[e["model_key"]]), e["model_sha256"], int(e["num_threads"]), e["max_batch"])
    workers = int(os.environ.get("REFB_WORKERS", e["extract_workers"]))
    ctx.log(f"EMB shard {shard}/{nshards}: {len(keys)} recordings, {len(tasks)} with work, workers {workers}")
    t0 = time.perf_counter()
    outcomes = run_pool(emb_task, tasks, workers=workers, initializer=init_extract_worker, initargs=initargs,
                        log=ctx.log)
    bad = [o for o in outcomes if not o.ok]
    for o in bad:
        ctx.log(f"EMB: {tasks[o.index]['key']} FAILED: {o.error}")
    ctx.log(f"EMB shard {shard}: {len(outcomes)} outcomes, {len(bad)} failed, in {time.perf_counter() - t0:.0f}s")
    missing = [(v["name"], k) for k in keys for v in vlist if not (out_root / v["name"] / f"{k}.npz").exists()]
    if missing or bad:
        raise RuntimeError(f"EMB shard {shard}: {len(missing)} files missing, e.g. {missing[:3]}; {len(bad)} failed tasks")


# --------------------------------------------------------------------------------------------------------------
# SCORE
# --------------------------------------------------------------------------------------------------------------

def head_list(ctx: Ctx) -> List[Dict[str, Any]]:
    import torch

    heads = []
    hdir = ctx.u_run / "heads"
    for arm in ctx.cfg["arms"]:
        for loss in ctx.cfg["losses"]:
            for sd in ctx.cfg["seeds"]:
                for ck in ctx.cfg["checkpoints"]:
                    p = hdir / f"{arm}__{loss}__s{sd}" / f"{ck}.pt"
                    st = torch.load(p, map_location="cpu", weights_only=True)
                    heads.append({"arm": arm, "loss": loss, "seed": int(sd), "ck": ck, "path": str(p),
                                  "W": st["linear.weight"].numpy().astype(np.float64),
                                  "b": st["linear.bias"].numpy().astype(np.float64)})
    for arm in ctx.cfg["random_heads_from"]:
        for sd in ctx.cfg["seeds"]:
            src = [h for h in heads if h["arm"] == arm and h["loss"] == "bce" and h["ck"] == "best_micro"
                   and h["seed"] == sd][0]
            rng = np.random.default_rng(B.seed_of("randhead", arm, str(sd)))
            R = rng.standard_normal(src["W"].shape)
            R *= np.linalg.norm(src["W"], axis=1, keepdims=True) / np.linalg.norm(R, axis=1, keepdims=True)
            heads.append({"arm": f"rand_{arm}", "loss": "bce", "seed": int(sd), "ck": "best_micro", "path": "random",
                          "W": R, "b": src["b"].copy()})
    return heads


def bag_logits(E: np.ndarray, Wall: np.ndarray, ball: np.ndarray, H: int, C: int) -> np.ndarray:
    """lin-pooling bag logits of H heads x C classes for one bag E [n, dim] -> [H, C] (= pamwsl LinearMIL)."""
    L = E.astype(np.float64) @ Wall.T + ball
    p = 1.0 / (1.0 + np.exp(-L))
    bp = (p * p).sum(0) / (p.sum(0) + 1e-8)
    bp = np.clip(bp, 1e-6, 1 - 1e-6)
    return np.log(bp / (1 - bp)).reshape(H, C)


def guard_stale_scores(sdir: Path, meta: List[Dict[str, Any]], log) -> None:
    """SCORE reuses score files that exist. If scores/heads.json lists other heads (e.g. a run with
    a different seed set), the folder is moved aside (never deleted), so seeds cannot mix."""
    hj = sdir / "heads.json"
    if hj.exists() and json.loads(hj.read_text(encoding="utf-8")) != json.loads(json.dumps(meta)):
        dst = sdir.with_name(f"{sdir.name}_superseded_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}")
        os.replace(sdir, dst)
        log(f"SCORE: heads differ from {hj}; old scores moved to {dst}")
    sdir.mkdir(parents=True, exist_ok=True)


def stage_score(ctx: Ctx) -> None:
    import pamwsl.birdnet as bn

    plan = json.loads((ctx.root / "plan.json").read_text())
    keys = plan["keys"]
    heads = head_list(ctx)
    H, C = len(heads), len(ctx.species)
    Wall = np.concatenate([h["W"] for h in heads], 0)
    ball = np.concatenate([h["b"] for h in heads], 0)
    meta = [{k: v for k, v in h.items() if k not in ("W", "b")} for h in heads]
    guard_stale_scores(ctx.root / "scores", meta, ctx.log)              # the audit
    (ctx.root / "scores" / "heads.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    t0 = time.perf_counter()
    for v in plan["variants"]:
        out = ctx.root / "scores" / f"{v['name']}.npy"
        if out.exists():
            continue
        S = np.empty((len(keys), H, C), np.float32)
        for i, k in enumerate(keys):
            e, _, _ = bn.load_npz(ctx.root / "emb" / v["name"] / f"{k}.npz")
            S[i] = bag_logits(e, Wall, ball, H, C)
        np.save(out.with_suffix(".tmp.npy"), S)
        os.replace(out.with_suffix(".tmp.npy"), out)
    ctx.log(f"SCORE: {len(plan['variants'])} variants x {len(keys)} recordings x {H} heads in "
            f"{time.perf_counter() - t0:.0f}s")
    # parity: recomputed clean original vs the U run's stored A-dev outputs
    S = np.load(ctx.root / "scores" / "clean_shap_31.npy")
    worst, n = 0.0, 0
    for j, h in enumerate(meta):
        if h["path"] == "random":
            continue
        z = np.load(Path(h["path"]).parent / "val_outputs.npz")
        idx = {str(k): i for i, k in enumerate(z["keys"])}
        ref = z[f"{h['ck']}__clean__bag"][[idx[k] for k in keys]]
        worst = max(worst, float(np.max(np.abs(ref - S[:, j]))))
        n += 1
    par = {"max_abs_logit_diff_vs_U_val_outputs": worst, "n_heads": n}
    # embedding parity vs the existing A-dev caches (clean original; planted cue vs val_plant_m20)
    def cache_dirs(name):
        return [Path(ctx.paths["data_root"]) / "cache" / ctx.ucfg["cache_folder"] / "full" / ctx.encoder / name]
    for var, cname in (("clean_shap_31", "full"), ("cue_shap_31", "val_plant_m20")):
        diffs = []
        for k in keys[:40]:
            f = [d / bn.npz_name(k) for d in cache_dirs(cname) if (d / bn.npz_name(k)).exists()]
            if not f:
                continue
            a, _, _ = bn.load_npz(f[0])
            b, _, _ = bn.load_npz(ctx.root / "emb" / var / f"{k}.npz")
            diffs.append(float(np.max(np.abs(a - b))) if a.shape == b.shape else float("inf"))
        par[f"emb_{var}_vs_cache_{cname}_max_abs"] = max(diffs) if diffs else None
        par[f"emb_{var}_vs_cache_{cname}_n"] = len(diffs)
    (ctx.root / "scores" / "parity.json").write_text(json.dumps(par, indent=1), encoding="utf-8")
    ctx.log(f"SCORE parity: {par}")


# --------------------------------------------------------------------------------------------------------------
# IG (Perch only)
# --------------------------------------------------------------------------------------------------------------

def stage_ig(ctx: Ctx) -> None:
    if not ctx.enc.get("perch"):
        (ctx.root / "analysis" / "ig_feasibility.json").write_text(json.dumps(
            {"feasible": False, "reason": "BirdNET is a TFLite model here; no gradients"}, indent=1))
        ctx.log("IG: BirdNET TFLite -> not feasible (written)")
        return
    import tensorflow as tf
    from devu_audio import add_plant
    from pamwsl.perch import PerchEmbedder, native_perch_batch

    pe = PerchEmbedder(Path(ctx.paths[ctx.enc["model_key"]]), expected_sha256=ctx.enc.get("model_sha256"))
    sig = pe._model.signatures["serving_default"]
    key_in = list(sig.structured_input_signature[1])[0]
    feas: Dict[str, Any] = {}
    try:
        xv = tf.Variable(np.zeros((1, 160000), np.float32) + 1e-3)
        with tf.GradientTape() as tape:
            e = sig(**{key_in: xv})["embedding"]
            loss = tf.reduce_sum(e)
        g = tape.gradient(loss, xv)
        feas = {"feasible": g is not None, "grad_norm": None if g is None else float(tf.norm(g).numpy())}
    except Exception as ex:          # noqa: BLE001
        feas = {"feasible": False, "reason": f"{type(ex).__name__}: {str(ex)[:500]}"}
    (ctx.root / "analysis" / "ig_feasibility.json").write_text(json.dumps(feas, indent=1))
    ctx.log(f"IG feasibility: {feas}")
    if not feas.get("feasible"):
        return
    plan = json.loads((ctx.root / "plan.json").read_text())
    heads = head_list(ctx)
    targ = []      # seed-averaged bce/best_micro heads of full and plant_m20 (single-window bag logit is linear)
    for arm in ("full", ctx.cfg["pc_heads"]):
        hs = [h for h in heads if h["arm"] == arm and h["loss"] == "bce" and h["ck"] == "best_micro"]
        targ.append((arm, np.mean([h["W"] for h in hs], 0), np.mean([h["b"] for h in hs], 0)))
    U = np.concatenate([t[1] for t in targ], 0).astype(np.float32)          # [T, dim]
    bvec = np.concatenate([t[2] for t in targ], 0)
    T = U.shape[0]
    _, val = ctx.tables()
    paths = dict(zip(val["key"].astype(str), val["audio_path"].astype(str)))
    M = int(ctx.cfg["ig"]["steps"])
    out = {"keys": [], "recip": [], "ig": [], "z1": [], "z0": [], "arms": [t[0] for t in targ]}
    edges = ctx.cfg["edges_hz"]
    t0 = time.perf_counter()
    Ut = tf.constant(U)
    for k in plan["keys"]:
        x = _mono(paths[k], k, ctx.sr, {"kind": "direct"})
        widx = None
        for recip in ("clean", "cue"):
            y = x if recip == "clean" else add_plant(x, ctx.sr, k, ctx.plant_spec())[0]
            batch, _, _, _ = native_perch_batch(y.astype(np.float32), ctx.sr, short_rule="tile")
            if widx is None:          # same window (same grid) for clean and planted-cue audio
                widx = int(np.random.default_rng(B.seed_of("igwin", k)).integers(len(batch)))
            w = batch[widx]
            f = np.fft.rfftfreq(w.size, 1.0 / ctx.sr)
            Wp = B.partition_weights(f, edges, ctx.sr / 2.0)
            Xw = np.fft.rfft(w.astype(np.float64))
            bands = np.stack([np.fft.irfft(Xw * Wp[j], n=w.size) for j in range(Wp.shape[0])]).astype(np.float32)
            Kb = bands.shape[0]
            grads = np.zeros((T, Kb))
            bt = tf.constant(bands)
            for m in range(M):
                a = tf.Variable(np.full((T, Kb), (m + 0.5) / M, np.float32))
                with tf.GradientTape() as tape:
                    xin = tf.matmul(a, bt)                                   # [T, samples]
                    e = sig(**{key_in: xin})["embedding"]                    # [T, dim]
                    zsum = tf.reduce_sum(e * Ut)                             # target t uses copy t
                grads += tape.gradient(zsum, a).numpy() / M
            ig = grads * 1.0                                                  # (alpha - 0) * mean grad
            e1 = np.asarray(sig(**{key_in: tf.constant(bands.sum(0, keepdims=True))})["embedding"])[0]
            e0 = np.asarray(sig(**{key_in: tf.zeros((1, w.size))})["embedding"])[0]
            out["keys"].append(k)
            out["recip"].append(recip)
            out["ig"].append(ig.astype(np.float32))
            out["z1"].append((U @ e1 + bvec).astype(np.float32))
            out["z0"].append((U @ e0 + bvec).astype(np.float32))
    np.savez_compressed(ctx.root / "analysis" / "ig.npz", keys=np.array(out["keys"]), recip=np.array(out["recip"]),
                        ig=np.stack(out["ig"]), z1=np.stack(out["z1"]), z0=np.stack(out["z0"]),
                        arms=np.array(out["arms"]))
    ctx.log(f"IG: {len(out['keys'])} windows in {time.perf_counter() - t0:.0f}s")


# --------------------------------------------------------------------------------------------------------------
# ANALYZE
# --------------------------------------------------------------------------------------------------------------

def stage_analyze(ctx: Ctx) -> None:
    import analysis as A

    A.run(ctx)


def stage_cmap(ctx: Ctx) -> None:
    """cmap_delta.csv only, with the transplants of every configured round (analysis.run_cmap)."""
    import analysis as A

    A.run_cmap(ctx)


STAGES = ["PLAN", "EMB", "SCORE", "IG", "ANALYZE", "CMAP"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder", required=True, choices=["birdnet", "perch2n"])
    ap.add_argument("--stages", required=True)
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    ap.add_argument("--shard", type=int, default=None)
    ap.add_argument("--nshards", type=int, default=1)
    a = ap.parse_args(argv)
    if a.shard is None:
        a.shard = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
    ctx = Ctx(a)
    for s in [x.strip().upper() for x in a.stages.split(",") if x.strip()]:
        t0 = time.perf_counter()
        ctx.log(f"=== {s} ({ctx.encoder}) ===")
        try:
            if s == "PLAN":
                stage_plan(ctx)
            elif s == "EMB":
                stage_emb(ctx, a.shard, a.nshards)
            elif s == "SCORE":
                stage_score(ctx)
            elif s == "IG":
                stage_ig(ctx)
            elif s == "ANALYZE":
                stage_analyze(ctx)
            elif s == "CMAP":
                stage_cmap(ctx)
            else:
                raise SystemExit(f"unknown stage {s}")
        except Exception:
            ctx.log(f"{s} FAILED:\n{traceback.format_exc()}")
            return 1
        ctx.log(f"=== {s} finished in {time.perf_counter() - t0:.0f}s ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
