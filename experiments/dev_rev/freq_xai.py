#!/usr/bin/env python
"""Frequency-domain XAI of the >10 kHz band (A-dev only).

Methods (config_freqxai.yaml):
  FreqRISE-style random band masking [Brusch25] over 32 soft bands (500 Hz to 15.5 kHz + 15.5 kHz - Nyquist),
    N = 500 Bernoulli(0.5) masks (antithetic), 100 A-dev recordings, clean and + planted cue;
  band-gain Integrated Gradients and gradient x input (baselines: silence, phase-randomised H) for differentiable
    models (frozen Perch through the dev_band Flax trunk; ft_common score_fn models with torch / JAX gradients);
  spectrogram-space IG / gradient x input and our own LRP-epsilon when a score_fn exposes `spec_split` (CNN).
Every method is read on the plant_m20 heads / models first (positive control); only passing methods are read for
full - bm10 (paired, bootstrap over recordings).

Models (--model): birdnet | perch2n (frozen encoder + stored U1 heads) | a key of `fn_models` in the config
(score_fn from experiments/dev_rev/ft_common.load_model).

Stages:
  PRE      tables, A-rep / test guards, the 100-recording subset, truth, band layout, masks, heads (frozen)
  EMB      frozen only: embed every masked signal (BirdNET CPU pool; Perch one GPU process) and score the U1
           heads in the worker -> emb/<cond>/<key>/{ref,chunk_XX}.npz      (--shard i --nshards n)
  SCORE    frozen only: merge the chunks -> scores/<cond>.npz, parity of the unmasked signal (U1, dev_band)
  FN_RISE  score_fn models: masked logits per checkpoint -> fn_scores/<arm>__s<seed>/<cond>/<key>.npz (sharded)
  GRAD     gradient methods (perch2n: Flax trunk, env anat_jax; fn models: score_fn backend) -> grad*/ (sharded)
  ANALYZE  band importance, positive-control flags, full - bm10 -> analysis/*.csv, summary.json
Outputs <runs_root>/dev_rev/freq_xai/<model>[_<tag>]/. Exit codes: 0 ok, 75 stop requested (USR1/TERM; requeue,
finished units are kept), 2 config / data failure, 1 task failures.

  python experiments/dev_rev/freq_xai.py --model birdnet --stages PRE
  python experiments/dev_rev/freq_xai.py --model birdnet --stages EMB --shard 0 --nshards 4
  python experiments/dev_rev/freq_xai.py --model birdnet --stages SCORE,ANALYZE
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parents[1]
for _p in (str(CODE_ROOT), str(CODE_ROOT / "experiments" / "dev_used"), str(CODE_ROOT / "experiments" / "dev_band"),
           str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

import band_ops as B  # noqa: E402  (dev_band, imported unchanged)
import freq_xai_lib as F  # noqa: E402

FROZEN = ("birdnet", "perch2n")
STAGES_FROZEN = ["PRE", "EMB", "SCORE", "GRAD", "ANALYZE"]
STAGES_FN = ["PRE", "FN_RISE", "GRAD", "ANALYZE"]


class Failure(RuntimeError):
    """Hard failure: stop without requeue (exit 2)."""


def load_yaml(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        from rev_lib import expand_cfg

        return expand_cfg(yaml.safe_load(fh))


def atomic_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"_tmp_{os.getpid()}_{path.name}")
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
    os.replace(tmp, path)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"_tmp_{os.getpid()}_{path.name}")
    tmp.write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")
    os.replace(tmp, path)


def sha_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------------------------------------------
# context
# --------------------------------------------------------------------------------------------------------------

class Ctx:
    def __init__(self, args: argparse.Namespace) -> None:
        from pamwsl.paths import load_paths
        from pamwsl.species import get_species_set
        from pamwsl.units import job_id, restart_count

        self.args = args
        self.cfg_path = Path(args.config)
        self.cfg = load_yaml(self.cfg_path)
        self.ucfg = load_yaml(CODE_ROOT / self.cfg["devu_config"])
        self.model = args.model
        if self.model in FROZEN:
            self.kind = "frozen"
            self.enc = self.ucfg["encoders"][self.model]
            self.sr = int(self.enc["sample_rate"])
            self.native = bool(self.enc.get("native_windows"))
        elif self.model in (self.cfg.get("fn_models") or {}):
            self.kind = "fn"
            self.spec = self.cfg["fn_models"][self.model]
            self.sr = int(self.spec["sr"])
            self.native = False
        else:
            raise Failure(f"unknown model {self.model}")
        self.paths = load_paths(args.profile)
        self.profile = self.paths.profile
        self.sset = get_species_set(self.cfg["species_set"])
        self.species = list(self.sset.species)
        self.C = len(self.species)
        self.planted = list(self.ucfg["plant"]["planted_species"])
        tag = self.model + (f"_{args.tag}" if args.tag else "")
        self.root = Path(self.paths["runs_root"]) / self.cfg["experiment"] / self.cfg["out_dir"] / tag
        (self.root / "logs").mkdir(parents=True, exist_ok=True)
        self.job, self.restart = job_id(), restart_count()
        self.failures: List[str] = []
        self._tables = None
        # band layout (fixed in the config; checked here for every model)
        bc = self.cfg["bands"]
        if float(bc["ramp_hz"]) != float(B.RAMP_HZ):
            raise Failure(f"config ramp {bc['ramp_hz']} != band_ops.RAMP_HZ {B.RAMP_HZ}")
        self.nyq = self.sr / 2.0
        self.edges = F.make_edges(self.nyq, float(bc["width_hz"]), float(bc["common_top_hz"]))
        lay = F.check_layout(self.edges, self.nyq, bc["must_edges_hz"], B.RAMP_HZ, int(bc["K"]))
        self.K = lay["K"]
        self.bands_hz = lay["bands_hz"]
        self.groups = F.index_sets(self.bands_hz, self.cfg["groups_hz"])
        if self.groups["H"] != lay["H"]:
            raise Failure("H group differs from the bands with lower edge >= 10 kHz")
        if self.native:
            from devu_native import use_native_validation

            use_native_validation()

    def log(self, msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] [{self.job} r{self.restart}] {msg}"
        print(line, flush=True)
        with open(self.root / "logs" / "driver.log", "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    # ---------------- tables and guards ----------------
    def tables(self):
        """(FNJV train, A-dev, test keys, A-rep keys); A-rep / test: keys only, from the label CSV."""
        if self._tables is None:
            import devu_work as work

            train, val, test_keys = work.load_tables(self.paths, self.sset, check_audio=True)
            from rev_lib import heldout_guard_keys

            arep_keys = heldout_guard_keys(test_keys)       # held-out key list of audit.splits (load_arep_table refuses test-run data)
            if len(arep_keys) != int(self.cfg["arep_expected_n"]):
                raise Failure(f"A-rep has {len(arep_keys)} keys, the config says {self.cfg['arep_expected_n']}")
            work.assert_not_test(val["key"], test_keys)
            F.assert_disjoint(val["key"], arep_keys, "A-dev vs A-rep")
            self._tables = (train.reset_index(drop=True), val.reset_index(drop=True), test_keys, arep_keys)
        return self._tables

    def guard(self, keys, what: str) -> None:
        import devu_work as work

        _, _, test_keys, arep_keys = self.tables()
        work.assert_not_test(keys, test_keys)
        F.assert_disjoint(keys, arep_keys, f"{what} vs A-rep")

    def plant_spec(self) -> Dict[str, Any]:
        p = self.ucfg["plant"]
        return {"band_hz": list(p["band_hz"]), "ref_band_hz": list(p["ref_band_hz"]), "order": int(p["order"]),
                "seed": int(p["seed"]), "level_db": float(self.cfg["pc_level_db"])}

    def u_run(self) -> Path:
        p = ((self.cfg["frozen"]["u_runs"].get(self.profile) or {}).get(self.model))
        if not p:
            raise Failure(f"no U1 run for {self.model} on profile {self.profile} (config frozen.u_runs)")
        return Path(p)

    def pre(self) -> Dict[str, Any]:
        p = self.root / "pre.json"
        if not p.exists():
            raise Failure("run PRE first")
        pre = json.loads(p.read_text(encoding="utf-8"))
        if pre["config_sha256"] != self.cfg_sha():
            raise Failure("config changed since PRE (use a new --tag)")
        return pre

    def cfg_sha(self) -> str:
        return sha_text(json.dumps(self.cfg, sort_keys=True, default=str))

    def shard_keys(self, keys: List[str]) -> List[str]:
        a = self.args
        return [k for i, k in enumerate(keys) if i % a.nshards == a.shard]


def truth_matrix(val: pd.DataFrame, species: List[str]) -> np.ndarray:
    Y = np.zeros((len(val), len(species)), bool)
    for i, ev in enumerate(val["strong_events"]):
        labs = {e[2] for e in ev}
        for c, s in enumerate(species):
            Y[i, c] = s in labs
    return Y


# --------------------------------------------------------------------------------------------------------------
# PRE
# --------------------------------------------------------------------------------------------------------------

def frozen_heads(ctx: Ctx) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    import torch

    fz = ctx.cfg["frozen"]
    hdir = ctx.u_run() / "heads"
    Ws, bs, meta = [], [], []
    for arm in fz["arms"]:
        for loss in fz["losses"]:
            for sd in fz["seeds"]:
                for ck in fz["checkpoints"]:
                    p = hdir / f"{arm}__{loss}__s{sd}" / f"{ck}.pt"
                    st = torch.load(p, map_location="cpu", weights_only=True)
                    Ws.append(st["linear.weight"].numpy().astype(np.float64))
                    bs.append(st["linear.bias"].numpy().astype(np.float64))
                    meta.append({"arm": arm, "loss": loss, "seed": int(sd), "ck": ck, "path": str(p)})
    W = np.stack(Ws)             # [H, C, D]
    if W.shape[1] != ctx.C or W.shape[2] != int(ctx.enc["dim"]):
        raise Failure(f"head shape {W.shape}")
    return W.reshape(-1, W.shape[2]), np.concatenate(bs), meta


def stage_pre(ctx: Ctx) -> None:
    train, val, test_keys, arep_keys = ctx.tables()
    keys = F.pick_subset(val["key"].astype(str), int(ctx.cfg["n_recordings"]), int(ctx.cfg["subset_seed"]))
    if ctx.args.limit:
        keys = keys[: int(ctx.args.limit)]
    ctx.guard(keys, "subset")
    vi = {k: i for i, k in enumerate(val["key"].astype(str))}
    sub = val.iloc[[vi[k] for k in keys]].reset_index(drop=True)
    Y_all = truth_matrix(val, ctx.species)
    keep = Y_all.sum(0) >= int(ctx.cfg["min_pos"])
    Y = Y_all[[vi[k] for k in keys]]
    rc = ctx.cfg["rise"]
    if int(rc["n_masks"]) < 2 * (ctx.K + 1):
        raise Failure(f"rise.n_masks {rc['n_masks']} < 2 (K + 1): the OLS read-out would be singular")
    M, pair = F.recording_masks(keys, int(rc["n_masks"]), ctx.K, float(rc["p"]), int(rc["mask_seed"]),
                                bool(rc["antithetic"]))
    pre = {"model": ctx.model, "kind": ctx.kind, "profile": ctx.profile, "sr": ctx.sr, "keys": keys,
           "n_adev": int(len(val)), "n_arep_keys_guarded": len(arep_keys), "n_test_keys_guarded": len(test_keys),
           "edges_hz": ctx.edges.tolist(), "bands_hz": ctx.bands_hz, "groups": ctx.groups, "K": ctx.K,
           "species": ctx.species, "planted": ctx.planted, "kept": [s for s, k in zip(ctx.species, keep) if k],
           "masks_sha256": hashlib.sha256(M.tobytes()).hexdigest(), "config_sha256": ctx.cfg_sha(),
           "subset_sha256": sha_text("\n".join(keys)), "limit": ctx.args.limit, "job": ctx.job}
    old = ctx.root / "pre.json"
    if old.exists():
        o = json.loads(old.read_text(encoding="utf-8"))
        for k in ("keys", "masks_sha256", "config_sha256", "edges_hz"):
            if o.get(k) != pre[k]:
                raise Failure(f"PRE: {k} differs from the existing pre.json (new --tag needed)")
    atomic_npz(ctx.root / "masks.npz", masks=M, pair=pair)
    atomic_npz(ctx.root / "truth.npz", keys=np.array(keys), Y=Y, keep=keep,
               planted=np.array([s in ctx.planted for s in ctx.species]))
    cols = [c for c in ("key", "audio_path", "collection") if c in sub.columns]
    sub[cols].assign(labels=[" ".join(s for s, y in zip(ctx.species, row) if y) for row in Y]).to_csv(
        ctx.root / "subset.csv", index=False)
    if ctx.kind == "frozen":
        Wall, ball, meta = frozen_heads(ctx)
        atomic_npz(ctx.root / "heads.npz", W=Wall, b=ball)
        write_json(ctx.root / "heads.json", meta)
        tr = ctx.u_run() / "eval" / "val_truth.npz"
        if tr.exists():
            z = np.load(tr)
            idx = {str(k): i for i, k in enumerate(z["keys"])}
            Yu = z["Y_bag"].astype(bool)[[idx[k] for k in keys]]
            pre["truth_equals_u1_val_truth"] = bool(np.array_equal(Yu, Y))
            if not pre["truth_equals_u1_val_truth"]:
                raise Failure("A-dev truth from the table differs from U1 val_truth.npz")
        pre["n_heads"] = len(meta)
    write_json(old, pre)
    ctx.log(f"PRE: {len(keys)} A-dev recordings (subset sha {pre['subset_sha256'][:12]}), K={ctx.K}, "
            f"H bands {ctx.groups['H'][0]}..{ctx.groups['H'][-1]}, masks {M.shape} sha {pre['masks_sha256'][:12]}, "
            f"kept species {len(pre['kept'])}; A-rep {len(arep_keys)} / test {len(test_keys)} keys guarded")


# --------------------------------------------------------------------------------------------------------------
# signals
# --------------------------------------------------------------------------------------------------------------

def load_signal(audio_path: str, key: str, sr: int, cond: str, plant: Dict[str, Any]) -> np.ndarray:
    """A-dev recording at sr (dev_band run_band._mono, 'direct'), + planted cue for cond 'cue' (= dev_band)."""
    from devu_audio import add_plant
    from run_band import _mono

    x = _mono(audio_path, key, sr, {"kind": "direct"})
    if cond == "cue":
        x, _ = add_plant(x, sr, key, plant)
    elif cond != "clean":
        raise ValueError(cond)
    return np.asarray(x, np.float64)


# --------------------------------------------------------------------------------------------------------------
# EMB (frozen encoders; worker side)
# --------------------------------------------------------------------------------------------------------------

_HEADS: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}


def _heads_cached(path: str) -> Tuple[np.ndarray, np.ndarray]:
    if path not in _HEADS:
        z = np.load(path)
        _HEADS[path] = (z["W"].astype(np.float64), z["b"].astype(np.float64))
    return _HEADS[path]


def emb_unit(task: Dict[str, Any]) -> Dict[str, Any]:
    """One (recording, condition): the unmasked reference and every mask chunk, each written atomically."""
    import torch

    import pamwsl.birdnet as bn

    t0 = time.perf_counter()
    emb = bn._WORKER_EMBEDDER
    if emb is None:
        raise RuntimeError("worker not initialised")
    sr, key = int(task["sr"]), task["key"]
    out = Path(task["out_dir"])
    x = load_signal(task["audio_path"], key, sr, task["cond"], task["plant"])
    mk = F.Masker(x, sr, task["edges"])
    Wall, ball = _heads_cached(task["heads"])
    M = np.load(task["masks"])["masks"][int(task["mask_row"])]

    def embed(y: np.ndarray):
        t = torch.from_numpy(np.ascontiguousarray(y, np.float32)).reshape(1, -1)
        if task["native"]:
            from devu_native import perch_native, validate_native

            e, s, nd, _ = perch_native(emb, t, sr)
            validate_native(np.asarray(e, np.float32), s, nd, dim=emb.dim, where=key)
        else:
            from pamwsl.audio import birdnet_batch

            batch, s, nd = birdnet_batch(t, sr)
            e = emb.embed(batch)
            bn.validate_segments(np.asarray(e, np.float32), s, nd, dim=emb.dim, where=key)
        return np.asarray(e, np.float32), np.asarray(s), np.asarray(nd)

    ref_p = out / "ref.npz"
    if ref_p.exists():
        widx = int(np.load(ref_p)["widx"])
    else:
        e, s, nd = embed(mk.apply(np.ones(mk.bg.K)))
        widx = F.window_index(key, e.shape[0])
        atomic_npz(ref_p, emb=e, starts=s, ends=nd, widx=widx,
                   bag=F.heads_bag_logits(e, Wall, ball).astype(np.float32),
                   win=F.heads_bag_logits(e[widx:widx + 1], Wall, ball).astype(np.float32))
    done = 0
    ch = int(task["chunk"])
    for c0 in range(0, M.shape[0], ch):
        p = out / f"chunk_{c0 // ch:02d}.npz"
        if p.exists():
            continue
        bags, wins, embs = [], [], []
        for m in M[c0:c0 + ch]:
            e, _, _ = embed(mk.apply(m))
            bags.append(F.heads_bag_logits(e, Wall, ball))
            wins.append(F.heads_bag_logits(e[widx:widx + 1], Wall, ball))
            if task["keep_emb"]:
                embs.append(e.astype(np.float16))
        arrays = {"bag": np.stack(bags).astype(np.float32), "win": np.stack(wins).astype(np.float32),
                  "first_mask": c0}
        if task["keep_emb"]:
            arrays["emb_f16"] = np.stack(embs)
        atomic_npz(p, **arrays)
        done += 1
    return {"key": key, "cond": task["cond"], "chunks": done, "seconds": time.perf_counter() - t0}


def unit_dir(ctx: Ctx, cond: str, key: str) -> Path:
    return ctx.root / "emb" / cond / key


def unit_complete(ctx: Ctx, cond: str, key: str, n_chunks: int) -> bool:
    d = unit_dir(ctx, cond, key)
    return (d / "ref.npz").exists() and all((d / f"chunk_{c:02d}.npz").exists() for c in range(n_chunks))


def stage_emb(ctx: Ctx) -> None:
    from pamwsl.birdnet import init_extract_worker
    from pamwsl.units import run_pool

    if ctx.kind != "frozen":
        raise Failure("EMB is for the frozen encoders")
    pre = ctx.pre()
    _, val, _, _ = ctx.tables()
    keys = ctx.shard_keys(pre["keys"])
    ctx.guard(keys, "EMB")
    paths = dict(zip(val["key"].astype(str), val["audio_path"].astype(str)))
    rc = ctx.cfg["rise"]
    n_chunks = -(-int(rc["n_masks"]) // int(rc["chunk"]))
    keep = ctx.cfg["frozen"]["keep_embeddings"].get(ctx.model)
    row = {k: i for i, k in enumerate(pre["keys"])}
    tasks = []
    for k in keys:
        for cond in ctx.cfg["conditions"]:
            if unit_complete(ctx, cond, k, n_chunks):
                continue
            tasks.append({"key": k, "cond": cond, "mask_row": row[k], "audio_path": paths[k], "sr": ctx.sr, "edges": ctx.edges.tolist(),
                          "plant": ctx.plant_spec(), "heads": str(ctx.root / "heads.npz"),
                          "masks": str(ctx.root / "masks.npz"), "chunk": int(rc["chunk"]),
                          "out_dir": str(unit_dir(ctx, cond, k)), "native": ctx.native,
                          "keep_emb": keep == "float16"})
    e = ctx.enc
    if e.get("perch"):
        initargs = (str(ctx.paths[e["model_key"]]), e.get("model_sha256"), 1, None, "perch2", int(e["microbatch"]))
    else:
        initargs = (str(ctx.paths[e["model_key"]]), e["model_sha256"], int(e["num_threads"]), e["max_batch"])
    workers = int(os.environ.get("FXAI_WORKERS", ctx.cfg["frozen"]["workers"][ctx.model]))
    ctx.log(f"EMB shard {ctx.args.shard}/{ctx.args.nshards}: {len(keys)} recordings, {len(tasks)} (recording, "
            f"condition) units with work, workers {workers}")
    t0 = time.perf_counter()
    outcomes = run_pool(emb_unit, tasks, workers=workers, initializer=init_extract_worker, initargs=initargs,
                        log=ctx.log)
    for o in outcomes:
        if not o.ok:
            t = tasks[o.index]
            ctx.failures.append(f"EMB:{t['cond']}:{t['key']}")
            ctx.log(f"EMB {t['cond']} {t['key']} FAILED:\n{o.error}")
    missing = [(c, k) for k in keys for c in ctx.cfg["conditions"] if not unit_complete(ctx, c, k, n_chunks)]
    ctx.log(f"EMB shard {ctx.args.shard}: {len(outcomes)} units in {time.perf_counter() - t0:.0f}s, "
            f"{len(missing)} incomplete")


# --------------------------------------------------------------------------------------------------------------
# SCORE (frozen)
# --------------------------------------------------------------------------------------------------------------

def stage_score(ctx: Ctx) -> None:
    import pamwsl.birdnet as bn

    if ctx.kind != "frozen":
        raise Failure("SCORE is for the frozen encoders")
    pre = ctx.pre()
    keys = pre["keys"]
    rc = ctx.cfg["rise"]
    N, ch = int(rc["n_masks"]), int(rc["chunk"])
    n_chunks = -(-N // ch)
    miss = [(c, k) for k in keys for c in ctx.cfg["conditions"] if not unit_complete(ctx, c, k, n_chunks)]
    if miss:
        raise Failure(f"SCORE: {len(miss)} incomplete units, e.g. {miss[:3]} (run EMB)")
    meta = json.loads((ctx.root / "heads.json").read_text(encoding="utf-8"))
    par: Dict[str, Any] = {}
    for cond in ctx.cfg["conditions"]:
        bag = np.empty((len(keys), N, len(meta) * ctx.C), np.float32)
        win = np.empty_like(bag)
        rbag = np.empty((len(keys), len(meta) * ctx.C), np.float32)
        rwin = np.empty_like(rbag)
        widx = np.empty(len(keys), np.int64)
        for i, k in enumerate(keys):
            d = unit_dir(ctx, cond, k)
            r = np.load(d / "ref.npz")
            rbag[i], rwin[i], widx[i] = r["bag"], r["win"], int(r["widx"])
            for c in range(n_chunks):
                z = np.load(d / f"chunk_{c:02d}.npz")
                a = int(z["first_mask"])
                bag[i, a:a + z["bag"].shape[0]] = z["bag"]
                win[i, a:a + z["win"].shape[0]] = z["win"]
        atomic_npz(ctx.root / "scores" / f"{cond}.npz", keys=np.array(keys), bag=bag, win=win, ref_bag=rbag,
                   ref_win=rwin, widx=widx)
        ctx.log(f"SCORE {cond}: {bag.shape}")
    # parity of the unmasked signal: U1 stored A-dev outputs (clean) and dev_band embeddings / scores
    r = np.load(ctx.root / "scores" / "clean.npz")
    rb = r["ref_bag"].reshape(len(keys), len(meta), ctx.C)
    worst, n_par = 0.0, 0
    for j, h in enumerate(meta):
        vo = Path(h["path"]).parent / "val_outputs.npz"
        if not vo.exists():
            continue
        z = np.load(vo)
        idx = {str(k): i for i, k in enumerate(z["keys"])}
        ref = z[f"{h['ck']}__clean__bag"][[idx[k] for k in keys]]
        worst = max(worst, float(np.max(np.abs(ref - rb[:, j]))))
        n_par += 1
    par["max_abs_logit_ref_clean_vs_U1_val_outputs"] = worst if n_par else None
    par["n_heads_parity"] = n_par
    broot = (ctx.cfg["frozen"].get("band_root") or {}).get(ctx.profile)
    if broot:
        for cond, var in (("clean", "clean_shap_31"), ("cue", "cue_shap_31")):
            diffs = []
            for k in keys:
                f1 = Path(broot) / ctx.model / "emb" / var / f"{k}.npz"
                if not f1.exists():
                    continue
                a, _, _ = bn.load_npz(f1)
                b = np.load(unit_dir(ctx, cond, k) / "ref.npz")["emb"]
                diffs.append(float(np.max(np.abs(a - b))) if a.shape == b.shape else float("inf"))
            par[f"emb_ref_{cond}_vs_devband_{var}_max_abs"] = max(diffs) if diffs else None
            par[f"emb_ref_{cond}_vs_devband_{var}_n"] = len(diffs)
    write_json(ctx.root / "scores" / "parity.json", par)
    ctx.log(f"SCORE parity: {par}")


# --------------------------------------------------------------------------------------------------------------
# score_fn models
# --------------------------------------------------------------------------------------------------------------

def fn_ckpts(ctx: Ctx, which: str = "rise") -> List[Dict[str, Any]]:
    """Checkpoints of a score_fn model: every seed for FreqRISE, `grad_seeds` for the gradient methods."""
    pat = ctx.spec.get("ckpt")
    if not pat:
        raise Failure(f"fn_models.{ctx.model}.ckpt is null: set it before running")
    seeds = ctx.spec["seeds"] if which == "rise" else ctx.spec.get("grad_seeds", ctx.spec["seeds"])
    ft_root = (ctx.cfg.get("ft_roots") or {}).get(ctx.profile)
    if "{ft_root}" in str(pat) and not ft_root:
        raise Failure(f"no ft_roots entry for profile {ctx.profile}")
    out = []
    for arm in ctx.spec["arms"]:
        for sd in seeds:
            p = Path(str(pat).format(runs_root=ctx.paths["runs_root"], ft_root=ft_root, arm=arm, seed=sd))
            out.append({"arm": arm, "seed": int(sd), "path": p, "label": f"{arm}__s{sd}"})
    miss = [str(c["path"]) for c in out if not c["path"].exists()]
    if miss:
        raise Failure(f"{len(miss)} checkpoints missing, e.g. {miss[:2]}")
    return out


def load_fn_model(ctx: Ctx, ck: Dict[str, Any]):
    """(ScoreFnModel, handle or None). ft_common.load_handle (if present) also gives the differentiable
    spectrogram path (frontend, score_from_frontend, framework); else only ft_common.load_model."""
    import ft_common  # experiments/dev_rev/ft_common.py
    from pamwsl.windows import make_grid

    h = ft_common.load_handle(str(ck["path"])) if hasattr(ft_common, "load_handle") else None
    if h is not None:
        score_fn, sr, sp = h["score_fn"], int(h["sr"]), h.get("species")
        ws = h.get("window_samples")
        if ws is not None and int(ws) != int(round(float(ctx.spec["window_s"]) * int(sr))):
            raise Failure(f"{ck['label']}: handle window {ws} samples != config window_s")
    else:
        score_fn, sr = ft_common.load_model(str(ck["path"]))
        sp = None
    if int(sr) != ctx.sr:
        raise Failure(f"{ck['label']}: score_fn sr {sr} != config sr {ctx.sr}")
    m = F.ScoreFnModel(score_fn, int(sr), ctx.spec, ctx.species, make_grid=make_grid, fn_species=sp)
    ctx.log(f"{ck['label']}: unit={m.unit} window_s={m.window_s} pooling={m.pooling} batch={m.batch} "
            f"species_order={'model' if m.order is not None else 'config'} handle={h is not None} "
            f"framework={h.get('framework') if h else None} spec_split={m.spec_split is not None}")
    return m, h


def stage_fn_rise(ctx: Ctx) -> None:
    from pamwsl.units import stop_requested

    if ctx.kind != "fn":
        raise Failure("FN_RISE is for score_fn models")
    pre = ctx.pre()
    _, val, _, _ = ctx.tables()
    paths = dict(zip(val["key"].astype(str), val["audio_path"].astype(str)))
    keys = ctx.shard_keys(pre["keys"])
    ctx.guard(keys, "FN_RISE")
    Mall = np.load(ctx.root / "masks.npz")["masks"]
    row = {k: i for i, k in enumerate(pre["keys"])}
    unit = ctx.spec["rise_unit"]
    mb = int(ctx.spec.get("mask_batch", 8))
    for ck in fn_ckpts(ctx):
        todo = [(k, c) for k in keys for c in ctx.cfg["conditions"]
                if not (ctx.root / "fn_scores" / ck["label"] / c / f"{k}.npz").exists()]
        if not todo:
            continue
        model, _ = load_fn_model(ctx, ck)
        if unit == "window1" and model.unit != "window":
            raise Failure("rise_unit window1 needs a window model")
        t0 = time.perf_counter()
        for k, cond in todo:
            if stop_requested():
                raise SystemExit(75)
            x = load_signal(paths[k], k, ctx.sr, cond, ctx.plant_spec())
            M = Mall[row[k]]
            n = x.size
            mk = F.Masker(x, ctx.sr, ctx.edges)
            if unit == "window1":
                # the masked RECORDING is cut to the dev_band IG window (= the frozen 'window1' read-out); all
                # N + 1 windows go to score_fn in one call (it batches internally)
                g = model.grid(n)
                widx = F.window_index(k, len(g))
                a_, b_ = g[widx]
                rows = np.empty((M.shape[0] + 1, b_ - a_), np.float32)
                rows[0] = mk.apply(np.ones(ctx.K), slice(a_, b_))
                for j, m in enumerate(M):
                    rows[j + 1] = mk.apply(m, slice(a_, b_))
                Zr = model._call(rows)
                ref, Z = Zr[0], Zr[1:]
            else:
                widx = -1
                ref = model.recording_logits(mk.apply(np.ones(ctx.K))[None].astype(np.float32))[0]
                Z = np.empty((M.shape[0], ctx.C))
                for a in range(0, M.shape[0], mb):
                    waves = np.stack([mk.apply(m) for m in M[a:a + mb]]).astype(np.float32)
                    Z[a:a + len(waves)] = model.recording_logits(waves)
            atomic_npz(ctx.root / "fn_scores" / ck["label"] / cond / f"{k}.npz", z=Z.astype(np.float32),
                       ref=ref.astype(np.float32), widx=widx, unit=unit)
        ctx.log(f"FN_RISE {ck['label']}: {len(todo)} units in {time.perf_counter() - t0:.0f}s")
        del model


# --------------------------------------------------------------------------------------------------------------
# GRAD
# --------------------------------------------------------------------------------------------------------------

def grad_inputs(ctx: Ctx, x_unit: np.ndarray, key: str, cond: str) -> Dict[str, Dict[str, Any]]:
    """Per baseline: baseline signal xb and active band components D [Ka, n] (x - xb split into bands)."""
    out = {}
    for name in ctx.cfg["grad"]["baselines"]:
        if name == "silence":
            xb = np.zeros_like(x_unit)
        elif name == "pr_h":
            xb = F.pr_h_baseline(x_unit, ctx.sr, ctx.edges, B.seed_of(ctx.cfg["grad"]["pr_seed_tag"], key, cond))
        else:
            raise Failure(f"unknown baseline {name}")
        D = F.band_components(x_unit, ctx.sr, ctx.edges, base=xb)
        amp = np.abs(D).max(1)
        act = np.where(amp > 1e-12 * max(float(amp.max()), 1e-30))[0]
        out[name] = {"xb": xb, "D": D, "active": act}
    return out


def run_gain_ig(ctx: Ctx, grad_at_active, act: np.ndarray, bcfg: Dict[str, Any]) -> Dict[str, np.ndarray]:
    K = ctx.K

    def full(t):
        f, g = grad_at_active(t)
        G = np.zeros((g.shape[0], K))
        G[:, act] = g
        return f, G
    r = F.ig_gain_path(full, bcfg["quadrature"], int(bcfg["nodes"]), float(bcfg.get("t_min", 1e-6)))
    # Guard: an all-zero gradient while the forward value moves along the path means a broken
    # derivative (the closed-over-variable bug of grad_perch_flax), not a model property.
    if not np.any(r["gxi"]) and not np.any(r["ig"]) and np.ptp(np.asarray(r["f_nodes"]), axis=0).max() > 1e-6:
        raise Failure("gradients are exactly 0 while f changes along the path: broken derivative")
    return r


def stage_grad(ctx: Ctx) -> None:
    if ctx.model == "birdnet":
        write_json(ctx.root / "grad_feasibility.json",
                   {"feasible": False, "reason": "BirdNET is a TFLite model here: no gradients (dev_band)"})
        ctx.log("GRAD: BirdNET TFLite -> not feasible (written)")
        return
    if ctx.model == "perch2n":
        if not ctx.cfg["grad"].get("perch_flax"):
            ctx.log("GRAD: perch_flax disabled in the config")
            return
        return grad_perch_flax(ctx)
    return grad_fn_models(ctx)


def grad_perch_flax(ctx: Ctx) -> None:
    """Frozen Perch: jacobian of the window embedding wrt the band gains (forward mode, the official Flax trunk of
    dev_band/ig_flax.py with the safe-sqrt front end), chain rule to every stored head (bag of one window)."""
    from pamwsl.perch import native_perch_batch
    from pamwsl.units import stop_requested

    import ig_flax

    pre = ctx.pre()
    _, val, _, _ = ctx.tables()
    paths = dict(zip(val["key"].astype(str), val["audio_path"].astype(str)))
    keys = ctx.shard_keys(pre["keys"])
    ctx.guard(keys, "GRAD")
    hz = np.load(ctx.root / "heads.npz")
    Wall, ball = hz["W"].astype(np.float64), hz["b"].astype(np.float64)
    jax, jnp, embed = ig_flax.trunk(safe_sqrt=True)

    def _fwd(a, xb, D):
        # Note: a lambda using the closed-over `a` instead of its argument `a_`, so jax.linearize saw a
        # constant function and every Jacobian was exactly 0 (first runs; diagnosis diag_freqxai_grad.py:
        # the correct Jacobian has norm 6.38 and matches jacfwd and one reverse-mode direction).
        f = lambda a_: embed((xb + a_ @ D)[None])[0]  # noqa: E731
        e, lin = jax.linearize(f, a)
        J = jax.vmap(lin, in_axes=1, out_axes=1)(jnp.eye(a.shape[0], dtype=a.dtype))
        return e, J
    fwd = jax.jit(_fwd)
    emb1 = jax.jit(lambda x: embed(x[None])[0])
    gcfg = ctx.cfg["grad"]
    t0 = time.perf_counter()
    n_done = 0
    for k in keys:
        for cond in ctx.cfg["conditions"]:
            out = ctx.root / "grad" / cond / f"{k}.npz"
            if out.exists():
                continue
            if stop_requested():
                raise SystemExit(75)
            x = load_signal(paths[k], k, ctx.sr, cond, ctx.plant_spec())
            batch, _, _, _ = native_perch_batch(x.astype(np.float32), ctx.sr, short_rule="tile")
            widx = F.window_index(k, len(batch))
            w = batch[widx].astype(np.float64)
            res: Dict[str, Any] = {"widx": widx}
            for name, gi in grad_inputs(ctx, w, k, cond).items():
                act = gi["active"]
                xb_j = jnp.asarray(gi["xb"], jnp.float32)
                D_j = jnp.asarray(gi["D"][act], jnp.float32)

                def grad_at(t, xb_j=xb_j, D_j=D_j, ka=len(act)):
                    e, J = fwd(jnp.full((ka,), float(t), jnp.float32), xb_j, D_j)
                    e, J = np.asarray(e, np.float64), np.asarray(J, np.float64)
                    L = Wall @ e + ball
                    z, g = F.bag_logits_lin(L[None, :], with_grad=True)
                    return z, g[0][:, None] * (Wall @ J)
                r = run_gain_ig(ctx, grad_at, act, gcfg["baselines"][name])
                e0 = np.asarray(emb1(xb_j), np.float64)
                f0 = F.bag_logits_lin((Wall @ e0 + ball)[None, :])
                res.update({f"{name}__ig": r["ig"].astype(np.float32), f"{name}__gxi": r["gxi"].astype(np.float32),
                            f"{name}__f1": r["f1"], f"{name}__f0": f0, f"{name}__active": act,
                            f"{name}__f_nodes": r["f_nodes"].astype(np.float32)})
                if name == "silence":   # parity of the Flax window embedding with the TF SavedModel reference
                    rp = unit_dir(ctx, cond, k) / "ref.npz"
                    e1 = np.asarray(emb1(jnp.asarray(w, jnp.float32)), np.float64)
                    if rp.exists():
                        etf = np.load(rp)["emb"][widx].astype(np.float64)
                        res["cos_flax_tf"] = float(e1 @ etf / (np.linalg.norm(e1) * np.linalg.norm(etf)))
                        res["max_dlogit_flax_tf"] = float(np.max(np.abs(Wall @ (e1 - etf))))
            atomic_npz(out, **res)
            n_done += 1
    ctx.log(f"GRAD (Perch Flax): {n_done} units in {time.perf_counter() - t0:.0f}s")


def fn_grad_tools(ctx: Ctx, model, h, L: int) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Which gradient methods a score_fn model supports, and how.

    spec  spectrogram-space IG / gradient x input: ft_common handle (frontend, score_from_frontend; torch or JAX) or a
          score_fn.spec_split (torch). Rows -> bands by mel centre frequency (config spec_rows) or row_freqs_hz.
    gain  band-gain IG on the waveform: torch handle whose module exposes encoder.mel (the CNN; the differentiable
          frontend is rebuilt from the module and must equal the handle's frontend), or a differentiable score_fn.
          Not for the JAX (Perch) handle: its frontend is a numpy wrapper and waveform gradients through the official
          SimpleMelspec can be NaN (dev_band/ig_flax.py).
    lrp   LRP-epsilon on a spectrogram -> logits nn.Sequential (spec_split['net'] or handle['lrp_net']); otherwise
          the reason (e.g. EfficientNet-B0: SiLU, squeeze-excitation, residual paths)."""
    tools: Dict[str, Any] = {"gain": None, "spec": None, "lrp": None}
    why: Dict[str, str] = {}
    ss = model.spec_split
    rows_cfg = ctx.spec.get("spec_rows")
    if h is not None and h.get("frontend") is not None and h.get("score_from_frontend") is not None:
        if not rows_cfg:
            raise Failure(f"fn_models.{ctx.model}.spec_rows missing")
        rows = F.mel_centres_hz(int(rows_cfg["n_mels"]), float(rows_cfg["f_min"]), float(rows_cfg["f_max"]))
        tools["spec"] = {"framework": h.get("framework"), "front": h["frontend"], "fn": h["score_from_frontend"],
                         "A": F.rows_to_bands(rows, ctx.edges, ctx.nyq), "ra": int(rows_cfg["row_axis"]),
                         "n_rows": int(rows_cfg["n_mels"])}
    elif ss is not None:
        tools["spec"] = {"framework": "torch", "front": ss["spec_fn"], "fn": ss["net"],
                         "A": F.rows_to_bands(ss["row_freqs_hz"], ctx.edges, ctx.nyq),
                         "ra": int(ss.get("row_axis", -2)), "n_rows": len(ss["row_freqs_hz"])}
    else:
        why["spec"] = "no handle frontend / score_from_frontend and no spec_split"
    fw = h.get("framework") if h is not None else None
    mod = h.get("module") if h is not None else None
    if fw == "torch" and mod is not None and hasattr(getattr(mod, "encoder", None), "mel"):
        import torch

        dev = h.get("device", "cpu")
        mel = mod.encoder.mel

        def diff_front(xt):
            return torch.log(mel(xt).clamp_min(1e-6)) / 10
        xp = (np.random.default_rng(0).standard_normal((1, L)) * 0.1).astype(np.float32)
        with torch.no_grad():
            a_ = diff_front(torch.as_tensor(xp, device=dev))
            b_ = h["frontend"](xp)
            d = float((a_ - torch.as_tensor(b_, device=dev)).abs().max())
        if d < 1e-5:
            sff = h["score_from_frontend"]
            tools["gain"] = lambda xb, D: F.torch_gain_grad(lambda x: sff(diff_front(x)), xb, D, model.order, dev)
            why["gain_frontend_parity_max_abs"] = str(d)
        else:
            why["gain"] = f"rebuilt differentiable frontend differs from the handle frontend (max abs {d:.3g})"
    elif fw == "jax":
        why["gain"] = ("JAX handle: frontend is a numpy wrapper (not traceable) and waveform gradients through the "
                       "official SimpleMelspec can be NaN; spectrogram space only")
    else:
        probe = model.probe_backend(L)
        if probe["backend"] != "none":
            be = probe["backend"]
            tools["gain"] = lambda xb, D: model.gain_grad_fn(be, xb, D)
        else:
            why["gain"] = f"score_fn carries no gradients: {probe.get('tried')}"
    net = ss.get("net") if ss is not None else (h.get("lrp_net") if h is not None else None)
    if net is not None:
        try:
            tools["lrp"] = F.lrp_layers(net)
        except F.LRPNotApplicable as ex:
            why["lrp"] = str(ex)
    elif mod is not None:
        try:
            F.lrp_layers(mod)
            why["lrp"] = "the handle module maps waveforms; no spectrogram -> logits nn.Sequential exposed"
        except F.LRPNotApplicable as ex:
            why["lrp"] = str(ex)
    else:
        why["lrp"] = "no torch network exposed"
    return tools, why


def spec_tensors(tool: Dict[str, Any], xu: np.ndarray, xb: np.ndarray):
    """Spectrogram of the window and of its baseline in the tool's framework."""
    if tool["framework"] == "jax":
        import jax.numpy as jnp

        return (jnp.asarray(tool["front"](xu[None].astype(np.float32))),
                jnp.asarray(tool["front"](xb[None].astype(np.float32))))
    import torch

    with torch.no_grad():
        s1 = tool["front"](xu[None].astype(np.float32))
        s0 = tool["front"](xb[None].astype(np.float32))
    return torch.as_tensor(s1), torch.as_tensor(s0)


def grad_fn_models(ctx: Ctx) -> None:
    from pamwsl.units import stop_requested

    pre = ctx.pre()
    _, val, _, _ = ctx.tables()
    paths = dict(zip(val["key"].astype(str), val["audio_path"].astype(str)))
    keys = ctx.shard_keys(pre["keys"])
    ctx.guard(keys, "GRAD")
    gcfg = ctx.cfg["grad"]
    fp = ctx.root / "grad_feasibility.json"
    feas = json.loads(fp.read_text(encoding="utf-8")) if fp.exists() else {}
    for ck in fn_ckpts(ctx, "grad"):
        todo = [(k, c) for k in keys for c in ctx.cfg["conditions"]
                if not (ctx.root / "grad_fn" / ck["label"] / c / f"{k}.npz").exists()]
        if not todo:
            continue
        model, h = load_fn_model(ctx, ck)
        L = int(round(model.window_s * ctx.sr)) if model.unit == "window" else ctx.sr * 60
        tools, why = fn_grad_tools(ctx, model, h, L)
        feas[ck["label"]] = {"gain": tools["gain"] is not None, "spec": tools["spec"] is not None,
                             "spec_framework": (tools["spec"] or {}).get("framework"),
                             "lrp": tools["lrp"] is not None, "reasons": why}
        write_json(fp, feas)
        ctx.log(f"GRAD {ck['label']}: {feas[ck['label']]}")
        if not any(v is not None for v in tools.values()):
            continue
        t0 = time.perf_counter()
        for k, cond in todo:
            if stop_requested():
                raise SystemExit(75)
            x = load_signal(paths[k], k, ctx.sr, cond, ctx.plant_spec())
            if model.unit == "window":
                g = model.grid(x.size)
                widx = F.window_index(k, len(g))
                xu = x[g[widx][0]:g[widx][1]]
            else:
                widx, xu = -1, x
            res: Dict[str, Any] = {"widx": widx}
            for name, gi in grad_inputs(ctx, xu, k, cond).items():
                bc = gcfg["baselines"][name]
                q, nn_, tm = bc["quadrature"], int(bc["nodes"]), float(bc.get("t_min", 1e-6))
                if tools["gain"] is not None:
                    act = gi["active"]
                    r = run_gain_ig(ctx, tools["gain"](gi["xb"], gi["D"][act]), act, bc)
                    f0 = model._call(gi["xb"][None].astype(np.float32))[0]
                    res.update({f"{name}__ig": r["ig"], f"{name}__gxi": r["gxi"], f"{name}__f1": r["f1"],
                                f"{name}__f0": f0, f"{name}__active": act})
                st = tools["spec"]
                if st is not None:
                    s1, s0 = spec_tensors(st, xu, gi["xb"])
                    if tuple(s1.shape[1:])[st["ra"]] != st["n_rows"]:
                        raise Failure(f"spectrogram shape {tuple(s1.shape)}: row axis {st['ra']} != {st['n_rows']} rows")
                    if st["framework"] == "jax":
                        r = F.ig_spec_jax(st["fn"], s1, s0, q, nn_, tm, order=model.order)
                    else:
                        r = F.ig_spec_torch(st["fn"], s1, s0, q, nn_, tm, order=model.order)
                    res.update({f"spec_{name}__ig": F.spec_band_sums(st["A"], r["ig"], st["ra"]),
                                f"spec_{name}__gxi": F.spec_band_sums(st["A"], r["gxi"], st["ra"]),
                                f"spec_{name}__f1": r["f1"], f"spec_{name}__f0": r["f0"]})
                    if tools["lrp"] is not None and name == "silence":     # LRP has no baseline; computed once
                        Rb, fv, ab, viol = [], [], [], 0.0
                        idx = model.order if model.order is not None else np.arange(ctx.C)
                        for c in idx:
                            o = F.lrp_epsilon(tools["lrp"], s1, int(c), float(gcfg["lrp"]["eps_rel"]),
                                              float(gcfg["lrp"]["eps_abs"]))
                            Rb.append(o["R"][0].double().cpu().numpy())
                            fv.append(float(o["f"][0]))
                            ab.append(float(o["absorbed_bias"][0] + o["absorbed_eps"][0]))
                            viol = max(viol, o["layer_violation"])
                        res.update({"lrp__rel": F.spec_band_sums(st["A"], np.stack(Rb), st["ra"]),
                                    "lrp__f": np.array(fv), "lrp__absorbed": np.array(ab),
                                    "lrp__layer_violation": viol})
            atomic_npz(ctx.root / "grad_fn" / ck["label"] / cond / f"{k}.npz", **res)
        ctx.log(f"GRAD {ck['label']}: {len(todo)} units in {time.perf_counter() - t0:.0f}s")
        del model, h


# --------------------------------------------------------------------------------------------------------------
# ANALYZE
# --------------------------------------------------------------------------------------------------------------

class Groups:
    """Seed-averaged groups: frozen (arm, loss, ck) over stored heads; fn models (arm) over checkpoints."""

    def __init__(self, ctx: Ctx, which: str = "rise") -> None:
        self.items: List[Dict[str, Any]] = []
        if ctx.kind == "frozen":
            meta = json.loads((ctx.root / "heads.json").read_text(encoding="utf-8"))
            for j, h in enumerate(meta):
                lab = (h["arm"], h["loss"], h["ck"])
                g = next((x for x in self.items if x["key"] == lab), None)
                if g is None:
                    g = {"key": lab, "arm": h["arm"], "loss": h["loss"], "ck": h["ck"], "members": []}
                    self.items.append(g)
                g["members"].append(j)
        else:
            for i, ck in enumerate(fn_ckpts(ctx, which)):
                lab = (ck["arm"], "-", "-")
                g = next((x for x in self.items if x["key"] == lab), None)
                if g is None:
                    g = {"key": lab, "arm": ck["arm"], "loss": "-", "ck": "-", "members": [], "labels": []}
                    self.items.append(g)
                g["members"].append(i)
                g["labels"].append(ck["label"])

    def average(self, Z: np.ndarray, axis: int) -> np.ndarray:
        """Z [..., members(all heads / ckpts) at `axis`, ...] -> [..., G, ...]"""
        return np.stack([np.take(Z, g["members"], axis=axis).mean(axis) for g in self.items], axis)

    def find(self, arm: str, loss: str, ck: str) -> Optional[int]:
        for i, g in enumerate(self.items):
            if g["arm"] == arm and g["loss"] == loss and g["ck"] == ck:
                return i
        return None


def summarise_importance(ctx: Ctx, A: Dict[str, np.ndarray], groups: Groups, method: str, unit: str, D,
                         rows_band: list, rows_sum: list, two_level: Optional[Dict[str, Any]] = None) -> None:
    """A[cond] = importance [n_rec, K, G, C]. Appends per-band and group-sum rows (recording bootstrap)."""
    bw, keep, planted = D["bw"], D["keep"], D["planted"]
    for cond, Ac in A.items():
        for gi, g in enumerate(groups.items):
            base = {"model": ctx.model, "method": method, "unit": unit, "cond": cond, "arm": g["arm"],
                    "loss": g["loss"], "ck": g["ck"]}
            for k in range(ctx.K):
                q = Ac[:, k, gi, :]
                pt, bt = F.boot_mean(q, bw)
                lo, hi = F.ci(bt)
                lo_hz, hi_hz = ctx.bands_hz[k]
                for c, s in enumerate(ctx.species):
                    rows_band.append({**base, "band": k, "lo_hz": lo_hz, "hi_hz": hi_hz, "species": s,
                                      "planted": bool(planted[c]), "kept": bool(keep[c]), "est": pt[c],
                                      "lo": lo[c], "hi": hi[c]})
                for nm, sel in (("mean_kept", keep), ("mean_planted", keep & planted),
                                ("mean_nonplanted", keep & ~planted)):
                    p2, b2 = F.boot_mean(q[:, sel].mean(1), bw)
                    l2, h2 = F.ci(b2)
                    rows_band.append({**base, "band": k, "lo_hz": lo_hz, "hi_hz": hi_hz, "species": nm,
                                      "est": p2, "lo": l2, "hi": h2})
            for gname, idx in ctx.groups.items():
                I = Ac[:, idx, gi, :].sum(1)                 # [n, C]
                for nm, q in (("mean_kept", I[:, keep].mean(1)),
                              ("planted_minus_nonplanted", F.planted_contrast(I, keep, planted))):
                    pt, bt = F.boot_mean(q, bw)
                    lo, hi = F.ci(bt)
                    r = {**base, "group": gname, "stat": nm, "est": pt, "lo": lo, "hi": hi}
                    if two_level is not None and gname == "H" and nm == "planted_minus_nonplanted":
                        tl = two_level[(cond, gi)]
                        r["lo_2level"], r["hi_2level"] = F.ci(tl)
                    rows_sum.append(r)
                for c, s in enumerate(ctx.species):
                    pt, bt = F.boot_mean(I[:, c], bw)
                    lo, hi = F.ci(bt)
                    rows_sum.append({**base, "group": gname, "stat": "species", "species": s,
                                     "planted": bool(planted[c]), "kept": bool(keep[c]), "est": pt, "lo": lo, "hi": hi})


def pair_contrasts(ctx: Ctx, A: Dict[str, np.ndarray], groups: Groups, method: str, unit: str, D, rows: list,
                   two_level_pairs: Optional[Dict[Any, np.ndarray]] = None) -> None:
    """Paired arm contrasts of the H (and other group) importance, same recordings and resamples."""
    bw, keep, planted = D["bw"], D["keep"], D["planted"]
    for cond, Ac in A.items():
        for a1, a2 in ctx.cfg["pairs"]:
            for g1i, g1 in enumerate(groups.items):
                if g1["arm"] != a1:
                    continue
                g2i = groups.find(a2, g1["loss"], g1["ck"])
                if g2i is None:
                    continue
                for gname, idx in ctx.groups.items():
                    d = Ac[:, idx, g1i, :].sum(1) - Ac[:, idx, g2i, :].sum(1)       # [n, C]
                    base = {"model": ctx.model, "method": method, "unit": unit, "cond": cond,
                            "contrast": f"{a1}-{a2}", "loss": g1["loss"], "ck": g1["ck"], "group": gname}
                    for nm, q in (("mean_kept", d[:, keep].mean(1)),
                                  ("planted_minus_nonplanted", F.planted_contrast(d, keep, planted))):
                        pt, bt = F.boot_mean(q, bw)
                        lo, hi = F.ci(bt)
                        r = {**base, "species": nm, "est": pt, "lo": lo, "hi": hi}
                        key2 = (cond, a1, a2, g1["loss"], g1["ck"])
                        if two_level_pairs is not None and gname == "H" and nm == "mean_kept" and key2 in two_level_pairs:
                            r["lo_2level"], r["hi_2level"] = F.ci(two_level_pairs[key2])
                        rows.append(r)
                    for c, s in enumerate(ctx.species):
                        pt, bt = F.boot_mean(d[:, c], bw)
                        lo, hi = F.ci(bt)
                        rows.append({**base, "species": s, "planted": bool(planted[c]), "kept": bool(keep[c]),
                                     "est": pt, "lo": lo, "hi": hi})


def two_level_boot(ctx: Ctx, Fz: Dict[str, np.ndarray], groups: Groups, D) -> Tuple[Dict, Dict]:
    """Recordings and antithetic mask pairs resampled together (B draws): planted - non-planted I_H per group and
    paired mean_kept I_H differences. Fz[cond] = logits [n, N, G, C]."""
    Ms, pair = D["masks"], D["pair"]
    npairs = int(pair.max()) + 1
    n = Ms.shape[0]
    idx = ctx.groups["H"]
    out_pc, out_pairs = {}, {}
    bw = D["bw"]
    keep, planted = D["keep"], D["planted"]
    for cond, Fc in Fz.items():
        rng = np.random.default_rng(B.seed_of("freqxai_2level", str(ctx.cfg["boot_seed"])))
        pcs = {gi: [] for gi in range(len(groups.items))}
        prs: Dict[Any, list] = {}
        for b in range(bw.shape[0]):
            cnt = np.stack([np.bincount(r, minlength=npairs) for r in rng.integers(0, npairs, (n, npairs))])
            aH = F.ols_group_weights(Ms, idx, cnt[:, pair].astype(np.float64))     # [n, N]
            I = np.einsum("in,in...->i...", aH, Fc)                               # [n, G, C]
            w = bw[b] / bw[b].sum()
            for gi in range(len(groups.items)):
                pcs[gi].append(float(w @ F.planted_contrast(I[:, gi, :], keep, planted)))
            for a1, a2 in ctx.cfg["pairs"]:
                for g1i, g1 in enumerate(groups.items):
                    if g1["arm"] != a1:
                        continue
                    g2i = groups.find(a2, g1["loss"], g1["ck"])
                    if g2i is None:
                        continue
                    dd = (I[:, g1i, :] - I[:, g2i, :])[:, keep].mean(1)
                    prs.setdefault((cond, a1, a2, g1["loss"], g1["ck"]), []).append(float(w @ dd))
        for gi, v in pcs.items():
            out_pc[(cond, gi)] = np.array(v)
        for kk, v in prs.items():
            out_pairs[kk] = np.array(v)
    return out_pc, out_pairs


def load_rise(ctx: Ctx, groups: Groups) -> Dict[str, Dict[str, np.ndarray]]:
    """{unit: {cond: logits [n, N, G, C]}} seed-averaged."""
    pre = ctx.pre()
    keys = pre["keys"]
    out: Dict[str, Dict[str, np.ndarray]] = {}
    if ctx.kind == "frozen":
        for cond in ctx.cfg["conditions"]:
            z = np.load(ctx.root / "scores" / f"{cond}.npz")
            if list(z["keys"]) != keys:
                raise Failure("score keys differ from PRE")
            for u in ("bag", "win"):
                Z = z[u].astype(np.float64)
                Z = Z.reshape(Z.shape[0], Z.shape[1], -1, ctx.C)
                out.setdefault("recording" if u == "bag" else "window1", {})[cond] = groups.average(Z, 2)
    else:
        labels = [l for g in groups.items for l in g["labels"]]
        unit = ctx.spec["rise_unit"]
        for cond in ctx.cfg["conditions"]:
            per = {}
            for lab in labels:
                per[lab] = np.stack([np.load(ctx.root / "fn_scores" / lab / cond / f"{k}.npz")["z"] for k in keys])
            allz = np.stack([per[l] for l in labels], 2).astype(np.float64)       # [n, N, ckpts, C]
            out.setdefault(unit, {})[cond] = groups.average(allz, 2)
    return out


def load_grad(ctx: Ctx, groups: Groups) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """{(method, baseline): {'A': {cond: [n, K, G, C]}, 'comp_rel': [...], 'comp_abs': [...]}}"""
    pre = ctx.pre()
    keys = pre["keys"]
    floor = float(ctx.cfg["grad"]["completeness_floor"])
    res: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def put(meth, bl, cond, arr, f1=None, f0=None, ig_sum=None):
        r = res.setdefault((meth, bl), {"A": {}, "comp_rel": [], "comp_abs": []})
        r["A"][cond] = arr
        if f1 is not None:
            rel, ab = F.completeness(ig_sum, f1, f0, floor)
            r["comp_rel"].append(rel.ravel())
            r["comp_abs"].append(ab.ravel())

    if ctx.kind == "frozen":
        if not (ctx.root / "grad").exists():
            return res
        for cond in ctx.cfg["conditions"]:
            files = [ctx.root / "grad" / cond / f"{k}.npz" for k in keys]
            if not all(f.exists() for f in files):
                continue
            zs = [np.load(f) for f in files]
            for bl in ctx.cfg["grad"]["baselines"]:
                for meth in ("ig", "gxi"):
                    A = np.stack([z[f"{bl}__{meth}"] for z in zs]).astype(np.float64)     # [n, HC, K]
                    A = A.reshape(A.shape[0], -1, ctx.C, ctx.K)                           # [n, H, C, K]
                    Ag = groups.average(A, 1).transpose(0, 3, 1, 2)                        # [n, K, G, C]
                    if meth == "ig":
                        f1 = np.stack([z[f"{bl}__f1"] for z in zs])
                        f0 = np.stack([z[f"{bl}__f0"] for z in zs])
                        put(f"ig_gain_{bl}", bl, cond, Ag, f1, f0, A.reshape(A.shape[0], -1, ctx.K))
                    else:
                        put(f"gxi_gain_{bl}", bl, cond, Ag)
        return res
    labels = [l for g in groups.items for l in g["labels"]]
    for cond in ctx.cfg["conditions"]:
        files = {l: [ctx.root / "grad_fn" / l / cond / f"{k}.npz" for k in keys] for l in labels}
        if not all(f.exists() for fl in files.values() for f in fl):
            continue
        zs = {l: [np.load(f) for f in fl] for l, fl in files.items()}
        z0 = zs[labels[0]][0]
        for meth_key in sorted(z0.files):
            if not (meth_key.endswith("__ig") or meth_key.endswith("__gxi") or meth_key == "lrp__rel"):
                continue
            stem, kind = meth_key.rsplit("__", 1)
            A = np.stack([np.stack([z[meth_key] for z in zs[l]]) for l in labels], 1).astype(np.float64)  # n,ck,C,K
            Ag = groups.average(A, 1).transpose(0, 3, 1, 2)                                                # n,K,G,C
            if meth_key == "lrp__rel":
                fv = np.stack([np.stack([z["lrp__f"] for z in zs[l]]) for l in labels], 1)
                ab = np.stack([np.stack([z["lrp__absorbed"] for z in zs[l]]) for l in labels], 1)
                viol = max(float(z["lrp__layer_violation"]) for l in labels for z in zs[l])
                r = res.setdefault(("lrp_eps", "-"), {"A": {}, "comp_rel": [], "comp_abs": []})
                r["A"][cond] = Ag
                err = np.abs(A.sum(-1) + ab - fv)
                r["comp_abs"].append(err.ravel())
                r["comp_rel"].append((err / np.maximum(np.abs(fv), floor)).ravel())
                r["input_share"] = r.get("input_share", []) + [(A.sum(-1) / np.where(np.abs(fv) > floor, fv, np.nan)).ravel()]
                r["layer_violation"] = max(r.get("layer_violation", 0.0), viol)
                continue
            bl = stem.replace("spec_", "", 1)
            meth = ("spec_" if stem.startswith("spec_") else "gain_") + bl
            name = f"{kind}_{meth}"
            if kind == "ig":
                f1 = np.stack([np.stack([z[f"{stem}__f1"] for z in zs[l]]) for l in labels], 1)
                f0 = np.stack([np.stack([z[f"{stem}__f0"] for z in zs[l]]) for l in labels], 1)
                put(name, bl, cond, Ag, f1, f0, A)
            else:
                put(name, bl, cond, Ag)
    return res


def stage_analyze(ctx: Ctx) -> None:
    pre = ctx.pre()
    out = ctx.root / "analysis"
    out.mkdir(exist_ok=True)
    tz = np.load(ctx.root / "truth.npz")
    mz = np.load(ctx.root / "masks.npz")
    n = len(pre["keys"])
    D = {"bw": F.boot_counts(n, int(ctx.cfg["bootstrap"]), int(ctx.cfg["boot_seed"])), "keep": tz["keep"].astype(bool),
         "planted": tz["planted"].astype(bool), "masks": mz["masks"], "pair": mz["pair"]}
    groups = Groups(ctx)
    rows_band, rows_sum, rows_pair, flags, comp = [], [], [], [], []
    designs = F.recording_designs(D["masks"], float(ctx.cfg["rise"]["p"]))
    rise = load_rise(ctx, groups)
    for unit, Fz in rise.items():
        tl_pc = tl_pairs = None
        if ctx.cfg.get("two_level"):
            tl_pc, tl_pairs = two_level_boot(ctx, Fz, groups, D)
        for est, A_ in designs.items():
            Az = {c: F.apply_design(A_, v) for c, v in Fz.items()}
            primary = est == "ols"
            summarise_importance(ctx, Az, groups, f"freqrise_{est}", unit, D, rows_band,
                                 rows_sum if est != "saliency" else [], tl_pc if primary else None)
            if est != "saliency":
                pair_contrasts(ctx, Az, groups, f"freqrise_{est}", unit, D, rows_pair, tl_pairs if primary else None)
    ggroups = groups if ctx.kind == "frozen" else Groups(ctx, "grad")
    grads = load_grad(ctx, ggroups)
    for (meth, bl), r in grads.items():
        bad = {c: int((~np.isfinite(a.reshape(a.shape[0], -1))).any(1).sum()) for c, a in r["A"].items()}
        if any(bad.values()):            # e.g. NaN gradients: the method is reported as unusable, not summarised
            comp.append({"model": ctx.model, "method": meth, "baseline": bl, "n_recordings_nonfinite": bad})
            ctx.log(f"ANALYZE: {meth} / {bl} has non-finite attributions {bad}; not summarised")
            continue
        summarise_importance(ctx, r["A"], ggroups, meth, bl, D, rows_band, rows_sum, None)
        pair_contrasts(ctx, r["A"], ggroups, meth, bl, D, rows_pair, None)
        if r["comp_rel"]:
            rel = np.concatenate(r["comp_rel"])
            ab = np.concatenate(r["comp_abs"])
            row = {"model": ctx.model, "method": meth, "baseline": bl, "n": int(rel.size),
                   "rel_error_median": float(np.median(rel)), "rel_error_q90": float(np.quantile(rel, 0.9)),
                   "abs_error_median": float(np.median(ab))}
            if "layer_violation" in r:
                row["layer_violation_max"] = r["layer_violation"]
                sh = np.concatenate(r["input_share"])
                row["input_share_median"] = float(np.nanmedian(sh))
            comp.append(row)
    sm = pd.DataFrame(rows_sum)
    # ---- positive-control flags first (plant_m20 heads / models, cue audio, H, planted - non-planted) ----
    pc = ctx.cfg["pc_arm"]
    if len(sm):
        q = sm[(sm.arm == pc) & (sm.cond == "cue") & (sm.group == "H") & (sm.stat == "planted_minus_nonplanted")
               & (sm.ck.isin(["best_micro", "-"]))]
        for r in q.itertuples():
            f = {"model": ctx.model, "method": r.method, "unit": r.unit, "loss": r.loss, "ck": r.ck,
                 "est": r.est, "lo": r.lo, "hi": r.hi, "pass": bool(r.lo > 0)}
            if hasattr(r, "lo_2level") and pd.notna(getattr(r, "lo_2level")):
                f["lo_2level"], f["hi_2level"] = r.lo_2level, r.hi_2level
                f["pass_2level"] = bool(r.lo_2level > 0)
            flags.append(f)
    fl = pd.DataFrame(flags)
    fl.to_csv(out / "positive_control_flags.csv", index=False)
    pp = pd.DataFrame(rows_pair)
    if len(pp) and len(fl):
        passed = {(a, b, c) for a, b, c, d in zip(fl.method, fl.unit, fl.loss, fl["pass"]) if d}
        pp["read"] = [(m, u, l) in passed for m, u, l in zip(pp.method, pp.unit, pp.loss)]
    pd.DataFrame(rows_band).to_csv(out / "band_importance.csv", index=False)
    sm.to_csv(out / "group_importance.csv", index=False)
    pp.to_csv(out / "arm_contrasts.csv", index=False)
    pd.DataFrame(comp).to_csv(out / "completeness.csv", index=False)
    head = []
    if len(pp):
        h = pp[(pp.contrast == "full-bm10") & (pp.group == "H") & (pp.species == "mean_kept")
               & (pp.ck.isin(["best_micro", "-"]))]
        head = h.to_dict("records")
    summ = {"model": ctx.model, "n_recordings": n, "kept_species": pre["kept"], "positive_control": flags,
            "full_minus_bm10_H_mean_kept": head, "completeness": comp,
            "note": "full - bm10 rows are to be read only where read == True (positive control passed)"}
    write_json(out / "summary.json", summ)
    ctx.log(f"ANALYZE: flags {[(f['method'], f['unit'], f['loss'], f['pass']) for f in flags]}")


# --------------------------------------------------------------------------------------------------------------

STAGE_FN = {"PRE": stage_pre, "EMB": stage_emb, "SCORE": stage_score, "FN_RISE": stage_fn_rise, "GRAD": stage_grad,
            "ANALYZE": stage_analyze}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--stages", required=True, help="comma list")
    ap.add_argument("--config", default=str(HERE / "config_freqxai.yaml"))
    ap.add_argument("--profile", default=None)
    ap.add_argument("--shard", type=int, default=None)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="first N subset recordings only (smoke; needs --tag)")
    ap.add_argument("--tag", default="", help="output folder suffix <model>_<tag> (smoke / reruns)")
    args = ap.parse_args(argv)
    if args.shard is None:
        args.shard = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0") or 0)
    if args.limit and not args.tag:
        print("--limit needs --tag (a smoke run never shares the main output folder)", file=sys.stderr)
        return 2
    if not (0 <= args.shard < args.nshards):
        print("bad --shard / --nshards", file=sys.stderr)
        return 2
    stages = [s.strip().upper() for s in args.stages.split(",") if s.strip()]
    from pamwsl.units import EXIT_REQUEUE, StopRequested, install_signal_handlers

    try:
        ctx = Ctx(args)
    except Failure as exc:
        print(f"FAILURE: {exc}", file=sys.stderr)
        return 2
    allowed = STAGES_FROZEN if ctx.kind == "frozen" else STAGES_FN
    bad = [s for s in stages if s not in allowed]
    if bad:
        print(f"stages {bad} not valid for {ctx.model} (allowed {allowed})", file=sys.stderr)
        return 2
    install_signal_handlers()
    try:
        ctx.log(f"start model={ctx.model} kind={ctx.kind} stages={stages} shard={args.shard}/{args.nshards} "
                f"root={ctx.root} profile={ctx.profile}")
        for st in stages:
            t0 = time.perf_counter()
            ctx.log(f"=== {st} ===")
            STAGE_FN[st](ctx)
            ctx.log(f"=== {st} finished in {time.perf_counter() - t0:.0f}s ===")
            if ctx.failures:
                ctx.log(f"stopping after {st}: failures {ctx.failures[:10]}")
                return 1
    except StopRequested as exc:
        ctx.log(f"stop requested ({exc}); exiting with {EXIT_REQUEUE}")
        return EXIT_REQUEUE
    except SystemExit as exc:
        if exc.code == 75:
            ctx.log("stop requested; exiting with 75")
            return EXIT_REQUEUE
        raise
    except Failure as exc:
        ctx.log(f"FAILURE: {exc}")
        return 2
    except Exception:
        ctx.log("ERROR:\n" + traceback.format_exc())
        return 1
    ctx.log("finished OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
