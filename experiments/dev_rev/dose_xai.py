#!/usr/bin/env python
"""Dose-response of band attenuation, finite-difference band-gain gradients (BirdNET) and frequency-domain
Blur IG (A-dev only). Settings: config_dosexai.yaml.

Reuses freq_xai.py / freq_xai_lib.py unchanged (Ctx, tables and guards, signals, band layout, Masker, band-gain IG
machinery, summarise_importance / pair_contrasts) and band_ops.py (dev_band).

Models (--model): birdnet | perch2n (frozen encoder + the stored U1 heads of freq_xai) | perch_ft_partial |
perch_ft_full | cnn_scratch (ft_common checkpoints, best_micro and last).

Stages:
  PRE     subset (= freq_xai), truth, the signal plan (dose levels, fills, 5-band Shapley coalitions), heads
  DOSE    frozen: every plan signal -> embeddings -> every head (pool; BirdNET CPU, Perch GPU)
          fn: every plan signal -> logits of every checkpoint (window1: one GPU process; recording: all models loaded)
  FDVAL   frozen Perch (Flax trunk): finite-difference vs autograd band-gain IG / G x I and waveform Blur IG
  PGRAD   frozen Perch (Flax trunk): waveform Blur IG (autograd)          (--shard i --nshards n)
  FDGRAD  BirdNET (TFLite, CPU pool) or a fn model (score_fn): finite-difference band-gain IG (silence, pr_h), G x I
          and waveform Blur IG
  BLUR    fn models: spectrogram Blur IG (handle frontend) and waveform Blur IG (torch gain route, CNN)
  ANALYZE dose curves / ICE / contrasts / monotonicity / fills / Shapley-5; IG-type importances; FD agreement
Outputs <runs_root>/dev_rev/dose_xai/<model>[_<tag>]/. Exit codes as freq_xai.py.
--fd-scheme FILE: FDVAL / FDGRAD with an FD scheme v2 (step rule, order, precision of
the FD forward passes); FDVAL then writes <scheme fdval_dir>/ and FDGRAD needs that scheme's validation file. Without
the flag every stage runs the default code path unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parents[1]
for _p in (str(CODE_ROOT), str(CODE_ROOT / "experiments" / "dev_used"), str(CODE_ROOT / "experiments" / "dev_band"),
           str(HERE)):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import band_ops as B  # noqa: E402
import dose_xai_lib as DL  # noqa: E402
import freq_xai as FX  # noqa: E402
import freq_xai_lib as F  # noqa: E402

Failure = FX.Failure
STAGES_FROZEN = ["PRE", "DOSE", "FDVAL", "PGRAD", "FDGRAD", "ANALYZE"]
STAGES_FN = ["PRE", "DOSE", "FDGRAD", "BLUR", "ANALYZE"]


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---- FD scheme v2. Used only with --fd-scheme FILE; without it every stage runs the
# default code path unchanged (config_dosexai.yaml is not edited, so its PRE hash and every finished stage stay valid).

class _FDPrecision:
    """Forward passes of the FD route at float32 precision: JAX default matmul / convolution precision 'highest'
    (no TensorFloat-32), torch cuDNN / cuBLAS TF32 off. Only frameworks that are already imported are touched; the
    previous settings are restored on exit. No effect on TFLite (BirdNET FP32 on CPU)."""

    def __init__(self, level: str) -> None:
        self.level = level
        self._stack = None

    def __enter__(self):
        import contextlib

        self._stack = contextlib.ExitStack()
        if "jax" in sys.modules:
            import jax

            self._stack.enter_context(jax.default_matmul_precision(self.level))
        if "torch" in sys.modules:
            import torch

            old = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False

            def _restore(old=old):
                torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = old
            self._stack.callback(_restore)
        return self

    def __exit__(self, *exc):
        self._stack.close()
        return False


def fd_precision_ctx(level: Optional[str]):
    """Context for the FD forward passes of a scheme: 'default' (or None) = nothing changed; 'highest' = float32."""
    import contextlib

    if level in (None, "default"):
        return contextlib.nullcontext()
    if level == "highest":
        return _FDPrecision("highest")
    raise Failure(f"unknown FD precision {level}")


def load_fd_scheme(path: Optional[str]) -> Optional[Dict[str, Any]]:
    """--fd-scheme FILE -> normalised scheme + file sha256 + approximation sha256 (None without the flag)."""
    if not path:
        return None
    import yaml

    p = Path(path).resolve()
    try:
        s = DL.fd_scheme_check(yaml.safe_load(p.read_text(encoding="utf-8")))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise Failure(f"--fd-scheme {path}: {exc!r}")
    s["file"], s["file_sha256"], s["approx_sha256"] = str(p), sha_file(p), DL.fd_scheme_approx_sha(s)
    return s


def scheme_marker(d: Path, scheme: Optional[Dict[str, Any]], what: str) -> None:
    """One FD approximation per output folder: FD_SCHEME.json records it; a folder written with another scheme
    (or with the default scheme, i.e. npz files but no marker) is refused."""
    m = d / "FD_SCHEME.json"
    has_npz = d.exists() and any(d.rglob("*.npz"))
    if m.exists():
        old = json.loads(m.read_text(encoding="utf-8"))
        if scheme is None or old.get("approx_sha256") != scheme["approx_sha256"]:
            raise Failure(f"{what}: {d} was written with FD scheme {old.get('name')} ({old.get('approx_sha256', '')[:12]}),"
                          f" not with {'the default scheme' if scheme is None else scheme['name']}: use a new folder")
        return
    if scheme is None:
        return
    if has_npz:
        raise Failure(f"{what}: {d} already holds default-scheme FD files: use a new folder")
    d.mkdir(parents=True, exist_ok=True)
    FX.write_json(m, scheme)


class DCtx(FX.Ctx):
    """freq_xai's Ctx (tables, guards, layout, logging) with this study's PRE file and plan."""

    def __init__(self, args):
        super().__init__(args)
        self.code_sha = {n: sha_file(HERE / n) for n in ("dose_xai.py", "dose_xai_lib.py", "freq_xai.py",
                                                         "freq_xai_lib.py")}
        self.dcfg = self.cfg["dose"]
        self.levels = [DL.parse_level(v) for v in self.dcfg["levels_db"]]
        self.fd_scheme = load_fd_scheme(getattr(args, "fd_scheme", None))

    def pre(self) -> Dict[str, Any]:
        p = self.root / "pre.json"
        if not p.exists():
            raise Failure("run PRE first")
        pre = json.loads(p.read_text(encoding="utf-8"))
        if pre["config_sha256"] != self.cfg_sha():
            raise Failure("config changed since PRE (use a new --tag)")
        return pre

    def plan(self) -> List[Dict[str, Any]]:
        shap = None
        if self.model in (self.dcfg.get("shap5_models") or []):
            shap = DL.shap5_band_index(self.dcfg["shap5_edges_hz"], self.bands_hz)
        return DL.dose_plan(self.K, self.groups, self.dcfg["groups"], self.levels, self.dcfg["fills"],
                            self.dcfg["fill_seed_names"], shap)

    def heads_src(self) -> Dict[str, Any]:
        h = ((self.cfg["frozen"]["heads"].get(self.profile) or {}).get(self.model))
        if not h:
            raise Failure(f"no stored heads for {self.model} on profile {self.profile}")
        return h


# --------------------------------------------------------------------------------------------------------------
# PRE
# --------------------------------------------------------------------------------------------------------------

def read_head_dir(d: Path, arms, losses, seeds, cks) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    import torch

    Ws, bs, meta = [], [], []
    for arm in arms:
        for loss in losses:
            for sd in seeds:
                for ck in cks:
                    p = Path(d) / f"{arm}__{loss}__s{sd}" / f"{ck}.pt"
                    st = torch.load(p, map_location="cpu", weights_only=True)
                    Ws.append(st["linear.weight"].numpy().astype(np.float64))
                    bs.append(st["linear.bias"].numpy().astype(np.float64))
                    meta.append({"arm": arm, "loss": loss, "seed": int(sd), "ck": ck, "path": str(p)})
    W = np.stack(Ws)
    return W.reshape(-1, W.shape[2]), np.concatenate(bs), meta


def stage_pre(ctx: DCtx) -> None:
    train, val, test_keys, arep_keys = ctx.tables()
    keys = F.pick_subset(val["key"].astype(str), int(ctx.cfg["n_recordings"]), int(ctx.cfg["subset_seed"]))
    if ctx.args.limit:
        keys = keys[: int(ctx.args.limit)]
    ctx.guard(keys, "subset")
    rp = ((ctx.cfg.get("ref_pre") or {}).get(ctx.profile) or {}).get(ctx.model)
    same_as_fx = None
    if rp:
        ref = json.loads(Path(rp).read_text(encoding="utf-8"))
        if ref["keys"][: len(keys)] != keys or [float(e) for e in ref["edges_hz"]] != ctx.edges.tolist():
            raise Failure(f"subset / edges differ from the freq_xai pre.json {rp}")
        same_as_fx = rp
    vi = {k: i for i, k in enumerate(val["key"].astype(str))}
    Y_all = FX.truth_matrix(val, ctx.species)
    keep = Y_all.sum(0) >= int(ctx.cfg["min_pos"])
    Y = Y_all[[vi[k] for k in keys]]
    plan = ctx.plan()
    pre = {"model": ctx.model, "kind": ctx.kind, "profile": ctx.profile, "sr": ctx.sr, "keys": keys,
           "n_adev": int(len(val)), "n_arep_keys_guarded": len(arep_keys), "n_test_keys_guarded": len(test_keys),
           "edges_hz": ctx.edges.tolist(), "bands_hz": ctx.bands_hz, "groups": ctx.groups, "K": ctx.K,
           "species": ctx.species, "planted": ctx.planted, "kept": [s for s, k in zip(ctx.species, keep) if k],
           "config_sha256": ctx.cfg_sha(), "subset_sha256": FX.sha_text("\n".join(keys)),
           "subset_equals_freq_xai_pre": same_as_fx, "plan": DL.plan_public(plan), "n_signals": len(plan),
           "levels_db": [DL.level_label(L) for L in ctx.levels], "limit": ctx.args.limit, "job": ctx.job,
           "code_sha256": ctx.code_sha}
    old = ctx.root / "pre.json"
    if old.exists():
        o = json.loads(old.read_text(encoding="utf-8"))
        for k in ("keys", "config_sha256", "edges_hz", "plan"):
            if o.get(k) != pre[k]:
                raise Failure(f"PRE: {k} differs from the existing pre.json (new --tag needed)")
    FX.atomic_npz(ctx.root / "truth.npz", keys=np.array(keys), Y=Y, keep=keep,
                  planted=np.array([s in ctx.planted for s in ctx.species]))
    if ctx.kind == "frozen":
        hs = ctx.heads_src()
        for nm in ("npz", "json"):
            s = sha_file(Path(hs[nm]))
            if s != hs[f"{nm}_sha256"]:
                raise Failure(f"heads.{nm} sha256 {s} != declared {hs[nm + '_sha256']}")
        shutil.copyfile(hs["npz"], ctx.root / "heads.npz")
        shutil.copyfile(hs["json"], ctx.root / "heads.json")
        pre["heads_sha256"] = {"npz": hs["npz_sha256"], "json": hs["json_sha256"], "src": hs}
        ex = ((ctx.cfg["frozen"].get("extra_heads") or {}).get(ctx.profile) or {}).get(ctx.model)
        if ex:
            W, b, meta = read_head_dir(Path(ex["dir"]), ex["arms"], ex["losses"], ex["seeds"], ex["checkpoints"])
            FX.atomic_npz(ctx.root / "heads_extra.npz", W=W, b=b)
            FX.write_json(ctx.root / "heads_extra.json", meta)
            pre["extra_heads"] = {"dir": ex["dir"], "n": len(meta), "name": ex["name"]}
    FX.write_json(old, pre)
    ctx.log(f"PRE: {len(keys)} A-dev recordings (subset sha {pre['subset_sha256'][:12]}, = freq_xai: {same_as_fx}), "
            f"{len(plan)} signals per (recording, condition); A-rep {len(arep_keys)} / test {len(test_keys)} guarded")


# --------------------------------------------------------------------------------------------------------------
# DOSE, frozen encoders (worker side)
# --------------------------------------------------------------------------------------------------------------

def _embed_fn(task):
    """(embed(y) -> (emb [W, D], starts, ends)) with the frozen study's windowing (= freq_xai.emb_unit)."""
    import torch

    import pamwsl.birdnet as bn

    emb = bn._WORKER_EMBEDDER
    if emb is None:
        raise RuntimeError("worker not initialised")
    sr, key = int(task["sr"]), task["key"]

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
    return embed, emb


def dose_unit(task: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    out = Path(task["out"])
    if out.exists():
        return {"key": task["key"], "skipped": True}
    embed, _ = _embed_fn(task)
    key, sr = task["key"], int(task["sr"])
    x = FX.load_signal(task["audio_path"], key, sr, task["cond"], task["plant"])
    mk = F.Masker(x, sr, task["edges"])
    Wall, ball = FX._heads_cached(task["heads"])
    E, bag, win, widx = [], [], [], None
    for p in task["plan"]:
        e, _, _ = embed(DL.render(mk, p, key))
        if widx is None:
            widx = F.window_index(key, e.shape[0])
        E.append(e)
        bag.append(F.heads_bag_logits(e, Wall, ball))
        win.append(F.heads_bag_logits(e[widx:widx + 1], Wall, ball))
    arrays = {"names": np.array([p["name"] for p in task["plan"]]), "bag": np.stack(bag).astype(np.float32),
              "win": np.stack(win).astype(np.float32), "widx": widx}
    E = np.stack(E)
    if task["keep_emb"]:
        arrays["emb"] = E.astype(np.float32)                      # [V, W, D]: rescoring with other head sets
    arrays["emb_mean"] = E.mean(1).astype(np.float32)
    FX.atomic_npz(out, **arrays)
    return {"key": key, "cond": task["cond"], "seconds": time.perf_counter() - t0}


def pool_initargs(ctx: DCtx):
    e = ctx.enc
    if e.get("perch"):
        return (str(ctx.paths[e["model_key"]]), e.get("model_sha256"), 1, None, "perch2", int(e["microbatch"]))
    return (str(ctx.paths[e["model_key"]]), e["model_sha256"], int(e["num_threads"]), e["max_batch"])


def stage_dose(ctx: DCtx) -> None:
    if ctx.kind == "fn":
        return stage_dose_fn(ctx)
    from pamwsl.birdnet import init_extract_worker
    from pamwsl.units import run_pool

    pre = ctx.pre()
    _, val, _, _ = ctx.tables()
    keys = ctx.shard_keys(pre["keys"])
    ctx.guard(keys, "DOSE")
    paths = dict(zip(val["key"].astype(str), val["audio_path"].astype(str)))
    plan = DL.plan_public(ctx.plan())
    keep = bool(ctx.cfg["frozen"]["keep_window_embeddings"].get(ctx.model))
    tasks = []
    for k in keys:
        for cond in ctx.cfg["conditions"]:
            out = ctx.root / "dose" / cond / f"{k}.npz"
            if out.exists():
                continue
            tasks.append({"key": k, "cond": cond, "audio_path": paths[k], "sr": ctx.sr, "edges": ctx.edges.tolist(),
                          "plant": ctx.plant_spec(), "heads": str(ctx.root / "heads.npz"), "plan": plan,
                          "out": str(out), "native": ctx.native, "keep_emb": keep})
    workers = int(os.environ.get("PAMWSL_DOSEXAI_WORKERS", ctx.cfg["frozen"]["workers"][ctx.model]))
    ctx.log(f"DOSE shard {ctx.args.shard}/{ctx.args.nshards}: {len(tasks)} (recording, condition) units, "
            f"{len(plan)} signals each, workers {workers}")
    t0 = time.perf_counter()
    oc = run_pool(dose_unit, tasks, workers=workers, initializer=init_extract_worker, initargs=pool_initargs(ctx),
                  log=ctx.log)
    for o in oc:
        if not o.ok:
            ctx.failures.append(f"DOSE:{tasks[o.index]['cond']}:{tasks[o.index]['key']}")
            ctx.log(f"DOSE {tasks[o.index]['key']} FAILED:\n{o.error}")
    ctx.log(f"DOSE: {len(oc)} units in {time.perf_counter() - t0:.0f}s")
    if not ctx.failures and ctx.args.nshards == 1:
        frozen_parity(ctx)


def frozen_parity(ctx: DCtx) -> Dict[str, Any]:
    """Reference row (all gains 1) vs the stored freq_xai reference logits of the same heads (other platform /
    the original run). Criterion: config frozen.parity.max_abs_bag_logit."""
    pre = ctx.pre()
    keys = pre["keys"]
    src = ((ctx.cfg["frozen"].get("ref_scores") or {}).get(ctx.profile) or {}).get(ctx.model) or {}
    par: Dict[str, Any] = {"criterion_max_abs_bag_logit": float(ctx.cfg["frozen"]["parity"]["max_abs_bag_logit"])}
    for cond in ctx.cfg["conditions"]:
        p = src.get(cond)
        if not p or not Path(p).exists():
            par[cond] = "no stored reference on this machine"
            continue
        z = np.load(p)
        idx = {str(k): i for i, k in enumerate(z["keys"])}
        rb, rw, wi = z["ref_bag"], z["ref_win"], z["widx"]
        d_bag, d_win, wmis = [], [], 0
        for k in keys:
            u = np.load(ctx.root / "dose" / cond / f"{k}.npz")
            d_bag.append(float(np.max(np.abs(u["bag"][0] - rb[idx[k]]))))
            d_win.append(float(np.max(np.abs(u["win"][0] - rw[idx[k]]))))
            wmis += int(int(u["widx"]) != int(wi[idx[k]]))
        par[cond] = {"max_abs_bag_logit": max(d_bag), "median_max_abs_bag_logit": float(np.median(d_bag)),
                     "max_abs_win_logit": max(d_win), "widx_mismatch": wmis, "n": len(keys)}
    vals = [v["max_abs_bag_logit"] for v in par.values() if isinstance(v, dict)]
    par["passed"] = bool(vals) and max(vals) <= par["criterion_max_abs_bag_logit"] and \
        all(v["widx_mismatch"] == 0 for v in par.values() if isinstance(v, dict))
    FX.write_json(ctx.root / "parity.json", par)
    ctx.log(f"PARITY: {par}")
    return par


# --------------------------------------------------------------------------------------------------------------
# DOSE, fn models
# --------------------------------------------------------------------------------------------------------------

def fn_ckpts(ctx: DCtx, which: str = "dose") -> List[Dict[str, Any]]:
    pat = ctx.spec["ckpt"]
    ft_root = (ctx.cfg.get("ft_roots") or {}).get(ctx.profile)
    if which == "dose":
        seeds, cks = ctx.spec["seeds"], ctx.spec["checkpoints"]
    else:
        seeds, cks = ctx.spec["grad_seeds"], ["best_micro"]
    if getattr(ctx.args, "smoke_seeds", False):
        seeds = list(seeds)[:1]                     # smoke runs only (--tag smoke*, --limit)
    out = []
    for arm in ctx.spec["arms"]:
        for sd in seeds:
            for ck in cks:
                p = Path(str(pat).format(ft_root=ft_root, arm=arm, seed=sd, ck=ck))
                out.append({"arm": arm, "seed": int(sd), "ck": ck, "loss": "-", "path": p,
                            "label": f"{arm}__s{sd}__{ck}"})
    miss = [str(c["path"]) for c in out if not c["path"].exists()]
    if miss:
        raise Failure(f"{len(miss)} checkpoints missing, e.g. {miss[:2]}")
    return out


def _fn_rows(args) -> Tuple[str, str, np.ndarray, int]:
    """(key, cond, rows [V, n_window] float32, widx) for the window1 unit (process-pool worker)."""
    k, cond, ap, sr, edges, plant, plan, win_n = args
    from pamwsl.windows import make_grid

    x = FX.load_signal(ap, k, sr, cond, plant)
    mk = F.Masker(x, sr, edges)
    m = F.ScoreFnModel(lambda z: z, sr, {"window_s": win_n / sr, "unit": "window"}, ["x"], make_grid=make_grid)
    g = m.grid(x.size)
    widx = F.window_index(k, len(g))
    a, b = g[widx]
    rows = np.stack([DL.render(mk, p, k, slice(a, b)) for p in plan]).astype(np.float32)
    return k, cond, rows, widx


def stage_dose_fn(ctx: DCtx) -> None:
    from concurrent.futures import ProcessPoolExecutor

    from pamwsl.units import stop_requested

    pre = ctx.pre()
    _, val, _, _ = ctx.tables()
    keys = pre["keys"]
    ctx.guard(keys, "DOSE")
    paths = dict(zip(val["key"].astype(str), val["audio_path"].astype(str)))
    plan = DL.plan_public(ctx.plan())
    V = len(plan)
    cks = fn_ckpts(ctx, "dose")
    unit = ctx.spec["dose_unit"]
    conds = ctx.cfg["conditions"]
    nproc = int(os.environ.get("PAMWSL_DOSEXAI_PROCS", "8"))
    if unit == "window1":
        todo = [c for c in cks if not (ctx.root / "dose_fn" / f"{c['label']}.npz").exists()]
        if not todo:
            return
        Lw = int(round(float(ctx.spec["window_s"]) * ctx.sr))
        rows = np.empty((len(keys), len(conds), V, Lw), np.float32)
        widx = np.empty(len(keys), np.int64)
        jobs = [(k, c, paths[k], ctx.sr, ctx.edges.tolist(), ctx.plant_spec(), plan, Lw) for k in keys for c in conds]
        t0 = time.perf_counter()
        with ProcessPoolExecutor(nproc) as ex:
            for k, c, r, w in ex.map(_fn_rows, jobs):
                rows[keys.index(k), conds.index(c)] = r
                widx[keys.index(k)] = w
        ctx.log(f"DOSE fn: {rows.shape} rows built in {time.perf_counter() - t0:.0f}s ({nproc} processes)")
        for ck in todo:
            if stop_requested():
                raise SystemExit(75)
            model, _ = FX.load_fn_model(ctx, ck)
            t1 = time.perf_counter()
            Z = model._call(rows.reshape(-1, Lw)).reshape(len(keys), len(conds), V, -1)
            FX.atomic_npz(ctx.root / "dose_fn" / f"{ck['label']}.npz", Z=Z.astype(np.float32), widx=widx,
                          names=np.array([p["name"] for p in plan]), unit=unit)
            ctx.log(f"DOSE fn {ck['label']}: {Z.shape} in {time.perf_counter() - t1:.0f}s")
            del model
        return
    if unit != "recording":
        raise Failure(f"dose_unit {unit}")
    models = [FX.load_fn_model(ctx, ck)[0] for ck in cks]
    for k in keys:
        for cond in conds:
            out = ctx.root / "dose_fn_rec" / cond / f"{k}.npz"
            if out.exists():
                continue
            if stop_requested():
                raise SystemExit(75)
            t1 = time.perf_counter()
            x = FX.load_signal(paths[k], k, ctx.sr, cond, ctx.plant_spec())
            mk = F.Masker(x, ctx.sr, ctx.edges)
            waves = np.stack([DL.render(mk, p, k) for p in plan]).astype(np.float32)
            Z = np.stack([m.recording_logits(waves) for m in models])            # [ckpts, V, C]
            FX.atomic_npz(out, Z=Z.astype(np.float32), labels=np.array([c["label"] for c in cks]))
            ctx.log(f"DOSE fn {cond} {k}: {Z.shape} in {time.perf_counter() - t1:.0f}s")


# --------------------------------------------------------------------------------------------------------------
# frozen Perch, Flax trunk: FD validation and waveform Blur IG
# --------------------------------------------------------------------------------------------------------------

def flax_trunk():
    import ig_flax

    if os.environ.get("PAMWSL_DOSEXAI_FLAX_CPU") == "1":
        # the FD validation may run on CPU; ig_flax.trunk only refuses
        # non-GPU backends, the construction and weights (sha256-checked) are the same.
        import jax

        orig = jax.default_backend
        jax.default_backend = lambda: "gpu"
        try:
            return ig_flax.trunk(safe_sqrt=True)
        finally:
            jax.default_backend = orig
    return ig_flax.trunk(safe_sqrt=True)


def perch_fns(ctx: DCtx):
    """(jax, jnp, embed, fwd, batch_np): the standard construction of perch_tools, plus the trunk's embed function."""
    jax, jnp, embed = flax_trunk()

    def _fwd(a, xb, D):
        f = lambda a_: embed((xb + a_ @ D)[None])[0]  # noqa: E731  (the fixed freq_xai form)
        e, lin = jax.linearize(f, a)
        return e, jax.vmap(lin, in_axes=1, out_axes=1)(jnp.eye(a.shape[0], dtype=a.dtype))
    fwd = jax.jit(_fwd)
    embB = jax.jit(lambda X: embed(X))
    mb = int(ctx.cfg["fd"].get("batch", 65))

    def batch_np(W):
        return np.concatenate([np.asarray(embB(jnp.asarray(W[i:i + mb], jnp.float32)), np.float64)
                               for i in range(0, len(W), mb)])
    return jax, jnp, embed, fwd, batch_np


def perch_tools(ctx: DCtx):
    jax, jnp, _, fwd, batch_np = perch_fns(ctx)
    return jax, jnp, fwd, batch_np


def perch_batch_prec(jax, jnp, embed, mb: int, precision: Optional[str]):
    """batch_np of the Perch trunk with its own jit, traced and run inside fd_precision_ctx(precision)."""
    embP = jax.jit(lambda X: embed(X))

    def batch_np(W):
        with fd_precision_ctx(precision):
            return np.concatenate([np.asarray(embP(jnp.asarray(W[i:i + mb], jnp.float32)), np.float64)
                                   for i in range(0, len(W), mb)])
    return batch_np


def perch_fwd_prec(jax, jnp, embed, precision: Optional[str]):
    """The forward-mode Jacobian fwd of perch_fns with its own jit, traced and run inside fd_precision_ctx."""
    def _fwd(a, xb, D):
        f = lambda a_: embed((xb + a_ @ D)[None])[0]  # noqa: E731
        e, lin = jax.linearize(f, a)
        return e, jax.vmap(lin, in_axes=1, out_axes=1)(jnp.eye(a.shape[0], dtype=a.dtype))
    fj = jax.jit(_fwd)

    def fwd(a, xb, D):
        with fd_precision_ctx(precision):
            return fj(a, xb, D)
    return fwd


def perch_window(ctx: DCtx, path: str, k: str, cond: str):
    from pamwsl.perch import native_perch_batch

    x = FX.load_signal(path, k, ctx.sr, cond, ctx.plant_spec())
    batch, _, _, _ = native_perch_batch(x.astype(np.float32), ctx.sr, short_rule="tile")
    widx = F.window_index(k, len(batch))
    return widx, batch[widx].astype(np.float64)


def blur_segs(ctx: DCtx, w: np.ndarray):
    bc = ctx.cfg["blur"]["wave"]
    sb = DL.STFTBlur(w, ctx.sr, int(bc["nperseg"][str(ctx.sr)]), float(bc["overlap"]))
    sig = DL.blur_sigmas(float(bc["sigma_max_hz"]), int(bc["segments"]))
    pts, segs = DL.blur_segments_wave(sb, sig, ctx.edges)
    return sb, pts, segs


def stage_fdval(ctx: DCtx) -> None:
    """Frozen Perch: the same recordings through the existing autograd route (forward-mode Jacobian of the Flax
    trunk) and through central finite differences of the trunk's forward pass; band-gain IG / G x I (both baselines)
    and waveform Blur IG."""
    if ctx.model != "perch2n":
        raise Failure("FDVAL is the Perch validation of the finite-difference route")
    if ctx.fd_scheme is not None:
        return stage_fdval_scheme(ctx)
    pre = ctx.pre()
    _, val, _, _ = ctx.tables()
    paths = dict(zip(val["key"].astype(str), val["audio_path"].astype(str)))
    keys = pre["keys"][: int(ctx.cfg["fd"]["val_recordings"])]
    ctx.guard(keys, "FDVAL")
    hz = np.load(ctx.root / "heads.npz")
    Wall, ball = hz["W"].astype(np.float64), hz["b"].astype(np.float64)
    jax, jnp, fwd, batch_np = perch_tools(ctx)
    fdr = {"h_rel": float(ctx.cfg["fd"]["h_rel"])}
    tag = "cpu" if os.environ.get("PAMWSL_DOSEXAI_FLAX_CPU") == "1" else "gpu"
    outd = ctx.root / f"fdval_{tag}"
    gcfg = ctx.cfg["grad"]
    for k in keys:
        for cond in ctx.cfg["conditions"]:
            out = outd / cond / f"{k}.npz"
            if out.exists():
                continue
            t0 = time.perf_counter()
            widx, w = perch_window(ctx, paths[k], k, cond)
            res: Dict[str, Any] = {"widx": widx}
            for name, gi in FX.grad_inputs(ctx, w, k, cond).items():
                act = gi["active"]
                xb, D = gi["xb"], gi["D"][act]
                xb_j, D_j = jnp.asarray(xb, jnp.float32), jnp.asarray(D, jnp.float32)

                def ad(t, xb_j=xb_j, D_j=D_j, ka=len(act)):
                    e, J = fwd(jnp.full((ka,), float(t), jnp.float32), xb_j, D_j)
                    return DL.chain_heads(np.asarray(e, np.float64), np.asarray(J, np.float64), Wall, ball)
                fdg = DL.fd_grad_fn(batch_np, xb, D, fdr)

                def fd(t, fdg=fdg):
                    y, J, _ = fdg(t)
                    return DL.chain_heads(y, J, Wall, ball)
                for meth, fn in (("ad", ad), ("fd", fd)):
                    r = FX.run_gain_ig(ctx, fn, act, gcfg["baselines"][name])
                    res[f"{name}__{meth}__ig"] = r["ig"].astype(np.float32)
                    res[f"{name}__{meth}__gxi"] = r["gxi"].astype(np.float32)
                    res[f"{name}__{meth}__f1"] = r["f1"]
                res[f"{name}__active"] = act
            sb, pts, segs = blur_segs(ctx, w)

            def ad_seg(xj, Dj):
                e, J = fwd(jnp.full((ctx.K,), 0.5, jnp.float32), jnp.asarray(xj, jnp.float32), jnp.asarray(Dj, jnp.float32))
                return DL.chain_heads(np.asarray(e, np.float64), np.asarray(J, np.float64), Wall, ball)[1]

            def fd_seg(xj, Dj):
                y, J, _ = DL.fd_grad_fn(batch_np, xj, Dj, {"h_abs": float(ctx.cfg["fd"]["blur_h"])})(0.5)
                return DL.chain_heads(y, J, Wall, ball)[1]
            res["blur__ad__ig"] = DL.blur_ig_wave(ad_seg, segs).astype(np.float32)
            res["blur__fd__ig"] = DL.blur_ig_wave(fd_seg, segs).astype(np.float32)
            e_end = batch_np(np.stack([pts[-1], pts[0]]).astype(np.float32))
            res["blur__f1"] = F.heads_bag_logits(e_end[0:1], Wall, ball)
            res["blur__f0"] = F.heads_bag_logits(e_end[1:2], Wall, ball)
            res["blur__recon_err"] = sb.recon_err
            FX.atomic_npz(out, **res)
            ctx.log(f"FDVAL {cond} {k}: {time.perf_counter() - t0:.0f}s")
    fdval_report(ctx, outd, keys)


def stage_fdval_scheme(ctx: DCtx) -> None:
    """FDVAL with an FD scheme v2 (--fd-scheme): the same recordings, windows, baselines, nodes, heads, AD route
    and criterion as stage_fdval; only the FD approximation differs (step rule, order, precision of the FD forward
    passes). The AD route runs at the JAX default precision (unchanged), or, if the scheme sets ad_precision,
    the same forward-mode Jacobian traced and run at that precision (perch_fwd_prec).
    Output <root>/<scheme fdval_dir>[_cpu]/, never fdval_gpu."""
    sch = ctx.fd_scheme
    pre = ctx.pre()
    _, val, _, _ = ctx.tables()
    paths = dict(zip(val["key"].astype(str), val["audio_path"].astype(str)))
    keys = pre["keys"][: int(ctx.cfg["fd"]["val_recordings"])]
    ctx.guard(keys, "FDVAL")
    hz = np.load(ctx.root / "heads.npz")
    Wall, ball = hz["W"].astype(np.float64), hz["b"].astype(np.float64)
    jax, jnp, embed, fwd0, batch_np = perch_fns(ctx)
    batch_fd = batch_np if sch["precision"] == "default" else \
        perch_batch_prec(jax, jnp, embed, int(ctx.cfg["fd"].get("batch", 65)), sch["precision"])
    ad_prec = sch.get("ad_precision", "default")
    fwd = fwd0 if ad_prec == "default" else perch_fwd_prec(jax, jnp, embed, ad_prec)
    cpu = os.environ.get("PAMWSL_DOSEXAI_FLAX_CPU") == "1"
    outd = ctx.root / (sch["fdval_dir"] + ("_cpu" if cpu else ""))
    scheme_marker(outd, sch, "FDVAL")
    gcfg = ctx.cfg["grad"]
    ctx.log(f"FDVAL scheme {sch['name']} ({sch['approx_sha256'][:12]}): precision {sch['precision']}, AD precision "
            f"{ad_prec}, silence {sch['silence']}, pr_h {sch['pr_h']}, blur {sch['blur']} -> {outd}")
    for k in keys:
        for cond in ctx.cfg["conditions"]:
            out = outd / cond / f"{k}.npz"
            if out.exists():
                continue
            t0 = time.perf_counter()
            widx, w = perch_window(ctx, paths[k], k, cond)
            res: Dict[str, Any] = {"widx": widx, "fd_scheme_approx_sha256": sch["approx_sha256"],
                                   "ad_precision": ad_prec}
            for name, gi in FX.grad_inputs(ctx, w, k, cond).items():
                act = gi["active"]
                xb, D = gi["xb"], gi["D"][act]
                xb_j, D_j = jnp.asarray(xb, jnp.float32), jnp.asarray(D, jnp.float32)

                def ad(t, xb_j=xb_j, D_j=D_j, ka=len(act)):
                    e, J = fwd(jnp.full((ka,), float(t), jnp.float32), xb_j, D_j)
                    return DL.chain_heads(np.asarray(e, np.float64), np.asarray(J, np.float64), Wall, ball)
                fdg = DL.fd_grad_fn_rule(batch_fd, xb, D, sch[name])

                def fd(t, fdg=fdg):
                    y, J, _ = fdg(t)
                    return DL.chain_heads(y, J, Wall, ball)
                for meth, fn in (("ad", ad), ("fd", fd)):
                    r = FX.run_gain_ig(ctx, fn, act, gcfg["baselines"][name])
                    res[f"{name}__{meth}__ig"] = r["ig"].astype(np.float32)
                    res[f"{name}__{meth}__gxi"] = r["gxi"].astype(np.float32)
                    res[f"{name}__{meth}__f1"] = r["f1"]
                res[f"{name}__active"] = act
            sb, pts, segs = blur_segs(ctx, w)

            def ad_seg(xj, Dj):
                e, J = fwd(jnp.full((ctx.K,), 0.5, jnp.float32), jnp.asarray(xj, jnp.float32), jnp.asarray(Dj, jnp.float32))
                return DL.chain_heads(np.asarray(e, np.float64), np.asarray(J, np.float64), Wall, ball)[1]

            def fd_seg(xj, Dj):
                y, J, _ = DL.fd_grad_fn_rule(batch_fd, xj, Dj, sch["blur"])(0.5)
                return DL.chain_heads(y, J, Wall, ball)[1]
            res["blur__ad__ig"] = DL.blur_ig_wave(ad_seg, segs).astype(np.float32)
            res["blur__fd__ig"] = DL.blur_ig_wave(fd_seg, segs).astype(np.float32)
            e_end = batch_np(np.stack([pts[-1], pts[0]]).astype(np.float32))
            res["blur__f1"] = F.heads_bag_logits(e_end[0:1], Wall, ball)
            res["blur__f0"] = F.heads_bag_logits(e_end[1:2], Wall, ball)
            res["blur__recon_err"] = sb.recon_err
            # effect of the precision switch on the forward pass of this window (0 when precision is default)
            e_fd = batch_fd(w[None].astype(np.float32))
            res["fd_precision_dlogit"] = float(np.max(np.abs(F.heads_bag_logits(e_fd, Wall, ball)
                                                             - F.heads_bag_logits(e_end[0:1], Wall, ball))))
            FX.atomic_npz(out, **res)
            ctx.log(f"FDVAL {cond} {k}: {time.perf_counter() - t0:.0f}s (precision effect max dlogit "
                    f"{res['fd_precision_dlogit']:.2e})")
    fdval_report(ctx, outd, keys)


def fdval_report(ctx: DCtx, outd: Path, keys: List[str]) -> Dict[str, Any]:
    crit = ctx.cfg["fd"]["val_criterion"]
    rows, ok = [], True
    for meth in ("silence__ig", "silence__gxi", "pr_h__ig", "pr_h__gxi", "blur__ig"):
        A, Fd = [], []
        for k in keys:
            for cond in ctx.cfg["conditions"]:
                z = np.load(outd / cond / f"{k}.npz")
                a = z[meth.replace("__", "__ad__", 1)] if meth != "blur__ig" else z["blur__ad__ig"]
                f = z[meth.replace("__", "__fd__", 1)] if meth != "blur__ig" else z["blur__fd__ig"]
                A.append(a)
                Fd.append(f)
        A, Fd = np.concatenate(A, 0), np.concatenate(Fd, 0)                 # [units * outputs, K]
        act = np.where(np.abs(A).max(0) > 0)[0]
        ag = DL.agreement(A[:, act], Fd[:, act])
        big = float(np.max(ag["max_abs_ad"]))
        for j, k in enumerate(act):
            r = {"method": meth, "band": int(k), "lo_hz": ctx.bands_hz[k][0], "corr": ag["corr"][j],
                 "nmax_err": ag["nmax_err"][j], "med_rel_err": ag["med_rel_err"][j], "max_abs_ad": ag["max_abs_ad"][j],
                 "size_rel": ag["max_abs_ad"][j] / big}
            r["gated"] = bool(r["size_rel"] >= float(crit["gate_size_rel"]))
            r["pass"] = bool(r["corr"] >= float(crit["corr_min"]) and r["nmax_err"] <= float(crit["nmax_err_max"]))
            if r["gated"]:
                ok &= r["pass"]
            rows.append(r)
        rows.append({"method": meth, "band": "all", "corr": ag["corr_all"],
                     "nmax_err": float(np.max(np.abs(Fd[:, act] - A[:, act])) / np.max(np.abs(A[:, act])))})
    df = pd.DataFrame(rows)
    df.to_csv(outd / "fd_agreement.csv", index=False)
    g = df[(df.band != "all") & (df.gated == True)]  # noqa: E712
    summ = {"passed": bool(ok), "criterion": crit, "n_recordings": len(keys), "dir": str(outd),
            "worst_corr_gated": float(g["corr"].min()), "worst_nmax_err_gated": float(g["nmax_err"].max()),
            "n_bands_gated": int(len(g)), "n_bands_failed_gated": int((~g["pass"].astype(bool)).sum()),
            "per_method": {m: {"corr_all": float(d[d.band == "all"]["corr"].iloc[0]),
                               "nmax_err_all": float(d[d.band == "all"]["nmax_err"].iloc[0])}
                           for m, d in df.groupby("method")}}
    FX.write_json(outd / "fd_agreement.json", summ)
    ctx.log(f"FDVAL agreement: {summ}")
    return summ


def stage_pgrad(ctx: DCtx) -> None:
    """Frozen Perch: waveform Blur IG through the Flax trunk (forward-mode JVPs per segment), all recordings."""
    from pamwsl.units import stop_requested

    pre = ctx.pre()
    _, val, _, _ = ctx.tables()
    paths = dict(zip(val["key"].astype(str), val["audio_path"].astype(str)))
    keys = ctx.shard_keys(pre["keys"])
    ctx.guard(keys, "PGRAD")
    hz = np.load(ctx.root / "heads.npz")
    Wall, ball = hz["W"].astype(np.float64), hz["b"].astype(np.float64)
    extra = ctx.root / "heads_extra.npz"
    jax, jnp, fwd, batch_np = perch_tools(ctx)
    for k in keys:
        for cond in ctx.cfg["conditions"]:
            out = ctx.root / "grad" / cond / f"{k}.npz"
            if out.exists():
                continue
            if stop_requested():
                raise SystemExit(75)
            t0 = time.perf_counter()
            widx, w = perch_window(ctx, paths[k], k, cond)
            sb, pts, segs = blur_segs(ctx, w)
            Js = []

            def seg_J(xj, Dj):
                e, J = fwd(jnp.full((ctx.K,), 0.5, jnp.float32), jnp.asarray(xj, jnp.float32), jnp.asarray(Dj, jnp.float32))
                e, J = np.asarray(e, np.float64), np.asarray(J, np.float64)
                Js.append((e, J))
                return DL.chain_heads(e, J, Wall, ball)[1]
            ig = DL.blur_ig_wave(seg_J, segs)
            e_end = batch_np(np.stack([pts[-1], pts[0]]).astype(np.float32))
            res = {"widx": widx, "blur_wave__ig": ig.astype(np.float32),
                   "blur_wave__f1": F.heads_bag_logits(e_end[0:1], Wall, ball),
                   "blur_wave__f0": F.heads_bag_logits(e_end[1:2], Wall, ball), "recon_err": sb.recon_err,
                   "e_end": e_end.astype(np.float32)}
            if extra.exists():          # the same Jacobians through the GPU-server-trained heads (a linear re-read)
                hx = np.load(extra)
                Wx, bx = hx["W"].astype(np.float64), hx["b"].astype(np.float64)
                res["x_blur_wave__ig"] = np.sum([DL.chain_heads(e, J, Wx, bx)[1] for e, J in Js], 0).astype(np.float32)
                res["x_blur_wave__f1"] = F.heads_bag_logits(e_end[0:1], Wx, bx)
                res["x_blur_wave__f0"] = F.heads_bag_logits(e_end[1:2], Wx, bx)
            FX.atomic_npz(out, **res)
            ctx.log(f"PGRAD {cond} {k}: {time.perf_counter() - t0:.0f}s")


# --------------------------------------------------------------------------------------------------------------
# FDGRAD: finite-difference band-gain IG / G x I / waveform Blur IG (BirdNET pool, or a fn model in-process)
# --------------------------------------------------------------------------------------------------------------

def fd_unit_compute(batch_fn, w: np.ndarray, sr: int, edges, key: str, cond: str, cfg: Dict[str, Any],
                    head_chain) -> Dict[str, Any]:
    """All finite-difference methods on one window w. head_chain(y [O'], J [O', Ka]) -> (z [O], g [O, Ka])."""
    if cfg.get("fd_scheme") is not None:
        return fd_unit_compute_scheme(batch_fn, w, sr, edges, key, cond, cfg, head_chain)
    K = len(edges)
    res: Dict[str, Any] = {}
    fdr = {"h_rel": float(cfg["fd"]["h_rel"])}
    for name, bc in cfg["grad"]["baselines"].items():
        if name == "silence":
            xb = np.zeros_like(w)
        elif name == "pr_h":
            xb = F.pr_h_baseline(w, sr, edges, B.seed_of(cfg["grad"]["pr_seed_tag"], key, cond))
        else:
            raise ValueError(name)
        D = F.band_components(w, sr, edges, base=xb)
        amp = np.abs(D).max(1)
        act = np.where(amp > 1e-12 * max(float(amp.max()), 1e-30))[0]
        fdg = DL.fd_grad_fn(batch_fn, xb, D[act], fdr)

        def full(t, fdg=fdg, act=act):
            y, J, _ = fdg(t)
            z, g = head_chain(y, J)
            G = np.zeros((g.shape[0], K))
            G[:, act] = g
            return z, G
        r = F.ig_gain_path(full, bc["quadrature"], int(bc["nodes"]), float(bc.get("t_min", 1e-6)))
        y0 = np.asarray(batch_fn(xb[None].astype(np.float32)), np.float64)[0]
        z0, _ = head_chain(y0, np.zeros((y0.size, 1)))
        res.update({f"{name}__ig": r["ig"].astype(np.float32), f"{name}__gxi": r["gxi"].astype(np.float32),
                    f"{name}__f1": r["f1"], f"{name}__f0": z0, f"{name}__active": act})
    bcw = cfg["blur"]["wave"]
    sb = DL.STFTBlur(w, sr, int(bcw["nperseg"][str(sr)]), float(bcw["overlap"]))
    pts, segs = DL.blur_segments_wave(sb, DL.blur_sigmas(float(bcw["sigma_max_hz"]), int(bcw["segments"])), edges)

    def seg(xj, Dj):
        y, J, _ = DL.fd_grad_fn(batch_fn, xj, Dj, {"h_abs": float(cfg["fd"]["blur_h"])})(0.5)
        return head_chain(y, J)[1]
    res["blur_wave__ig"] = DL.blur_ig_wave(seg, segs).astype(np.float32)
    ye = np.asarray(batch_fn(np.stack([pts[-1], pts[0]]).astype(np.float32)), np.float64)
    res["blur_wave__f1"] = head_chain(ye[0], np.zeros((ye.shape[1], 1)))[0]
    res["blur_wave__f0"] = head_chain(ye[1], np.zeros((ye.shape[1], 1)))[0]
    res["recon_err"] = sb.recon_err
    return res


def fd_unit_compute_scheme(batch_fn, w: np.ndarray, sr: int, edges, key: str, cond: str, cfg: Dict[str, Any],
                           head_chain) -> Dict[str, Any]:
    """fd_unit_compute with the FD scheme v2 cfg['fd_scheme']: per-baseline step rule and order, blur rule, and the
    FD forward passes inside fd_precision_ctx(precision). Values that are not finite differences (f0, f1 of the
    blur path) use the same batch function, so the whole unit has one precision."""
    sch = cfg["fd_scheme"]

    def bf(Wv):
        with fd_precision_ctx(sch["precision"]):
            return batch_fn(Wv)
    K = len(edges)
    res: Dict[str, Any] = {"fd_scheme_approx_sha256": sch["approx_sha256"]}
    for name, bc in cfg["grad"]["baselines"].items():
        if name == "silence":
            xb = np.zeros_like(w)
        elif name == "pr_h":
            xb = F.pr_h_baseline(w, sr, edges, B.seed_of(cfg["grad"]["pr_seed_tag"], key, cond))
        else:
            raise ValueError(name)
        D = F.band_components(w, sr, edges, base=xb)
        amp = np.abs(D).max(1)
        act = np.where(amp > 1e-12 * max(float(amp.max()), 1e-30))[0]
        fdg = DL.fd_grad_fn_rule(bf, xb, D[act], sch[name])

        def full(t, fdg=fdg, act=act):
            y, J, _ = fdg(t)
            z, g = head_chain(y, J)
            G = np.zeros((g.shape[0], K))
            G[:, act] = g
            return z, G
        r = F.ig_gain_path(full, bc["quadrature"], int(bc["nodes"]), float(bc.get("t_min", 1e-6)))
        y0 = np.asarray(bf(xb[None].astype(np.float32)), np.float64)[0]
        z0, _ = head_chain(y0, np.zeros((y0.size, 1)))
        res.update({f"{name}__ig": r["ig"].astype(np.float32), f"{name}__gxi": r["gxi"].astype(np.float32),
                    f"{name}__f1": r["f1"], f"{name}__f0": z0, f"{name}__active": act})
    bcw = cfg["blur"]["wave"]
    sb = DL.STFTBlur(w, sr, int(bcw["nperseg"][str(sr)]), float(bcw["overlap"]))
    pts, segs = DL.blur_segments_wave(sb, DL.blur_sigmas(float(bcw["sigma_max_hz"]), int(bcw["segments"])), edges)

    def seg(xj, Dj):
        y, J, _ = DL.fd_grad_fn_rule(bf, xj, Dj, sch["blur"])(0.5)
        return head_chain(y, J)[1]
    res["blur_wave__ig"] = DL.blur_ig_wave(seg, segs).astype(np.float32)
    ye = np.asarray(bf(np.stack([pts[-1], pts[0]]).astype(np.float32)), np.float64)
    res["blur_wave__f1"] = head_chain(ye[0], np.zeros((ye.shape[1], 1)))[0]
    res["blur_wave__f0"] = head_chain(ye[1], np.zeros((ye.shape[1], 1)))[0]
    res["recon_err"] = sb.recon_err
    return res


def fd_gate(ctx: DCtx) -> Optional[str]:
    """The FD validation file FDGRAD requires: config fd.validation_file (default scheme) or the --fd-scheme file's
    validation_file, whose folder must carry FD_SCHEME.json of the same FD approximation. Refuses unless passed."""
    sch = ctx.fd_scheme
    if sch is None:
        gate = ctx.cfg["fd"].get("validation_file", {}).get(ctx.profile)
    else:
        gate = sch["validation_file"].get(ctx.profile)
        if not gate:
            raise Failure(f"FD scheme {sch['name']}: no validation_file for profile {ctx.profile}")
    if getattr(ctx.args, "smoke_no_gate", False):
        return None                     # smoke runs only (own folder): the code path is tested before validation
    if gate:
        g = json.loads(Path(gate).read_text(encoding="utf-8")) if Path(gate).exists() else None
        if not g or not g.get("passed"):
            raise Failure(f"FD validation {gate} missing or not passed: FD gradients are not run")
        if sch is not None:
            mk = Path(gate).parent / "FD_SCHEME.json"
            m = json.loads(mk.read_text(encoding="utf-8")) if mk.exists() else {}
            if m.get("approx_sha256") != sch["approx_sha256"]:
                raise Failure(f"FD validation {gate} was not run with FD scheme {sch['name']} "
                              f"({sch['approx_sha256'][:12]} vs {str(m.get('approx_sha256'))[:12]})")
    return gate


def fdgrad_unit(task: Dict[str, Any]) -> Dict[str, Any]:
    """BirdNET worker: one (recording, condition)."""
    import torch

    import pamwsl.birdnet as bn
    from pamwsl.audio import birdnet_batch

    t0 = time.perf_counter()
    out = Path(task["out"])
    if out.exists():
        return {"key": task["key"], "skipped": True}
    emb = bn._WORKER_EMBEDDER
    key, sr = task["key"], int(task["sr"])
    x = FX.load_signal(task["audio_path"], key, sr, task["cond"], task["plant"])
    batch, _, _ = birdnet_batch(torch.from_numpy(np.ascontiguousarray(x, np.float32)).reshape(1, -1), sr)
    widx = F.window_index(key, len(batch))
    w = batch[widx].astype(np.float64)
    Wall, ball = FX._heads_cached(task["heads"])

    def batch_fn(Wv):
        return np.asarray(emb.embed(np.ascontiguousarray(Wv, np.float32)), np.float64)

    def head_chain(y, J):
        return DL.chain_heads(y, J, Wall, ball)
    res = fd_unit_compute(batch_fn, w, sr, task["edges"], key, task["cond"], task["cfg"], head_chain)
    res["widx"] = widx
    FX.atomic_npz(out, **res)
    return {"key": key, "cond": task["cond"], "seconds": time.perf_counter() - t0}


def stage_fdgrad(ctx: DCtx) -> None:
    pre = ctx.pre()
    _, val, _, _ = ctx.tables()
    paths = dict(zip(val["key"].astype(str), val["audio_path"].astype(str)))
    keys = ctx.shard_keys(pre["keys"])
    ctx.guard(keys, "FDGRAD")
    fd_gate(ctx)
    cfg = {"fd": ctx.cfg["fd"], "grad": ctx.cfg["grad"], "blur": ctx.cfg["blur"]}
    if ctx.fd_scheme is not None:       # FD scheme v2: recorded per folder (one approximation per folder)
        cfg["fd_scheme"] = ctx.fd_scheme
        ctx.log(f"FDGRAD with FD scheme {ctx.fd_scheme['name']} ({ctx.fd_scheme['approx_sha256'][:12]})")
    scheme_marker(ctx.root / ("fdgrad" if ctx.model == "birdnet" else "fdgrad_fn"), ctx.fd_scheme, "FDGRAD")
    if ctx.model == "birdnet":
        from pamwsl.birdnet import init_extract_worker
        from pamwsl.units import run_pool

        tasks = [{"key": k, "cond": c, "audio_path": paths[k], "sr": ctx.sr, "edges": ctx.edges.tolist(),
                  "plant": ctx.plant_spec(), "heads": str(ctx.root / "heads.npz"), "cfg": cfg,
                  "out": str(ctx.root / "fdgrad" / c / f"{k}.npz")}
                 for k in keys for c in ctx.cfg["conditions"] if not (ctx.root / "fdgrad" / c / f"{k}.npz").exists()]
        workers = int(os.environ.get("PAMWSL_DOSEXAI_WORKERS", ctx.cfg["frozen"]["workers"][ctx.model]))
        ctx.log(f"FDGRAD BirdNET: {len(tasks)} units, workers {workers}")
        t0 = time.perf_counter()
        oc = run_pool(fdgrad_unit, tasks, workers=workers, initializer=init_extract_worker,
                      initargs=pool_initargs(ctx), log=ctx.log)
        for o in oc:
            if not o.ok:
                ctx.failures.append(f"FDGRAD:{tasks[o.index]['key']}")
                ctx.log(f"FDGRAD {tasks[o.index]['key']} FAILED:\n{o.error}")
        ctx.log(f"FDGRAD: {len(oc)} units in {time.perf_counter() - t0:.0f}s")
        return
    if ctx.kind != "fn":
        raise Failure("FDGRAD: birdnet or a fn model")
    from pamwsl.units import stop_requested

    for ck in fn_ckpts(ctx, "grad"):
        todo = [(k, c) for k in keys for c in ctx.cfg["conditions"]
                if not (ctx.root / "fdgrad_fn" / ck["label"] / c / f"{k}.npz").exists()]
        if not todo:
            continue
        model, _ = FX.load_fn_model(ctx, ck)

        def batch_fn(Wv, model=model):
            return model._call(np.asarray(Wv, np.float32))

        def head_chain(y, J):
            return y, J
        t0 = time.perf_counter()
        for k, cond in todo:
            if stop_requested():
                raise SystemExit(75)
            x = FX.load_signal(paths[k], k, ctx.sr, cond, ctx.plant_spec())
            g = model.grid(x.size)
            widx = F.window_index(k, len(g))
            w = x[g[widx][0]:g[widx][1]]
            res = fd_unit_compute(batch_fn, w, ctx.sr, ctx.edges.tolist(), k, cond, cfg, head_chain)
            res["widx"] = widx
            FX.atomic_npz(ctx.root / "fdgrad_fn" / ck["label"] / cond / f"{k}.npz", **res)
        ctx.log(f"FDGRAD {ck['label']}: {len(todo)} units in {time.perf_counter() - t0:.0f}s")
        del model


# --------------------------------------------------------------------------------------------------------------
# BLUR (fn models)
# --------------------------------------------------------------------------------------------------------------

def stage_blur(ctx: DCtx) -> None:
    from pamwsl.units import stop_requested

    if ctx.kind != "fn":
        raise Failure("BLUR is for fn models (frozen Perch: PGRAD; BirdNET: FDGRAD)")
    pre = ctx.pre()
    _, val, _, _ = ctx.tables()
    paths = dict(zip(val["key"].astype(str), val["audio_path"].astype(str)))
    keys = ctx.shard_keys(pre["keys"])
    ctx.guard(keys, "BLUR")
    bs = ctx.cfg["blur"]["spec"]
    sig_rows = DL.blur_sigmas(float(bs["sigma_max_rows"]), int(bs["segments"]))
    fp = ctx.root / "blur_feasibility.json"
    feas = json.loads(fp.read_text(encoding="utf-8")) if fp.exists() else {}
    for ck in fn_ckpts(ctx, "grad"):
        todo = [(k, c) for k in keys for c in ctx.cfg["conditions"]
                if not (ctx.root / "blur_fn" / ck["label"] / c / f"{k}.npz").exists()]
        if not todo:
            continue
        model, h = FX.load_fn_model(ctx, ck)
        L = int(round(model.window_s * ctx.sr))
        tools, why = FX.fn_grad_tools(ctx, model, h, L)
        feas[ck["label"]] = {"spec_blur": tools["spec"] is not None, "wave_blur": tools["gain"] is not None,
                             "reasons": why}
        FX.write_json(fp, feas)
        t0 = time.perf_counter()
        for k, cond in todo:
            if stop_requested():
                raise SystemExit(75)
            x = FX.load_signal(paths[k], k, ctx.sr, cond, ctx.plant_spec())
            g = model.grid(x.size)
            widx = F.window_index(k, len(g))
            xu = x[g[widx][0]:g[widx][1]]
            res: Dict[str, Any] = {"widx": widx}
            st = tools["spec"]
            if st is not None:
                s1, _ = FX.spec_tensors(st, xu, xu)
                s1n = np.asarray(s1.detach().cpu().numpy() if hasattr(s1, "detach") else s1, np.float64)
                pts = DL.mel_blur_points(s1n, st["ra"], sig_rows)
                if st["framework"] == "jax":
                    r = DL.path_ig_jax(st["fn"], pts, order=model.order)
                else:
                    r = DL.path_ig_torch(st["fn"], pts, order=model.order, device=h.get("device", "cpu"))
                res.update({"blur_spec__ig": F.spec_band_sums(st["A"], r["ig"], st["ra"]),
                            "blur_spec__f1": r["f1"], "blur_spec__f0": r["f0"]})
            if tools["gain"] is not None:
                sb, ptsw, segs = blur_segs(ctx, xu)
                res["blur_wave__ig"] = DL.blur_ig_wave(lambda xj, Dj: tools["gain"](xj, Dj)(0.5)[1], segs)
                ye = model._call(np.stack([ptsw[-1], ptsw[0]]).astype(np.float32))
                res["blur_wave__f1"], res["blur_wave__f0"] = ye[0], ye[1]
                res["recon_err"] = sb.recon_err
            FX.atomic_npz(ctx.root / "blur_fn" / ck["label"] / cond / f"{k}.npz", **res)
        ctx.log(f"BLUR {ck['label']}: {len(todo)} units in {time.perf_counter() - t0:.0f}s")
        del model, h


# --------------------------------------------------------------------------------------------------------------
# ANALYZE
# --------------------------------------------------------------------------------------------------------------

class HGroups:
    """Seed-averaged groups (arm, loss, ck) over a member list (heads or checkpoints); the interface of FX.Groups."""

    def __init__(self, meta: List[Dict[str, Any]]) -> None:
        self.items: List[Dict[str, Any]] = []
        for j, h in enumerate(meta):
            lab = (h["arm"], h.get("loss", "-"), h["ck"])
            g = next((x for x in self.items if x["key"] == lab), None)
            if g is None:
                g = {"key": lab, "arm": h["arm"], "loss": h.get("loss", "-"), "ck": h["ck"], "members": []}
                self.items.append(g)
            g["members"].append(j)

    def average(self, Z: np.ndarray, axis: int) -> np.ndarray:
        return np.stack([np.take(Z, g["members"], axis=axis).mean(axis) for g in self.items], axis)

    def find(self, arm: str, loss: str, ck: str) -> Optional[int]:
        for i, g in enumerate(self.items):
            if g["arm"] == arm and g["loss"] == loss and g["ck"] == ck:
                return i
        return None


def stat_rows(q: np.ndarray, keep, planted) -> Dict[str, np.ndarray]:
    """q [n, C] -> {'mean_kept': [n], 'planted_minus_nonplanted': [n]}"""
    return {"mean_kept": q[:, keep].mean(1), "planted_minus_nonplanted": F.planted_contrast(q, keep, planted)}


def load_dose_sets(ctx: DCtx, pre) -> List[Dict[str, Any]]:
    """[{'head_set', 'unit', 'Z': {cond: [n, V, G, C]}, 'groups'}] (seed-averaged)."""
    keys, conds = pre["keys"], ctx.cfg["conditions"]
    sets = []
    if ctx.kind == "frozen":
        meta = json.loads((ctx.root / "heads.json").read_text(encoding="utf-8"))
        g = HGroups(meta)
        zs = {c: [np.load(ctx.root / "dose" / c / f"{k}.npz") for k in keys] for c in conds}
        for u in ("bag", "win"):
            Z = {c: g.average(np.stack([z[u] for z in zs[c]]).astype(np.float64).reshape(len(keys), -1, len(meta), ctx.C), 2)
                 for c in conds}
            sets.append({"head_set": "stored_u1", "unit": "recording" if u == "bag" else "window1", "Z": Z, "groups": g})
        xp = ctx.root / "heads_extra.npz"
        if xp.exists() and "emb" in zs[conds[0]][0].files:
            hx = np.load(xp)
            mx = json.loads((ctx.root / "heads_extra.json").read_text(encoding="utf-8"))
            gx = HGroups(mx)
            Wx, bx = hx["W"].astype(np.float64), hx["b"].astype(np.float64)
            for u in ("bag", "win"):
                Z = {}
                for c in conds:
                    arr = []
                    for z in zs[c]:
                        E = z["emb"].astype(np.float64)                        # [V, W, D]
                        wi = int(z["widx"])
                        arr.append(F.heads_bag_logits(E if u == "bag" else E[:, wi:wi + 1], Wx, bx))
                    Z[c] = gx.average(np.stack(arr).reshape(len(keys), -1, len(mx), ctx.C), 2)
                sets.append({"head_set": pre.get("extra_heads", {}).get("name", "extra"),
                             "unit": "recording" if u == "bag" else "window1", "Z": Z, "groups": gx})
        return sets
    cks = fn_ckpts(ctx, "dose")
    g = HGroups(cks)
    if ctx.spec["dose_unit"] == "window1":
        Zs = np.stack([np.load(ctx.root / "dose_fn" / f"{c['label']}.npz")["Z"] for c in cks], 3)   # n, cond, V, ck, C
    else:
        Zs = np.stack([np.stack([np.load(ctx.root / "dose_fn_rec" / c / f"{k}.npz")["Z"] for k in keys])
                       for c in conds], 1)                                                    # n, cond, ck, V, C
        Zs = Zs.transpose(0, 1, 3, 2, 4)
    Z = {c: g.average(Zs[:, i].astype(np.float64), 2) for i, c in enumerate(conds)}
    sets.append({"head_set": "fn", "unit": ctx.spec["dose_unit"], "Z": Z, "groups": g})
    return sets


def analyze_dose(ctx: DCtx, pre, D, out: Path) -> Dict[str, Any]:
    plan = pre["plan"]
    names = [p["name"] for p in plan]
    levels = ctx.levels
    bw, keep, planted = D["bw"], D["keep"], D["planted"]
    gains = np.array([DL.level_gain(L) for L in levels])
    curves, ice, mono, fills, shap = [], [], [], [], []
    for S in load_dose_sets(ctx, pre):
        g = S["groups"]
        units = [(i, it["arm"], it["loss"], it["ck"]) for i, it in enumerate(g.items)]
        series = []                                     # (label dict, getter of [n, V, C])
        for i, arm, loss, ck in units:
            series.append(({"arm": arm, "contrast": "-", "loss": loss, "ck": ck}, i, None))
        for a1, a2 in ctx.cfg["pairs"]:
            for i, arm, loss, ck in units:
                if arm != a1:
                    continue
                j = g.find(a2, loss, ck)
                if j is not None:
                    series.append(({"arm": "-", "contrast": f"{a1}-{a2}", "loss": loss, "ck": ck}, i, j))
        for cond, Zc in S["Z"].items():
            for lab, i, j in series:
                drop_all = Zc[:, :1, :, :] - Zc                                     # [n, V, G, C] drop vs ref
                dq = drop_all[:, :, i, :] if j is None else drop_all[:, :, i, :] - drop_all[:, :, j, :]
                base = {"model": ctx.model, "head_set": S["head_set"], "unit": S["unit"], "cond": cond, **lab}
                for band in ctx.dcfg["groups"]:
                    idx = DL.dose_index(plan, band, levels)
                    extra = [(f"{fl}", names.index(f"{fl}:{band}")) for fl in ctx.dcfg["fills"]]
                    per_level = []
                    for L, v in [(DL.level_label(L), v) for L, v in zip(levels, idx)] + extra:
                        st = stat_rows(dq[:, v, :], keep, planted)
                        for nm, q in st.items():
                            pt, bt = F.boot_mean(q, bw)
                            lo, hi = F.ci(bt)
                            curves.append({**base, "band": band, "level_db": L, "stat": nm, "est": pt, "lo": lo, "hi": hi})
                            if not L.startswith("fill") and lab["loss"] in ("bce", "-"):
                                for r, val_ in enumerate(q):
                                    ice.append((ctx.model, S["head_set"], S["unit"], cond, lab["arm"], lab["contrast"],
                                                lab["loss"], lab["ck"], band, L, nm, r, float(val_)))
                        if not L.startswith("fill"):
                            per_level.append(st)
                    # monotonicity: score (= - drop) vs gain, per recording
                    for nm in ("mean_kept", "planted_minus_nonplanted"):
                        Y = -np.stack([pl[nm] for pl in per_level], 1)                  # [n, L]
                        rho = DL.spearman_rows(gains, Y)
                        ok = ~np.isnan(rho)
                        mono.append({**base, "band": band, "stat": nm, "n": int(ok.sum()),
                                     "rho_median": float(np.nanmedian(rho)) if ok.any() else np.nan,
                                     "rho_q25": float(np.nanquantile(rho, 0.25)) if ok.any() else np.nan,
                                     "rho_q75": float(np.nanquantile(rho, 0.75)) if ok.any() else np.nan,
                                     "frac_rho_ge_0.8": float(np.mean(rho[ok] >= 0.8)) if ok.any() else np.nan,
                                     "frac_rho_le_-0.8": float(np.mean(rho[ok] <= -0.8)) if ok.any() else np.nan,
                                     "frac_exact_monotone": float(np.mean(np.abs(rho[ok]) >= 1 - 1e-12)) if ok.any() else np.nan})
                    # zero vs fills, per recording sign agreement with zeroing
                    z0 = stat_rows(dq[:, idx[-1], :], keep, planted)
                    for fl, v in extra:
                        sf = stat_rows(dq[:, v, :], keep, planted)
                        for nm in sf:
                            d = sf[nm] - z0[nm]
                            pt, bt = F.boot_mean(d, bw)
                            lo, hi = F.ci(bt)
                            fills.append({**base, "band": band, "fill": fl, "stat": nm, "fill_minus_zero": pt,
                                          "lo": lo, "hi": hi})
                if "shap5_00" in names:
                    rows5 = [0 if m == 31 else names.index(f"shap5_{m:02d}") for m in range(32)]   # 31 = all kept
                    sc = Zc[:, :, i, :] if j is None else Zc[:, :, i, :] - Zc[:, :, j, :]          # [n, V, C]
                    phi = DL.shapley5(np.stack([sc[:, r, :] for r in rows5]))                    # [5, n, C]
                    for b5 in range(5):
                        for nm, q in stat_rows(phi[b5], keep, planted).items():
                            pt, bt = F.boot_mean(q, bw)
                            lo, hi = F.ci(bt)
                            shap.append({**base, "shap_band": b5, "lo_hz": ctx.dcfg["shap5_edges_hz"][b5],
                                         "stat": nm, "est": pt, "lo": lo, "hi": hi})
    cv = pd.DataFrame(curves)
    cv.to_csv(out / "dose_curves.csv", index=False)
    pd.DataFrame(ice, columns=["model", "head_set", "unit", "cond", "arm", "contrast", "loss", "ck", "band",
                               "level_db", "stat", "rec", "value"]).to_csv(out / "dose_ice.csv.gz", index=False)
    pd.DataFrame(mono).to_csv(out / "dose_monotonicity.csv", index=False)
    pd.DataFrame(fills).to_csv(out / "fill_vs_zero.csv", index=False)
    if shap:
        pd.DataFrame(shap).to_csv(out / "shapley5.csv", index=False)
    # positive control of the dose read-out (rule P)
    flags = []
    ck0 = ["best_micro"]
    q = cv[(cv.cond == "cue") & (cv.stat == "planted_minus_nonplanted") & (cv.ck.isin(ck0))
           & (cv.band.isin(["plant", "H"])) & (((cv.arm == ctx.cfg["pc_arm"]) & (cv.contrast == "-"))
                                                | (cv.contrast == f"{ctx.cfg['pc_arm']}-bm10"))
           & (cv.loss.isin(["bce", "-"]))]
    for (hs, unit, band, arm, con), d in q.groupby(["head_set", "unit", "band", "arm", "contrast"]):
        d = d.set_index("level_db")
        f = {"head_set": hs, "unit": unit, "band": band, "arm": arm, "contrast": con}
        for L in ("-10", "-20", "-inf"):
            f[f"est_{L}"], f[f"lo_{L}"] = float(d.loc[L, "est"]), float(d.loc[L, "lo"])
        f["pass"] = bool(f["lo_-20"] > 0 and f["lo_-inf"] > 0)
        flags.append(f)
    pd.DataFrame(flags).to_csv(out / "dose_positive_control.csv", index=False)
    return {"positive_control": flags}


def load_igtype(ctx: DCtx, pre) -> Dict[Tuple[str, str, str], Dict[str, Any]]:
    """{(head_set, method, baseline): {'A': {cond: [n, K, G, C]}, 'f1', 'f0', 'ig_sum', 'groups'}}"""
    keys, conds = pre["keys"], ctx.cfg["conditions"]
    out: Dict[Tuple[str, str, str], Dict[str, Any]] = {}

    def put(hs, meth, bl, cond, A, f1, f0, groups, ig_raw):
        r = out.setdefault((hs, meth, bl), {"A": {}, "comp": [], "groups": groups})
        r["A"][cond] = A
        if f1 is not None:
            rel, _ = F.completeness(ig_raw, f1, f0, float(ctx.cfg["grad"]["completeness_floor"]))
            r["comp"].append(rel.ravel())

    if ctx.kind == "frozen":
        meta = json.loads((ctx.root / "heads.json").read_text(encoding="utf-8"))
        g = HGroups(meta)
        H = len(meta)
        for sub, specs in (("fdgrad", [("silence", "ig"), ("silence", "gxi"), ("pr_h", "ig"), ("pr_h", "gxi"),
                                       ("blur_wave", "ig")]),
                           ("grad", [("blur_wave", "ig"), ("x_blur_wave", "ig")])):
            for cond in conds:
                files = [ctx.root / sub / cond / f"{k}.npz" for k in keys]
                if not all(f.exists() for f in files):
                    continue
                zs = [np.load(f) for f in files]
                for bl, kind in specs:
                    if f"{bl}__{kind}" not in zs[0].files:
                        continue
                    gg, hs, nH = g, "stored_u1", H
                    if bl.startswith("x_"):
                        mx = json.loads((ctx.root / "heads_extra.json").read_text(encoding="utf-8"))
                        gg, hs, nH = HGroups(mx), pre.get("extra_heads", {}).get("name", "extra"), len(mx)
                    A = np.stack([z[f"{bl}__{kind}"] for z in zs]).astype(np.float64)          # [n, H*C, K]
                    A4 = A.reshape(len(keys), nH, ctx.C, ctx.K)
                    Ag = gg.average(A4, 1).transpose(0, 3, 1, 2)
                    meth = ("fd_" if sub == "fdgrad" else "") + (f"{kind}_gain_{bl}" if not bl.endswith("blur_wave")
                                                                  else "blurig_wave")
                    f1 = np.stack([z[f"{bl}__f1"] for z in zs]) if kind == "ig" else None
                    f0 = np.stack([z[f"{bl}__f0"] for z in zs]) if kind == "ig" else None
                    put(hs, meth, bl.replace("x_", ""), cond, Ag, f1, f0, gg, A)
        return out
    cks = fn_ckpts(ctx, "grad")
    g = HGroups(cks)
    for sub, specs in (("blur_fn", [("blur_spec", "ig"), ("blur_wave", "ig")]),
                       ("fdgrad_fn", [("silence", "ig"), ("silence", "gxi"), ("pr_h", "ig"), ("pr_h", "gxi"),
                                      ("blur_wave", "ig")])):
        for cond in conds:
            files = {c["label"]: [ctx.root / sub / c["label"] / cond / f"{k}.npz" for k in keys] for c in cks}
            if not all(f.exists() for fl in files.values() for f in fl):
                continue
            zs = {l: [np.load(f) for f in fl] for l, fl in files.items()}
            z0 = zs[cks[0]["label"]][0]
            for bl, kind in specs:
                if f"{bl}__{kind}" not in z0.files:
                    continue
                A = np.stack([np.stack([z[f"{bl}__{kind}"] for z in zs[c["label"]]]) for c in cks], 1).astype(np.float64)
                Ag = g.average(A, 1).transpose(0, 3, 1, 2)                                  # n, K, G, C
                meth = ("fd_" if sub == "fdgrad_fn" else "") + (f"{kind}_gain_{bl}" if not bl.startswith("blur")
                                                                 else f"blurig_{bl.split('_')[1]}")
                f1 = np.stack([np.stack([z[f"{bl}__f1"] for z in zs[c["label"]]]) for c in cks], 1) if kind == "ig" else None
                f0 = np.stack([np.stack([z[f"{bl}__f0"] for z in zs[c["label"]]]) for c in cks], 1) if kind == "ig" else None
                put("fn", meth, bl, cond, Ag, f1, f0, g, A)
    return out


def analyze_igtype(ctx: DCtx, pre, D, out: Path) -> Dict[str, Any]:
    rows_band, rows_sum, rows_pair, comp = [], [], [], []
    for (hs, meth, bl), r in load_igtype(ctx, pre).items():
        bad = {c: int((~np.isfinite(a.reshape(a.shape[0], -1))).any(1).sum()) for c, a in r["A"].items()}
        if any(bad.values()):
            comp.append({"head_set": hs, "method": meth, "baseline": bl, "n_recordings_nonfinite": bad})
            continue
        nb, ns, npp = len(rows_band), len(rows_sum), len(rows_pair)
        FX.summarise_importance(ctx, r["A"], r["groups"], meth, bl, D, rows_band, rows_sum, None)
        FX.pair_contrasts(ctx, r["A"], r["groups"], meth, bl, D, rows_pair, None)
        for lst, n0 in ((rows_band, nb), (rows_sum, ns), (rows_pair, npp)):
            for x in lst[n0:]:
                x["head_set"] = hs
        if r["comp"]:
            rel = np.concatenate(r["comp"])
            comp.append({"head_set": hs, "method": meth, "baseline": bl, "n": int(rel.size),
                         "rel_error_median": float(np.median(rel)), "rel_error_q90": float(np.quantile(rel, 0.9))})
    sm = pd.DataFrame(rows_sum)
    flags = []
    if len(sm):
        q = sm[(sm.arm == ctx.cfg["pc_arm"]) & (sm.cond == "cue") & (sm.group == "H")
               & (sm.stat == "planted_minus_nonplanted") & (sm.ck.isin(["best_micro"])) & (sm.loss.isin(["bce", "-"]))]
        for r in q.itertuples():
            flags.append({"head_set": r.head_set, "method": r.method, "unit": r.unit, "est": r.est, "lo": r.lo,
                          "hi": r.hi, "pass": bool(r.lo > 0)})
    pp = pd.DataFrame(rows_pair)
    if len(pp) and flags:
        passed = {(f["head_set"], f["method"], f["unit"]) for f in flags if f["pass"]}
        pp["read"] = [(h, m, u) in passed for h, m, u in zip(pp.head_set, pp.method, pp.unit)]
    pd.DataFrame(rows_band).to_csv(out / "ig_band_importance.csv", index=False)
    sm.to_csv(out / "ig_group_importance.csv", index=False)
    pp.to_csv(out / "ig_arm_contrasts.csv", index=False)
    pd.DataFrame(comp).to_csv(out / "ig_completeness.csv", index=False)
    pd.DataFrame(flags).to_csv(out / "ig_positive_control.csv", index=False)
    return {"ig_positive_control": flags, "ig_completeness": comp}


def stage_analyze(ctx: DCtx) -> None:
    pre = ctx.pre()
    out = ctx.root / "analysis"
    out.mkdir(exist_ok=True)
    tz = np.load(ctx.root / "truth.npz")
    n = len(pre["keys"])
    D = {"bw": F.boot_counts(n, int(ctx.cfg["bootstrap"]), int(ctx.cfg["boot_seed"])), "keep": tz["keep"].astype(bool),
         "planted": tz["planted"].astype(bool)}
    summ: Dict[str, Any] = {"model": ctx.model, "n_recordings": n, "code_sha256": ctx.code_sha}
    if ctx.kind == "frozen" and (ctx.root / "parity.json").exists():
        summ["parity"] = json.loads((ctx.root / "parity.json").read_text(encoding="utf-8"))
    have_dose = (ctx.root / ("dose" if ctx.kind == "frozen" else
                             ("dose_fn" if ctx.spec.get("dose_unit") == "window1" else "dose_fn_rec"))).exists()
    if have_dose:
        summ.update(analyze_dose(ctx, pre, D, out))
    summ.update(analyze_igtype(ctx, pre, D, out))
    FX.write_json(out / "summary.json", summ)
    ctx.log("ANALYZE done")


# --------------------------------------------------------------------------------------------------------------

STAGE_FN = {"PRE": stage_pre, "DOSE": stage_dose, "FDVAL": stage_fdval, "PGRAD": stage_pgrad, "FDGRAD": stage_fdgrad,
            "BLUR": stage_blur, "ANALYZE": stage_analyze}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--stages", required=True)
    ap.add_argument("--config", default=str(HERE / "config_dosexai.yaml"))
    ap.add_argument("--profile", default=None)
    ap.add_argument("--shard", type=int, default=None)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--threads", type=int, default=0, help="CPU affinity cap (cores 0..n-1 of the allowed set)")
    ap.add_argument("--smoke-seeds", action="store_true", help="fn models: first seed only (smoke; needs --limit)")
    ap.add_argument("--allow-cpu", action="store_true", help="smoke only: Perch handles on CPU (REFFT_ALLOW_CPU)")
    ap.add_argument("--smoke-no-gate", action="store_true", help="smoke only: FDGRAD without the FD validation file")
    ap.add_argument("--fd-scheme", default=None,
                    help="FD scheme v2 YAML: FDVAL writes <fdval_dir>/, FDGRAD needs that scheme's "
                         "validation file. Default: the default FD route (config fd.h_rel / fd.blur_h), unchanged")
    args = ap.parse_args(argv)
    if (args.smoke_seeds or args.allow_cpu or args.smoke_no_gate) and not (args.limit and args.tag.startswith("smoke")):
        print("--smoke-seeds / --allow-cpu are for smoke runs (--limit, --tag smoke*)", file=sys.stderr)
        return 2
    if args.allow_cpu:
        os.environ["REFFT_ALLOW_CPU"] = "1"
    if args.threads:
        allowed = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, set(allowed[-args.threads:]))
    if args.shard is None:
        args.shard = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0") or 0)
    if args.limit and not args.tag:
        print("--limit needs --tag", file=sys.stderr)
        return 2
    if not (0 <= args.shard < args.nshards):
        print("bad --shard / --nshards", file=sys.stderr)
        return 2
    stages = [s.strip().upper() for s in args.stages.split(",") if s.strip()]
    from pamwsl.units import EXIT_REQUEUE, StopRequested, install_signal_handlers

    try:
        ctx = DCtx(args)
    except Failure as exc:
        print(f"FAILURE: {exc}", file=sys.stderr)
        return 2
    allowed_st = STAGES_FROZEN if ctx.kind == "frozen" else STAGES_FN
    bad = [s for s in stages if s not in allowed_st]
    if bad:
        print(f"stages {bad} not valid for {ctx.model} (allowed {allowed_st})", file=sys.stderr)
        return 2
    install_signal_handlers()
    try:
        ctx.log(f"start dose_xai model={ctx.model} stages={stages} shard={args.shard}/{args.nshards} root={ctx.root} "
                f"profile={ctx.profile} code={HERE} sha={ {k: v[:12] for k, v in ctx.code_sha.items()} } "
                f"affinity={len(os.sched_getaffinity(0))}")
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
