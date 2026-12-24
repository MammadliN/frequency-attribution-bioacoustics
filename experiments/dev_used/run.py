#!/usr/bin/env python
"""Main development run (U1): is the archive-only recording band used by FNJV-trained MIL heads?

Stages (one encoder per job, --encoder birdnet | perch2n):
  PRE     tables (FNJV train, AnuraSet VALIDATION; test rows dropped at load), config sanity, coverage
  EMB     new embedding caches: FNJV arms (null, bm10, lp12, lp14, plant_*) and validation audio with the
          planted band (val_plant_*); band levels of every processed signal (emb/stats.jsonl)
  HEADS   linear MIL heads per arm x loss x seed + validation outputs
  EVAL    per-species AP / AUROC with bootstrap arrays over validation recordings
  CHECKS  (c) embedding displacement, (d) linear probes
  REPORT  CSV tables and report.md for this encoder

Modes: --mode full | smoke (smoke: a handful of files, own cache and run folders).
Exit codes: 0 ok, 75 stop requested (SLURM requeues; every stage is restartable), 2 config / data
failure, 1 task failures.

  python experiments/dev_used/run.py --mode smoke --encoder birdnet
  python experiments/dev_used/run.py --mode full --encoder perch2n --stages PRE,EMB
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parents[1]
for _p in (str(CODE_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

import devu_report as rep  # noqa: E402
import devu_work as work  # noqa: E402
from devu_audio import cutoff_hz  # noqa: E402
from pamwsl.bags import build_bags  # noqa: E402
from pamwsl.birdnet import EmbeddingStore, compare_embeddings, init_extract_worker, npz_name  # noqa: E402
from pamwsl.paths import load_paths  # noqa: E402
from pamwsl.units import remove_stale_tmp_files  # noqa: E402
from pamwsl.provenance import code_hash, pip_freeze, read_json, sha256_text, utc_now, write_json  # noqa: E402
from pamwsl.species import get_species_set  # noqa: E402
from pamwsl.units import (EXIT_REQUEUE, StopRequested, cleanup_stale_tmp, install_signal_handlers,  # noqa: E402
                          job_id, restart_count, run_pool)

ALL_STAGES = ["PRE", "EMB", "HEADS", "EVAL", "CHECKS", "REPORT"]


class Failure(RuntimeError):
    """Hard failure: stop without requeue (exit 2)."""


def level_name(level_db: float) -> str:
    return f"m{abs(int(level_db))}" if level_db < 0 else f"p{int(level_db)}"


class Ctx:
    def __init__(self, args: argparse.Namespace, cfg: Dict[str, Any]) -> None:
        self.args, self.cfg = args, cfg
        self.paths = load_paths(args.profile)
        self.mode, self.encoder = args.mode, args.encoder
        if self.encoder not in cfg["encoders"]:
            raise SystemExit(f"unknown encoder {self.encoder}; config has {sorted(cfg['encoders'])}")
        self.enc = cfg["encoders"][self.encoder]
        self.smoke = self.mode == "smoke"
        # Native-input Perch: `full`, `bl22` and validation are re-embedded here.
        self.native = bool(self.enc.get("native_windows"))
        if self.native:
            from devu_native import use_native_validation

            use_native_validation()          # bags from native caches (this process; workers do it per unit)
        # eval set: adev = the U run; adev_replay / arep = frozen U heads scored on A-dev / A-rep
        self.eval_set = getattr(args, "eval_set", "adev") or "adev"
        exp = cfg["experiment"] if self.eval_set == "adev" else f"{cfg['experiment']}_{self.eval_set}"
        self.root = self.paths["runs_root"] / exp / self.mode / self.encoder
        self.u_heads = (Path(args.u_root) / cfg["experiment"] / self.mode / self.encoder / "heads"
                        if self.eval_set != "adev" else None)
        self.cache_root = self.paths["data_root"] / "cache" / cfg["cache_folder"] / self.mode / self.encoder
        for d in (self.root / "logs", self.cache_root):
            d.mkdir(parents=True, exist_ok=True)
        self.job, self.restart = job_id(), restart_count()
        self.failures: List[str] = []
        self.sset = get_species_set(cfg["species_set"])
        self.species = list(self.sset.species)
        self.planted = list(cfg["plant"]["planted_species"])
        sm = cfg["smoke"]
        self.levels = [float(x) for x in (sm["levels_db"] if self.smoke else cfg["plant"]["levels_db"])]
        self.arms = [a for a in cfg["arms"] if (a in sm["arms"] if self.smoke else True)]
        self.arms = [a for a in self.arms if cfg["arms"][a]["kind"] != "plant"
                     or float(cfg["arms"][a]["level_db"]) in self.levels]
        self.plant_invisible = cfg["plant"]["band_hz"][1] >= self.enc["sample_rate"] / 2
        if self.eval_set != "adev":
            self.levels = []            # no cue injection on the scored sets; planted-arm heads are scored clean
        self.losses = list(sm["losses"] if self.smoke else cfg["losses"])
        self.seeds = [int(s) for s in (sm["seeds"] if self.smoke else cfg["seeds"])]
        self.n_boot = int(sm["bootstrap"] if self.smoke else cfg["eval"]["bootstrap"])
        self.min_pos = 1 if self.smoke else int(cfg["eval"]["min_pos"])
        self._tables = None

    def log(self, msg: str) -> None:
        line = f"[{utc_now()}] [{self.job} r{self.restart}] {msg}"
        print(line, flush=True)
        with open(self.root / "logs" / "driver.log", "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    # ---------------- tables ----------------
    def tables(self):
        """(train, val) for this mode; the test split never leaves load_tables."""
        if self._tables is None:
            train, val, test_keys = work.load_tables(self.paths, self.sset, check_audio=True)
            if self.eval_set == "arep":
                val, test_keys2 = work.load_arep_table(self.paths, self.sset, check_audio=True)
                if test_keys2 != test_keys:
                    raise Failure("test key sets differ between the two table loads")
            if self.smoke:
                sm = self.cfg["smoke"]
                parts = [train[train["label_code"] == sp].head(int(sm["fnjv_per_species"])) for sp in sm["species"]]
                train = pd.concat(parts).sort_index().reset_index(drop=True)
                val = val.head(int(sm["n_val"])).reset_index(drop=True)
            work.assert_not_test(val["key"], test_keys)
            self._tables = (train, val)
        return self._tables

    # ---------------- stores ----------------
    @property
    def full_dirs(self) -> List[Path]:
        return [self.cache_root / "full"]

    @property
    def eval_dirs(self) -> List[Path]:
        """Stores of the evaluated AnuraSet recordings (validation = A-dev, or A-rep)."""
        if self.eval_set == "arep":
            return [self.cache_root / "arep_full"]
        return self.full_dirs

    def cache_dir(self, name: str) -> Path:
        return self.cache_root / name

    def fnjv_dirs(self, arm: str) -> List[Path]:
        a = self.cfg["arms"][arm]
        if a["kind"] == "existing":
            if a["store"] == "full":
                return self.full_dirs
            return [self.cache_root / "bl22"]
        if a["kind"] == "filt":
            return [self.cache_dir(arm)]
        return [self.cache_dir(a["base"])]            # plant: the non-planted recordings

    def inj_name(self, level: float) -> str:
        return f"val_plant_{level_name(level)}"

    # ---------------- audio specs ----------------
    def plant_spec(self, level: float) -> Dict[str, Any]:
        p = self.cfg["plant"]
        return {"band_hz": list(p["band_hz"]), "ref_band_hz": list(p["ref_band_hz"]), "order": int(p["order"]),
                "seed": int(p["seed"]), "level_db": float(level)}

    def audio_spec(self, arm: str) -> Dict[str, Any]:
        a = self.cfg["arms"][arm]
        if a["kind"] == "filt":
            return {"kind": "filt", "via_sr": int(a["via_sr"]), "measure": self.cfg["measure"]}
        if a["kind"] == "plant":
            base = dict(self.audio_spec(a["base"]))
            base.pop("measure", None)
            return {"kind": "plant", "base": base, "plant": self.plant_spec(float(a["level_db"])),
                    "measure": self.cfg["measure"]}
        raise Failure(f"arm {arm} has no audio spec (kind {a['kind']})")

    def extract_initargs(self):
        e = self.enc
        if e.get("perch"):
            return (str(self.paths[e["model_key"]]), e.get("model_sha256"), 1, None, "perch2", int(e["microbatch"]))
        return (str(self.paths[e["model_key"]]), e["model_sha256"], int(e["num_threads"]), e["max_batch"])

    def train_cfg(self) -> Dict[str, Any]:
        d = dict(self.cfg["train"])
        if self.smoke:
            d.update(epochs=int(self.cfg["smoke"]["train_epochs"]), early_stopping=False)
        return d


def load_config(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def planted_draw(counts: Dict[str, int], seed: int) -> List[str]:
    """The rule of config.yaml `plant`: one species of each consecutive pair in file-count order."""
    order = sorted(counts, key=lambda s: (-counts[s], s))
    rng = np.random.default_rng(int(seed))
    out = [order[i + int(rng.integers(2))] for i in range(0, len(order) - 1, 2)]
    if len(order) % 2 and int(rng.integers(2)) == 1:
        out.append(order[-1])
    return out


def log_outcomes(ctx: Ctx, stage: str, outcomes, tasks) -> int:
    bad = 0
    for o in outcomes:
        if not o.ok:
            bad += 1
            t = tasks[o.index] if o.index < len(tasks) else {}
            name = t.get("label") or t.get("name") or f"{t.get('cache')}:{t.get('key')}"
            ctx.failures.append(f"{stage}:{name}")
            ctx.log(f"{stage}: {name} FAILED\n{o.error}")
    return bad


# --------------------------------------------------------------------------------------
# PRE
# --------------------------------------------------------------------------------------

def stage_pre_scored(ctx: Ctx) -> None:
    """PRE for --eval-set adev_replay / arep: tables, frozen-head inventory."""
    train, ev = ctx.tables()
    if not ctx.u_heads.is_dir():
        raise Failure(f"no U heads at {ctx.u_heads}")
    specs = head_specs(ctx)
    missing = [s["label"] for s in specs if not (ctx.u_heads / s["label"] / "DONE").exists()]
    if missing:
        raise Failure(f"{len(missing)} U heads not DONE, e.g. {missing[:3]}")
    Y = np.stack([b for b in _val_truth_rows(ev, ctx.species)])
    info = {"written_utc": utc_now(), "encoder": ctx.encoder, "mode": ctx.mode, "eval_set": ctx.eval_set,
            "code_hash": code_hash()[0], "config_sha256": sha256_text(json.dumps(ctx.cfg, sort_keys=True)),
            "u_heads": str(ctx.u_heads), "n_heads": len(specs), "n_eval": len(ev),
            "eval_pos_per_species": {sp: int(Y[:, i].sum()) for i, sp in enumerate(ctx.species)},
            "species_ge_min_pos": [sp for i, sp in enumerate(ctx.species) if Y[:, i].sum() >= ctx.min_pos],
            "eval_sites": ev["collection"].value_counts().sort_index().to_dict() if "collection" in ev else None,
            "eval_dirs": [str(d) for d in ctx.eval_dirs], "native_windows": ctx.native}
    write_json(ctx.root / "pre.json", info)
    (ctx.root / "provenance").mkdir(exist_ok=True)
    write_json(ctx.root / "provenance" / f"job_{ctx.job}_r{ctx.restart}.json",
               {"config": ctx.cfg, "paths": ctx.paths.as_dict(), "code_hash": code_hash()[0], "argv": sys.argv,
                "written_utc": utc_now()})
    ctx.log(f"PRE ({ctx.eval_set}): {len(ev)} recordings, {len(specs)} frozen heads, species >= {ctx.min_pos} "
            f"positives: {len(info['species_ge_min_pos'])}")


def stage_pre(ctx: Ctx) -> None:
    if ctx.eval_set != "adev":
        return stage_pre_scored(ctx)
    cfg = ctx.cfg
    train, val = ctx.tables()
    full_train, _, _ = work.load_tables(ctx.paths, ctx.sset, check_audio=False) if ctx.smoke else (train, None, None)
    counts = {sp: int((full_train["label_code"] == sp).sum()) for sp in ctx.species}
    want = planted_draw(counts, int(cfg["plant"]["draw_seed"]))
    if want != ctx.planted:
        raise Failure(f"planted_species in the config {ctx.planted} != the fixed draw {want}")
    for arm in ctx.arms:
        a = cfg["arms"][arm]
        if a["kind"] == "filt" and abs(a["via_sr"] * 10000 / 22050 - cutoff_hz(a["via_sr"])) > 1e-6:
            raise Failure(f"arm {arm}: bad via_sr")
        if a["kind"] == "plant" and a["base"] not in cfg["arms"]:
            raise Failure(f"arm {arm}: unknown base {a['base']}")
    if ctx.plant_invisible and (ctx.levels or any(cfg["arms"][a]["kind"] == "plant" for a in ctx.arms)):
        raise Failure("planted band above the encoder's Nyquist frequency")
    if ctx.native and not ctx.enc.get("native_fn"):
        ctx.log("PRE: native_fn is null - EMB will refuse to run until the native Perch path is named")
    Y = np.stack([b for b in _val_truth_rows(val, ctx.species)])
    info = {"written_utc": utc_now(), "encoder": ctx.encoder, "mode": ctx.mode, "code_hash": code_hash()[0],
            "config_sha256": sha256_text(json.dumps(cfg, sort_keys=True)),
            "n_train": len(train), "train_per_species": {sp: int((train["label_code"] == sp).sum()) for sp in ctx.species},
            "n_train_planted": int(train["label_code"].isin(ctx.planted).sum()),
            "n_val": len(val), "val_pos_per_species": {sp: int(Y[:, i].sum()) for i, sp in enumerate(ctx.species)},
            "planted_species": ctx.planted, "arms": ctx.arms, "levels_db": ctx.levels,
            "filter_cutoffs_hz": {a: cutoff_hz(cfg["arms"][a]["via_sr"]) for a in ctx.arms
                                  if cfg["arms"][a]["kind"] == "filt"},
            "full_store_dirs": [str(d) for d in ctx.full_dirs], "cache_root": str(ctx.cache_root),
            "native_windows": ctx.native, "native_fn": ctx.enc.get("native_fn"),
            "plant_band_above_nyquist": bool(ctx.plant_invisible),
            "encoder_sample_rate": int(ctx.enc["sample_rate"])}
    write_json(ctx.root / "pre.json", info)
    (ctx.root / "provenance").mkdir(exist_ok=True)
    (ctx.root / "provenance" / f"pip_freeze_{ctx.job}.txt").write_text(pip_freeze(), encoding="utf-8")
    write_json(ctx.root / "provenance" / f"job_{ctx.job}_r{ctx.restart}.json",
               {"config": cfg, "paths": ctx.paths.as_dict(), "code_hash": code_hash()[0], "argv": sys.argv,
                "written_utc": utc_now()})
    ctx.log(f"PRE: train={len(train)} (planted species files {info['n_train_planted']}) val={len(val)} "
            f"arms={ctx.arms} levels={ctx.levels} val positives={info['val_pos_per_species']}")


def _val_truth_rows(val: pd.DataFrame, species: List[str]):
    from pamwsl.bags import eval_target

    idx = {s: i for i, s in enumerate(species)}
    for r in val.itertuples():
        yield eval_target(r.label_code, r.strong_events, idx, len(idx)).numpy() > 0


# --------------------------------------------------------------------------------------
# EMB
# --------------------------------------------------------------------------------------

def emb_plan(ctx: Ctx) -> Dict[str, Dict[str, Any]]:
    """cache name -> {'rows': table, 'arm': audio spec}."""
    train, val = ctx.tables()
    if ctx.eval_set == "arep":       # only the A-rep recordings, unprocessed audio (target side is never filtered)
        return {"arep_full": {"rows": val, "arm": {"kind": "direct", "measure": ctx.cfg["measure"]}}}
    if ctx.eval_set == "adev_replay":
        return {}
    plan: Dict[str, Dict[str, Any]] = {}
    for arm in ctx.arms:
        a = ctx.cfg["arms"][arm]
        if a["kind"] == "filt":
            plan[arm] = {"rows": train, "arm": ctx.audio_spec(arm)}
        elif a["kind"] == "plant":
            if a["base"] not in ctx.arms:
                raise Failure(f"arm {arm} needs its base arm {a['base']}")
            plan[arm] = {"rows": train[train["label_code"].isin(ctx.planted)], "arm": ctx.audio_spec(arm)}
    # `full` = unprocessed audio of the FNJV files and of the validation recordings; `bl22` = resampled to 22 kHz and back
    if "full" in ctx.arms:
        plan["full"] = {"rows": pd.concat([train, val], ignore_index=True),
                        "arm": {"kind": "direct", "measure": ctx.cfg["measure"]}}
    if "bl22" in ctx.arms:
        plan["bl22"] = {"rows": train, "arm": {"kind": "rt", "via_sr": int(ctx.enc["bl22_via_sr"]),
                                               "measure": ctx.cfg["measure"]}}
    for level in ctx.levels:
        plan[ctx.inj_name(level)] = {"rows": val, "arm": {"kind": "plant", "base": {"kind": "direct"},
                                                          "plant": ctx.plant_spec(level), "measure": ctx.cfg["measure"]}}
    if ctx.smoke and not ctx.native:
        n = int(ctx.cfg["smoke"]["parity_files"])
        plan["fullcheck"] = {"rows": pd.concat([train.head(n), val.head(n)]),
                             "arm": {"kind": "direct", "measure": ctx.cfg["measure"]}}
    return plan


def stage_emb(ctx: Ctx) -> None:
    if ctx.native and not ctx.enc.get("native_fn"):
        raise Failure("native Perch: config `native_fn` is null (set it when the native path in pamwsl/perch.py exists)")
    native_fn = ctx.enc.get("native_fn") if ctx.native else None
    train, val = ctx.tables()
    plan = emb_plan(ctx)
    stats_path = ctx.root / "emb" / "stats.jsonl"
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    measured = set()
    if stats_path.exists():
        for line in stats_path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("status") == "measured":
                measured.add((r["cache"], r["key"]))
    tasks: List[Dict[str, Any]] = []
    for name, p in plan.items():
        d = ctx.cache_dir(name)
        d.mkdir(parents=True, exist_ok=True)
        remove_stale_tmp_files(d)
        store = EmbeddingStore([d], name)
        for r in p["rows"].to_dict("records"):
            if not store.has(r["key"]):
                tasks.append({"key": r["key"], "audio_path": r["audio_path"], "cache": name, "arm": p["arm"],
                              "out_path": str(d / npz_name(r["key"])), "native_fn": native_fn})
    # Band levels of the unprocessed audio (measured only, no embedding).
    direct = {"kind": "direct", "measure": ctx.cfg["measure"]}
    for cache, rows in ((("full_measure_fnjv", train), ("full_measure_val", val)) if ctx.eval_set == "adev" else ()):
        for r in rows.to_dict("records"):
            if (cache, r["key"]) not in measured:
                tasks.append({"key": r["key"], "audio_path": r["audio_path"], "cache": cache, "arm": direct,
                              "measure_only": True, "sr": int(ctx.enc["sample_rate"])})
    ctx.log(f"EMB: {len(tasks)} tasks ({ {n: sum(t['cache'] == n for t in tasks) for n in sorted({t['cache'] for t in tasks})} })")

    def on_done(o):
        if o.ok:
            with open(stats_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(o.result) + "\n")
        return None

    if tasks:
        t0 = time.perf_counter()
        outcomes = run_pool(work.embed_task, tasks, workers=int(ctx.enc["extract_workers"]),
                            initializer=init_extract_worker, initargs=ctx.extract_initargs(),
                            log=ctx.log, on_done=on_done)
        bad = log_outcomes(ctx, "EMB", outcomes, tasks)
        ctx.log(f"EMB: {len(outcomes) - bad} ok, {bad} failed in {time.perf_counter() - t0:.0f}s")
    cov = {}
    for name, p in plan.items():
        store = EmbeddingStore([ctx.cache_dir(name)], name)
        missing = [k for k in p["rows"]["key"] if not store.has(k)]
        cov[name] = {"n": len(p["rows"]), "missing": len(missing), "examples": missing[:5]}
    write_json(ctx.root / "emb" / "coverage.json", cov)
    ctx.log(f"EMB coverage: { {k: (v['n'] - v['missing'], v['n']) for k, v in cov.items()} }")
    if any(v["missing"] for v in cov.values()):
        ctx.failures.append("EMB:coverage")
    if ctx.smoke and "fullcheck" in plan:
        full, chk = EmbeddingStore(ctx.full_dirs, "full"), EmbeddingStore([ctx.cache_dir("fullcheck")], "chk")
        res = {k: compare_embeddings(full.load(k)[0], chk.load(k)[0]) for k in plan["fullcheck"]["rows"]["key"]
               if chk.has(k)}
        write_json(ctx.root / "emb" / "parity_full.json", res)
        ctx.log(f"EMB parity (`full` re-embedded vs existing cache): "
                f"{ {k: (v.get('max_abs_diff'), v.get('min_cosine')) for k, v in res.items()} }")


# --------------------------------------------------------------------------------------
# HEADS
# --------------------------------------------------------------------------------------

def head_specs(ctx: Ctx) -> List[Dict[str, Any]]:
    train, val = ctx.tables()
    inj = {f"inj_{level_name(lv)}": [str(ctx.cache_dir(ctx.inj_name(lv)))] for lv in ctx.levels}
    for name, dirs in inj.items():
        st = EmbeddingStore([Path(d) for d in dirs], name)
        if any(not st.has(k) for k in val["key"]):
            raise Failure(f"HEADS: injection cache {dirs} is incomplete (run EMB)")
    specs = []
    for arm in ctx.arms:
        a = ctx.cfg["arms"][arm]
        fnjv_dirs = ctx.fnjv_dirs(arm)
        plant_dirs = [ctx.cache_dir(arm)] if a["kind"] == "plant" else None
        base = EmbeddingStore(fnjv_dirs, arm)
        is_pl = train["label_code"].isin(ctx.planted)
        need_base = train["key"] if plant_dirs is None else train.loc[~is_pl, "key"]
        missing = [k for k in need_base if not base.has(k)]
        if plant_dirs is not None:
            ps = EmbeddingStore(plant_dirs, arm)
            missing += [k for k in train.loc[is_pl, "key"] if not ps.has(k)]
        if missing:
            ctx.failures.append(f"HEADS:coverage:{arm}")
            ctx.log(f"HEADS: arm {arm} skipped, {len(missing)} embeddings missing, e.g. {missing[:3]}")
            continue
        for loss in ctx.losses:
            for seed in ctx.seeds:
                label = f"{arm}__{loss}__s{seed}"
                specs.append({
                    "unit_dir": str(ctx.root / "heads" / label), "label": label, "profile": ctx.paths.profile,
                    "species_set": ctx.sset.name, "arm": arm, "loss": loss, "seed": int(seed),
                    "train_cfg": ctx.train_cfg(), "dim": int(ctx.enc["dim"]),
                    "fnjv_dirs": [str(d) for d in fnjv_dirs],
                    "plant_dirs": [str(d) for d in plant_dirs] if plant_dirs else None,
                    "planted_species": ctx.planted, "val_dirs": [str(d) for d in ctx.full_dirs], "inj_dirs": inj,
                    "checkpoints": list(ctx.cfg["checkpoints"]),
                    "train_keys": list(train["key"]) if ctx.smoke else None,
                    "val_keys": list(val["key"]) if ctx.smoke else None})
                if ctx.native:           # key only in native mode
                    specs[-1]["native"] = True
    return specs


def stage_heads(ctx: Ctx) -> None:
    specs = head_specs(ctx)
    pending = [s for s in specs if not work.head_done(s)]
    ctx.log(f"HEADS: {len(specs)} units, {len(pending)} to run")
    if pending:
        t0 = time.perf_counter()
        outcomes = run_pool(work.head_unit, pending, workers=int(ctx.cfg["parallel"]["head_workers"]), log=ctx.log)
        bad = log_outcomes(ctx, "HEADS", outcomes, pending)
        ctx.log(f"HEADS: {len(outcomes) - bad} done, {bad} failed in {time.perf_counter() - t0:.0f}s")


def done_units(ctx: Ctx) -> pd.DataFrame:
    rows = []
    for s in head_specs(ctx):
        if work.head_done(s):
            rows.append({"arm": s["arm"], "loss": s["loss"], "seed": s["seed"], "label": s["label"],
                         "unit_dir": s["unit_dir"]})
    if not rows:
        raise Failure("no DONE head units")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# EVAL
# --------------------------------------------------------------------------------------

def truth_file(ctx: Ctx) -> Path:
    path = ctx.root / "eval" / "val_truth.npz"
    if path.exists():
        return path
    _, val = ctx.tables()
    bags = build_bags(val, {"ANURASET": EmbeddingStore(ctx.eval_dirs, "val")}, ctx.species, dim=int(ctx.enc["dim"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, keys=np.array([b.key for b in bags]),
                            n_inst=np.array([b.n_instances for b in bags], dtype=np.int64),
                            Y_bag=np.stack([b.eval_target.numpy() > 0 for b in bags]),
                            Y_seg=np.concatenate([b.segment_target for b in bags], axis=0) > 0)
    tmp.replace(path)
    return path


def boot_file(ctx: Ctx, n: int) -> Path:
    path = ctx.root / "eval" / "boot_idx.npy"
    if not path.exists():
        rng = np.random.default_rng(int(ctx.cfg["eval"]["bootstrap_seed"]))
        np.save(path, rng.integers(0, n, size=(ctx.n_boot, n)))
    return path


def stage_eval(ctx: Ctx) -> None:
    units = done_units(ctx)
    truth = truth_file(ctx)
    n = int(np.load(truth)["Y_bag"].shape[0])
    boot = boot_file(ctx, n)
    tasks = [{"label": u.label, "unit_npz": str(Path(u.unit_dir) / "val_outputs.npz"), "truth": str(truth),
              "boot_idx": str(boot), "out_path": str(ctx.root / "eval" / f"{u.label}.npz"),
              "checkpoints": list(ctx.cfg["checkpoints"])} for u in units.itertuples()]
    tasks = [t for t in tasks if not Path(t["out_path"]).exists()]
    ctx.log(f"EVAL: {len(units)} units, {len(tasks)} to score ({ctx.n_boot} resamples of {n} validation recordings)")
    if tasks:
        t0 = time.perf_counter()
        outcomes = run_pool(work.eval_unit, tasks, workers=int(ctx.cfg["parallel"]["eval_workers"]), log=ctx.log)
        bad = log_outcomes(ctx, "EVAL", outcomes, tasks)
        ctx.log(f"EVAL: {len(outcomes) - bad} done, {bad} failed in {time.perf_counter() - t0:.0f}s")


# --------------------------------------------------------------------------------------
# CHECKS
# --------------------------------------------------------------------------------------

def displacement(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    n = min(len(a), len(b))
    x, y = a[:n].astype(np.float64), b[:n].astype(np.float64)
    cos = np.sum(x * y, 1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1) + 1e-12)
    l2 = np.linalg.norm(x - y, axis=1)
    return {"cos_dist": float(np.mean(1 - cos)), "l2": float(np.mean(l2)),
            "rel_l2": float(np.mean(l2) / (np.mean(np.linalg.norm(x, axis=1)) + 1e-12)),
            "row_mismatch": int(len(a) != len(b))}


def stage_checks(ctx: Ctx) -> None:
    train, val = ctx.tables()
    out = ctx.root / "checks"
    out.mkdir(parents=True, exist_ok=True)
    ch = ctx.cfg["checks"]
    full = EmbeddingStore(ctx.full_dirs, "full")
    pl_keys = list(train.loc[train["label_code"].isin(ctx.planted), "key"])
    comps = []   # (name, store a, store b, table)
    for arm in ["bl22"] + list(ch["displacement_arms"]):
        if arm in ctx.arms:
            comps.append((f"full vs {arm}", full, EmbeddingStore(ctx.fnjv_dirs(arm), arm), train))
    for arm in ctx.arms:
        a = ctx.cfg["arms"][arm]
        if a["kind"] == "plant":
            comps.append((f"{a['base']} vs {arm} (planted-species recordings)",
                          EmbeddingStore([ctx.cache_dir(a["base"])], a["base"]),
                          EmbeddingStore([ctx.cache_dir(arm)], arm), train[train["key"].isin(pl_keys)]))
    for lv in ctx.levels:
        comps.append((f"validation clean vs {ctx.inj_name(lv)}", full,
                      EmbeddingStore([ctx.cache_dir(ctx.inj_name(lv))], "inj"), val))
    rec_rows = []
    for name, sa, sb, table in comps:
        for r in table.itertuples():
            if not (sa.has(r.key) and sb.has(r.key)):
                continue
            d = displacement(sa.load(r.key)[0], sb.load(r.key)[0])
            rec_rows.append({"comparison": name, "key": r.key, "species": r.label_code, **d})
    rec = pd.DataFrame(rec_rows)
    rec.to_csv(out / "displacement_recordings.csv", index=False)
    summ = []
    for name, g in rec.groupby("comparison", sort=False):
        summ.append({"comparison": name, "n": len(g), "row_mismatch": int(g["row_mismatch"].sum()),
                     "cos_mean": g["cos_dist"].mean(), "cos_median": g["cos_dist"].median(),
                     "cos_p95": g["cos_dist"].quantile(0.95), "l2_mean": g["l2"].mean(),
                     "rel_l2_mean": g["rel_l2"].mean()})
    summ = pd.DataFrame(summ)
    null = summ.loc[summ["comparison"] == "full vs null", "cos_mean"]
    summ["ratio_to_null"] = summ["cos_mean"] / float(null.iloc[0]) if len(null) and float(null.iloc[0]) > 0 else np.nan
    summ.to_csv(out / "displacement.csv", index=False)
    by_sp = rec[rec["comparison"].str.startswith("full vs")].groupby(["comparison", "species"])[
        ["cos_dist", "rel_l2"]].agg(["mean", "median", "count"])
    by_sp.columns = ["_".join(c) for c in by_sp.columns]
    by_sp.reset_index().to_csv(out / "displacement_by_species.csv", index=False)
    ctx.log("CHECKS displacement:\n" + summ.to_string(index=False))

    # ---- (d) probes ----
    common = {"max_windows": int(ch["probe_max_windows_per_recording"]), "folds": int(ch["probe_folds"]),
              "seed": int(ch["probe_seed"]), "C": float(ch["probe_C"])}
    if ctx.smoke:
        common["folds"] = 2
    keys_all, keys_np = list(train["key"]), [k for k in train["key"] if k not in set(pl_keys)]
    fd = [str(d) for d in ctx.full_dirs]
    probes = []
    for arm in ["bl22"] + list(ch["displacement_arms"]):
        if arm in ctx.arms:
            probes.append({"name": f"fnjv_full_vs_{arm}", "items": [
                {"dirs": fd, "keys": keys_all, "label": 0},
                {"dirs": [str(d) for d in ctx.fnjv_dirs(arm)], "keys": keys_all, "label": 1}]})
    if "bm10" in ctx.arms:
        bm = [str(ctx.cache_dir("bm10"))]
        probes.append({"name": "planted_vs_not_bm10", "items": [{"dirs": bm, "keys": pl_keys, "label": 1},
                                                                 {"dirs": bm, "keys": keys_np, "label": 0}]})
        for arm in ctx.arms:
            a = ctx.cfg["arms"][arm]
            if a["kind"] != "plant":
                continue
            pd_ = [str(ctx.cache_dir(arm))]
            lv = level_name(float(a["level_db"]))
            probes.append({"name": f"cue_fnjv_{lv}", "items": [{"dirs": bm, "keys": pl_keys, "label": 0},
                                                               {"dirs": pd_, "keys": pl_keys, "label": 1}]})
            probes.append({"name": f"planted_vs_not_{lv}", "items": [{"dirs": pd_, "keys": pl_keys, "label": 1},
                                                                     {"dirs": bm, "keys": keys_np, "label": 0}]})
    for lv in ctx.levels:
        probes.append({"name": f"cue_val_{level_name(lv)}", "items": [
            {"dirs": fd, "keys": list(val["key"]), "label": 0},
            {"dirs": [str(ctx.cache_dir(ctx.inj_name(lv)))], "keys": list(val["key"]), "label": 1}]})
    pdir = out / "probes"
    pdir.mkdir(exist_ok=True)
    tasks = [dict(p, **common) for p in probes if not (pdir / f"{p['name']}.json").exists()]
    ctx.log(f"CHECKS: {len(probes)} probes, {len(tasks)} to fit")

    def on_done(o):
        if o.ok:
            write_json(pdir / f"{o.result['probe']}.json", o.result)
        return None

    if tasks:
        outcomes = run_pool(work.probe_task, tasks, workers=int(ctx.cfg["parallel"]["probe_workers"]), log=ctx.log,
                            on_done=on_done)
        log_outcomes(ctx, "CHECKS", outcomes, tasks)
    rows = [read_json(pdir / f"{p['name']}.json") for p in probes if (pdir / f"{p['name']}.json").exists()]
    pd.DataFrame(rows).to_csv(out / "probes.csv", index=False)
    ctx.log("CHECKS probes:\n" + pd.DataFrame(rows).to_string(index=False))


# --------------------------------------------------------------------------------------
# REPORT
# --------------------------------------------------------------------------------------

def level_table(ctx: Ctx) -> Optional[pd.DataFrame]:
    path = ctx.root / "emb" / "stats.jsonl"
    if not path.exists():
        return None
    df = pd.DataFrame([json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()])
    if df.empty or not {"cache", "key"} <= set(df.columns):
        return None
    train, val = ctx.tables()
    if "status" not in df.columns:
        return None
    df = df[df["status"].isin(["extracted", "measured"])]
    df = df.drop_duplicates(["cache", "key"], keep="last")
    if df.empty or "plantband_db" not in df.columns:
        return None
    grp = dict(zip(train["key"], np.where(train["label_code"].isin(ctx.planted), "planted species", "non-planted species")))
    df["cache"] = [f"{c} ({grp.get(k, '?')})" if c in ("full_measure_fnjv", "bm10", "null", "lp12", "lp14", "bl22") else c
                   for c, k in zip(df["cache"], df["key"])]
    df.to_csv(ctx.root / "report" / "band_levels_recordings.csv", index=False)
    return level_summary(df)


def level_summary(df: pd.DataFrame) -> pd.DataFrame:
    """median [10th, 90th pct] per cache; a band above the encoder's Nyquist frequency is -inf for every
    recording and is written as 'above Nyquist'."""
    rows = []
    for cache, g in df.groupby("cache", sort=True):
        row = {"cache": cache, "n": len(g)}
        for b in ("plantband", "b11_16k", "b10_11k"):
            raw = pd.to_numeric(g[f"{b}_db"], errors="coerce")
            v = raw.replace([-np.inf, np.inf], np.nan).dropna()
            if len(v):
                row[b] = f"{v.median():.1f} [{v.quantile(0.1):.1f}, {v.quantile(0.9):.1f}]"
            elif len(raw) and bool(np.isneginf(raw).all()):
                row[b] = "above Nyquist"
            else:
                row[b] = "n/a"
        rows.append(row)
    return pd.DataFrame(rows)


def stage_report(ctx: Ctx) -> None:
    out = ctx.root / "report"
    out.mkdir(parents=True, exist_ok=True)
    units = done_units(ctx)
    missing = [u.label for u in units.itertuples() if not (ctx.root / "eval" / f"{u.label}.npz").exists()]
    if missing:
        raise Failure(f"REPORT: {len(missing)} units without EVAL output, e.g. {missing[:3]}")
    truth = np.load(truth_file(ctx))
    Y = truth["Y_bag"].astype(bool)
    boot_idx = np.load(boot_file(ctx, Y.shape[0]))
    evals = {u.label: dict(np.load(ctx.root / "eval" / f"{u.label}.npz")) for u in units.itertuples()}
    outputs = {}
    for u in units.itertuples():
        z = np.load(Path(u.unit_dir) / "val_outputs.npz")
        outputs[u.label] = {k: z[k] for k in z.files if k.endswith("__bag")}
    cks = list(ctx.cfg["checkpoints"])
    cfg = dict(ctx.cfg, eval=dict(ctx.cfg["eval"], min_pos=ctx.min_pos, bootstrap=ctx.n_boot))
    arm_df, pair_df, sp_df = rep.table_a(units, evals, Y, ctx.species, ctx.planted, cfg, cks)
    f1_df = rep.table_f1(units, outputs, Y, ctx.species, ctx.planted, cfg, cks)
    inj = {f"inj_{level_name(lv)}": lv for lv in ctx.levels}
    b_df = rep.table_b(units, outputs, Y, ctx.species, ctx.planted, cfg, cks, inj, boot_idx) \
        if ("bm10" in set(units["arm"]) and ctx.eval_set == "adev") else pd.DataFrame()
    hist = []
    for u in units.itertuples():
        s = read_json(Path(u.unit_dir) / "selection.json")
        hist.append({"arm": u.arm, "loss": u.loss, "seed": u.seed, "best_micro_epoch": s["best_micro_epoch"],
                     "stop_epoch": s["stop_epoch"], "val_micro_f1_best": s["best_micro_val"].get("micro_f1")})
    for name, df in (("a_arms", arm_df), ("a_pairs", pair_df), ("a_pairs_species", sp_df), ("a_threshold05", f1_df),
                     ("b_injection", b_df), ("units", pd.DataFrame(hist))):
        df.insert(0, "encoder", ctx.encoder)
        df.to_csv(out / f"{name}.csv", index=False)
    disp = pd.read_csv(ctx.root / "checks" / "displacement.csv") if (ctx.root / "checks" / "displacement.csv").exists() else None
    probes = pd.read_csv(ctx.root / "checks" / "probes.csv") if (ctx.root / "checks" / "probes.csv").exists() else None
    levels = level_table(ctx) if ctx.eval_set == "adev" else None
    if levels is not None:
        levels.to_csv(out / "band_levels.csv", index=False)
    for name, df in (("c_displacement", disp), ("d_probes", probes)):
        if df is not None:
            df.insert(0, "encoder", ctx.encoder)
            df.to_csv(out / f"{name}.csv", index=False)
    train, val = ctx.tables()
    groups = rep.species_groups(Y, ctx.species, ctx.planted, ctx.min_pos)
    info = {"n_val": len(val), "n_train": len(train), "n_train_planted": int(train["label_code"].isin(ctx.planted).sum()),
            "keep_species": [s for s, m in zip(ctx.species, groups["cmAP5"]) if m],
            "keep_planted": [s for s, m in zip(ctx.species, groups["cmAP5_planted"]) if m],
            "n_units": len(units), "seeds": ctx.seeds, "losses": ctx.losses, "checkpoints": cks,
            "val_pos": {s: int(Y[:, i].sum()) for i, s in enumerate(ctx.species)},
            "encoder_sample_rate": int(ctx.enc["sample_rate"]), "plant_band_above_nyquist": bool(ctx.plant_invisible),
            "plant_band_hz": list(ctx.cfg["plant"]["band_hz"]), "eval_set": ctx.eval_set}
    write_json(out / "info.json", info)
    rep.write_markdown(out / "report.md", ctx.encoder, info, arm_df, pair_df, f1_df, b_df, disp, probes, levels, cfg)
    ctx.log(f"REPORT written to {out}")


def stage_score(ctx: Ctx) -> None:
    """A-rep / replay: score every frozen U head (arms x losses x seeds, both checkpoints) on the eval set."""
    _, ev = ctx.tables()
    st = EmbeddingStore(ctx.eval_dirs, "eval")
    miss = [k for k in ev["key"] if not st.has(k)]
    if miss:
        raise Failure(f"SCORE: {len(miss)} eval recordings without embeddings (run EMB), e.g. {miss[:3]}")
    specs = head_specs(ctx)
    tasks = []
    for s in specs:
        if work.head_done(s):
            continue
        tasks.append({"spec": s, "source_dir": str(ctx.u_heads / s["label"]), "eval_dirs": [str(d) for d in ctx.eval_dirs],
                      "eval_keys": list(ev["key"]), "eval_labels": list(ev["label_code"]),
                      "eval_events": [list(e) if isinstance(e, (list, tuple)) else (e if isinstance(e, str) else [])
                                      for e in ev["strong_events"]],
                      "profile": ctx.paths.profile, "eval_set": ctx.eval_set, "label": s["label"]})
    ctx.log(f"SCORE: {len(specs)} frozen heads from {ctx.u_heads}, {len(tasks)} to score on {len(ev)} {ctx.eval_set} "
            f"recordings")
    if tasks:
        t0 = time.perf_counter()
        outcomes = run_pool(work.score_unit, tasks, workers=int(ctx.cfg["parallel"]["head_workers"]), log=ctx.log)
        bad = log_outcomes(ctx, "SCORE", outcomes, tasks)
        ctx.log(f"SCORE: {len(outcomes) - bad} done, {bad} failed in {time.perf_counter() - t0:.0f}s")
    if ctx.eval_set == "adev_replay":
        # code check: the replayed A-dev outputs must equal the U run's stored validation outputs
        worst = 0.0
        for s in specs:
            a = np.load(Path(s["unit_dir"]) / "val_outputs.npz")
            b = np.load(ctx.u_heads / s["label"] / "val_outputs.npz")
            if list(a["keys"]) != list(b["keys"]) or not np.array_equal(a["n_inst"], b["n_inst"]):
                raise Failure(f"replay {s['label']}: keys / window counts differ from the U run")
            for k in a.files:
                if k.endswith("__clean__bag") or k.endswith("__clean__inst"):
                    worst = max(worst, float(np.max(np.abs(a[k] - b[k]))))
        ctx.log(f"SCORE replay check: max |replayed - stored| logit = {worst:.3g} over {len(specs)} heads")
        write_json(ctx.root / "replay_check.json", {"max_abs_logit_diff": worst, "n_heads": len(specs)})
        if worst > 1e-4:
            raise Failure(f"replay differs from the stored U outputs by {worst}")


STAGES = {"PRE": stage_pre, "EMB": stage_emb, "HEADS": stage_heads, "EVAL": stage_eval, "CHECKS": stage_checks,
          "REPORT": stage_report, "SCORE": stage_score}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["smoke", "full"], required=True)
    ap.add_argument("--encoder", required=True, help="a key of `encoders` in the config (e.g. birdnet, perch2n)")
    ap.add_argument("--stages", default="", help="comma list (default: all stages)")
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    ap.add_argument("--profile", default=None)
    ap.add_argument("--eval-set", default="adev", choices=["adev", "adev_replay", "arep"],
                    help="adev = the U run (train + validation). adev_replay / arep: score the FROZEN "
                         "heads of --u-root on A-dev (code check) or A-rep (test run); stages PRE, EMB "
                         "(arep only), SCORE, EVAL, REPORT")
    ap.add_argument("--u-root", default=None, help="runs root of the U run whose heads are scored")
    args = ap.parse_args(argv)
    stages = [s.strip().upper() for s in args.stages.split(",") if s.strip()] or (
        ALL_STAGES if args.eval_set == "adev" else ["PRE", "EMB", "SCORE", "EVAL", "REPORT"])
    if args.eval_set != "adev":
        if not args.u_root:
            print("--u-root is required with --eval-set adev_replay / arep", file=sys.stderr)
            return 2
        bad = [s for s in stages if s in ("HEADS", "CHECKS")]
        if bad:
            print(f"stages {bad} do not apply to --eval-set {args.eval_set}", file=sys.stderr)
            return 2
    elif "SCORE" in stages:
        print("SCORE applies only to --eval-set adev_replay / arep", file=sys.stderr)
        return 2
    if any(s not in STAGES for s in stages):
        print(f"unknown stages in {stages}", file=sys.stderr)
        return 2
    ctx = Ctx(args, load_config(Path(args.config)))
    install_signal_handlers()
    try:
        removed = cleanup_stale_tmp(ctx.root)
        ctx.log(f"start mode={ctx.mode} encoder={ctx.encoder} stages={stages} root={ctx.root} cache={ctx.cache_root} "
                f"code_hash={code_hash()[0][:16]} (removed {len(removed)} stale tmp dirs)")
        for stage in stages:
            t0 = time.perf_counter()
            ctx.log(f"=== {stage} ===")
            STAGES[stage](ctx)
            ctx.log(f"=== {stage} finished in {time.perf_counter() - t0:.0f}s ===")
            if ctx.failures and stage in ("EMB", "HEADS", "EVAL"):
                ctx.log(f"stopping after {stage}: failures {ctx.failures[:10]}")
                return 1
    except StopRequested as exc:
        ctx.log(f"stop requested ({exc}); exiting with {EXIT_REQUEUE} for requeue")
        return EXIT_REQUEUE
    except Failure as exc:
        ctx.log(f"FAILURE: {exc}")
        return 2
    except Exception:
        ctx.log("ERROR:\n" + traceback.format_exc())
        return 1
    if ctx.failures:
        ctx.log(f"finished with failures: {ctx.failures}")
        return 1
    ctx.log("finished OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
