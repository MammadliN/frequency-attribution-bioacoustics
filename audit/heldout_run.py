#!/usr/bin/env python
"""Test run: 190 recordings of the AnuraSet training split kept for testing (A-rep) and the 320 official test recordings
with target events.

Run parameters: configs/test_run_params.md. The stages call the functions of the development scripts
(experiments/dev_rev/atest_transplant.py, ft_atest.py, experiments/dev_used, experiments/dev_band) with the audit roots
(audit/roots.py).

Test-run access. The test-run stages set PAMWSL_TEST_RUN=1 in their own process (audit/splits.py), which lets the
data hooks read A-rep and the official test split; development code refuses those keys. Run parameters (R, seeds, B,
head lists) come only from the ```audit-params block of the parameter file (--params, default
configs/test_run_params.md; audit/stats.py REQUIRED and H07_REQUIRED below); no number has a default here (constants of
signals and configs are fixed in the code and configs/*.yaml).

Requeue: USR1 / TERM (Slurm --signal=B:USR1@300, run_cpu.sh forwards it) -> exit 75, which slurm/
run_cpu.sh requeues; a signal during the writing of a write-once group (critical()) is deferred until the group is
written. Restartable stages keep their completed units (one file per unit, written atomically).
Write-once outputs: H00 plan files, H06 head lists, H09 csv, H07 ANALYZE outputs (ft/analysis/<family set>/): a stage
refuses to overwrite them.

--dry-run-adev: the same code path on the 446 development recordings; no test-run key (it refuses to start while
PAMWSL_TEST_RUN=1 is set, and refuses any key that audit/splits.py counts as test-run data). Donor seed =
dev_band/config.yaml donor_seed, B and boot seed = dev_band/config.yaml bootstrap / boot_seed (1000, 20261118; H07, H09),
recipient order = the development table order. Outputs: <audit root>/heldout_dryrun_adev/.

Stages (tests: audit/test_heldout_run.py with synthetic data and temporary split states)
  H00  recipients, pooled order, FNJV donor plan (R rounds, species uniform then file, atest_transplant.draw_donors) and
       field donors (1 round, recording of another site) -> plan/recipients.json, plan/donors.csv,
       plan/PLAN_HASHES.json (write-once)
  H01  clean `full` embeddings and the 3 planted-cue injections val_plant_m30/m20/m10 of the pooled recipients
       (devu_work.embed_task) -> <enc>/arms/<arm>/<key>.birdnet_segments.npz
  H02  transplants clean_shap_31, clean_{tp,tp_pr}_{fnjv,fnjvplant}_r{0..R-1} (run_band.build_signals); needed for
       perch2n only (frozen reference of H07) -> <enc>/emb/<variant>/<key>.npz
  H06  truth (pamwsl bags) and bag logits of every linear head (arms x losses x seeds x checkpoints; numpy lin pooling
       with the LinearMIL clamp, rev_work.score_task arithmetic) on the H01 embeddings -> <enc>/truth_pooled.npz,
       <enc>/scores/{heads.json, heads_manifest.json, arm_<arm>__pooled.npy}
  H09  cue injection table (devu_report.table_b on the shared resampling matrix) -> <enc>/inputs/injection_h5.csv
  H07  fine-tuned Perch 2.0 and CNN (10 seeds) and the frozen reference on the core variants (clean_shap_31 + 4 R), the
       functions of experiments/dev_rev/ft_atest.py. --step VARIANTS (CPU, every scoring host): 32 kHz waveforms of the
       pooled recipients (ft_common.variant_worker, H00 FNJV donors) -> ft/var/, ft/truth_pooled.npz; SCORE --family F
       (hosts: config_ft_atest.yaml host_families): 60 checkpoints -> ft/<F>/scores/; FROZEN (CPU, after H02
       perch2n): perch2n heads (3 arms x frozen seeds x 2 checkpoints) on the H02 embeddings with run_band.bag_logits
       -> ft/frozen/scores/; ANALYZE (CPU): tracking per family and checkpoint and its ratio to the frozen reference
       with the shared stratified matrix (audit.stats.Resampler), seed resamples per model, two-level intervals,
       per-set rows -> ft/analysis/<family set>/{h07_results.json, regimes.csv, ...} (write-once; family set = the
       --family list joined by '-'). Parameter keys: h07 block (H07_REQUIRED).
The stage codes are not consecutive; they are names, not a count.

Layout (<root> = <audit runs root>/heldout or .../heldout_dryrun_adev)
  plan/recipients.json {pooled: [{key, set, site}], extra: {set: [keys]}}   plan/donors.csv   plan/PLAN_HASHES.json
  <enc>/arms/<arm>/..., <enc>/emb/<variant>/<key>.npz, <enc>/truth_pooled.npz
  <enc>/scores/heads.json, heads_manifest.json, arm_<arm>__pooled.npy [n_pooled, H, C]   <enc>/inputs/injection_h5.csv
  ft/var/<variant>/<key>.npy   ft/truth_pooled.npz   ft/<family | frozen>/{plan.json, donors.csv, heads_manifest.json,
  scores/}   ft/analysis/<family set>/{h07_results.json, regimes.csv, per_seed_tracking.csv, per_species_tracking.csv}

Command lines (env PAMWSL_RUNS_ROOT = the audit runs root; docs/REPRODUCE.md):
  python audit/heldout_run.py --stage H00                                            (CPU, minutes)
  python audit/heldout_run.py --stage H01 --encoder birdnet --shard i --nshards n    (BirdNET: CPU node)
  python audit/heldout_run.py --stage H01 --encoder perch2n                          (Perch: GPU)
  python audit/heldout_run.py --stage H02 --encoder perch2n                          (GPU)
  python audit/heldout_run.py --stage H06 --encoder E                                (CPU), then --stage H09
  python audit/heldout_run.py --stage H07 --step VARIANTS [--shard i --nshards n]    (CPU, every scoring host)
  python audit/heldout_run.py --stage H07 --step SCORE --family perch_partial --family perch_full   (GPU)
  python audit/heldout_run.py --stage H07 --step SCORE --family cnn                  (GPU server)
  python audit/heldout_run.py --stage H07 --step FROZEN                              (CPU, after H02 perch2n)
  python audit/heldout_run.py --stage H07 --step ANALYZE [--family F ...]            (CPU; per host with its families)
  python audit/heldout_run.py --dry-run-adev --stage H00 ...                         (development recordings)
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import signal
import socket
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from audit import roots, splits  # noqa: E402
from audit import stats as ST  # noqa: E402

DEFAULT_PARAMS = CODE_ROOT / "configs" / "test_run_params.md"
ENCODERS = ("birdnet", "perch2n")
STAGES = ("H00", "H01", "H02", "H06", "H07", "H09")
INJ_LEVELS = (-30.0, -20.0, -10.0)
class RunError(RuntimeError):
    pass


# ============================================================================================ requeue (USR1 / TERM)
REQUEUE_RC = 75                       # slurm/run_cpu.sh requeues a job whose driver exits 75
_SIG: Dict[str, Any] = {"critical": 0, "pending": None}


def _requeue_exit(signum) -> None:
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] [{os.environ.get('SLURM_JOB_ID', 'local')}] signal {signum}: "
          f"exit {REQUEUE_RC} for a requeue (completed units are kept)", flush=True)
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    finally:
        os._exit(REQUEUE_RC)


def _on_signal(signum, frame) -> None:  # noqa: ARG001
    if _SIG["critical"] > 0:
        _SIG["pending"] = signum                          # a write-once group is being written: exit after it
        return
    _requeue_exit(signum)


def install_requeue_handlers() -> List[str]:
    """USR1 / TERM -> exit 75 (as the other audit drivers). os._exit, so a stage blocked in a worker pool stops at
    once; every unit file is written atomically (temporary name + rename), so completed units stay and a requeued
    stage continues with the missing ones. SIGUSR1 does not exist on Windows (laptop tests)."""
    done = []
    for name in ("SIGUSR1", "SIGTERM"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), _on_signal)
            done.append(name)
    return done


@contextlib.contextmanager
def critical():
    """Hold back the requeue exit while a write-once group of outputs is written (never a half-written group). The
    groups are written at the very end of their stages, so a signal that arrived meanwhile is only logged and the
    stage ends normally (a requeue would only meet the complete write-once group and refuse)."""
    _SIG["critical"] += 1
    try:
        yield
    finally:
        _SIG["critical"] -= 1
        if _SIG["critical"] == 0 and _SIG["pending"] is not None:
            print(f"signal {_SIG['pending']} arrived while write-once outputs were written; they are complete, the "
                  f"stage ends normally", flush=True)
            _SIG["pending"] = None


def log(msg: str, path: Optional[Path] = None) -> None:
    line = f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] [{os.environ.get('SLURM_JOB_ID', 'local')}] {msg}"
    print(line, flush=True)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def write_once(path: Path, data: bytes, what: str) -> str:
    ST.ref_paths()
    import atest_common as AC
    return AC.write_once(path, data, what)


def dump_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(ST._jsonable(obj), indent=1), encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def sha256_file(p: Path) -> str:
    return splits.sha256_file(Path(p))


# ============================================================================================ variants
def core_variants(R: int) -> List[Dict[str, Any]]:
    """confirm_transplant.variants with R rounds (run_band names and ops)."""
    out = [{"name": "clean_shap_31", "recip": "clean", "op": "keep", "mask": 31}]
    for src in ("fnjv", "fnjvplant"):
        for r in range(int(R)):
            for op in ("tp", "tp_pr"):
                out.append({"name": f"clean_{op}_{src}_r{r}", "recip": "clean", "op": op, "band": "H", "donor": src,
                            "round": r})
    return out


# ============================================================================================ signals
def emb_worker(task: Dict[str, Any]) -> Dict[str, Any]:
    """run_band.emb_task for the test-run layout (transplants of run_band.build_signals)."""
    import torch
    import pamwsl.birdnet as bn
    from pamwsl.audio import birdnet_batch
    from run_band import build_signals
    t0 = time.perf_counter()
    emb = bn._WORKER_EMBEDDER
    if emb is None:
        raise RuntimeError("worker not initialised")
    count = 0
    for name, y in build_signals(task):
        out = Path(task["out_root"]) / name / f"{task['key']}.npz"
        if task["native"]:
            from devu_native import perch_native, validate_native
            e, s, nn, _ = perch_native(emb, torch.from_numpy(y).reshape(1, -1), int(task["sr"]))
            check = validate_native
        else:
            batch, s, nn = birdnet_batch(torch.from_numpy(y).reshape(1, -1), int(task["sr"]))
            e = emb.embed(batch)
            check = bn.validate_segments
        e = np.asarray(e, np.float32)
        check(e, s, nn, dim=emb.dim, where=str(out))
        bn.save_npz(out, e, s, nn)
        count += 1
    return {"key": task["key"], "n": count, "seconds": time.perf_counter() - t0}


def score_worker(task: Dict[str, Any]) -> Dict[str, Any]:
    """rev_work.score_task for the `<key>.birdnet_segments.npz` layout (rev_work.score_bag = LinearMIL clamp), stored as
    float32 [n, H, C]; an existing output is kept (restartable)."""
    import rev_work as RW
    import pamwsl.birdnet as bn
    out = Path(task["out_path"])
    if out.exists():
        return {"variant": task["variant"], "status": "exists"}
    s = RW._SCORER
    S = np.empty((len(task["keys"]), s["H"], s["C"]), np.float32)
    for i, k in enumerate(task["keys"]):
        p = Path(task["emb_dir"]) / bn.npz_name(k)
        e, _, _ = bn.load_npz(p)
        if e.ndim != 2 or e.shape[1] != s["dim"] or e.shape[0] == 0 or not np.all(np.isfinite(e)):
            raise ValueError(f"{p}: bad embeddings {e.shape}")
        S[i] = RW.score_bag(e)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npy")
    np.save(tmp, S)
    os.replace(tmp, out)
    return {"variant": task["variant"], "status": "done"}


# ============================================================================================ context
class HCtx:
    def __init__(self, encoder: Optional[str], dry: bool, plan_path: Path, profile: Optional[str] = None) -> None:
        import yaml
        from pamwsl.paths import load_paths
        from pamwsl.species import get_species_set
        ST.ref_paths()
        self.dry, self.encoder = bool(dry), encoder
        self.plan_path = Path(plan_path)
        self.plan_sha256 = sha256_file(self.plan_path)
        self.params = ST.read_params(self.plan_path)
        self.R = int(self.params["R"])
        self.paths = load_paths(profile)
        self.sset = get_species_set("anura15")
        self.species = list(self.sset.species)
        self.ucfg = yaml.safe_load((CODE_ROOT / "experiments/dev_used/config.yaml").read_text(encoding="utf-8"))
        self.bcfg = yaml.safe_load((CODE_ROOT / "experiments/dev_band/config.yaml").read_text(encoding="utf-8"))
        self.planted = list(self.ucfg["plant"]["planted_species"])
        self.donor_seed = str(self.bcfg["donor_seed"]) if self.dry else str(self.params["donor_seed"])
        self.root = roots.sub("heldout_dryrun_adev" if self.dry else "heldout")
        self.pooled_sets = ["adev"] if self.dry else list(self.params["sets"])
        self.tf_set = "tf437" if self.dry else "test_tf"
        if encoder:
            self.enc = self.ucfg["encoders"][encoder]
            self.sr, self.dim = int(self.enc["sample_rate"]), int(self.enc["dim"])
            self.native = bool(self.enc.get("native_windows"))
            self.eroot = self.root / encoder
            if self.native:
                from devu_native import use_native_validation
                use_native_validation()
        self.logfile = self.root / "logs" / f"driver_{encoder or 'all'}.log"

    def log(self, msg: str) -> None:
        log(msg, self.logfile)

    # signal specs (run_band.Ctx.plant_spec / bm10_spec; dev_used run.Ctx.plant_spec)
    def rb_plant_spec(self) -> Dict[str, Any]:
        p = self.ucfg["plant"]
        return {"band_hz": list(p["band_hz"]), "ref_band_hz": list(p["ref_band_hz"]), "order": int(p["order"]),
                "seed": int(p["seed"]), "level_db": float(self.bcfg["pc_level_db"])}

    def bm10_spec(self) -> Dict[str, Any]:
        return {"kind": "filt", "via_sr": int(self.ucfg["arms"]["bm10"]["via_sr"])}

    def arm_spec(self, arm: str) -> Dict[str, Any]:
        meas = self.ucfg["measure"]
        if arm == "full":
            return {"kind": "direct", "measure": meas}
        lv = {f"val_plant_m{abs(int(x))}": x for x in INJ_LEVELS}[arm]
        p = self.ucfg["plant"]
        return {"kind": "plant", "base": {"kind": "direct"}, "measure": meas,
                "plant": {"band_hz": list(p["band_hz"]), "ref_band_hz": list(p["ref_band_hz"]),
                          "order": int(p["order"]), "seed": int(p["seed"]), "level_db": float(lv)}}

    def extract_initargs(self):
        e = self.enc
        if e.get("perch"):
            return (str(self.paths[e["model_key"]]), e.get("model_sha256"), 1, None, "perch2", int(e["microbatch"]))
        return (str(self.paths[e["model_key"]]), e["model_sha256"], int(e["num_threads"]), e["max_batch"])


# ============================================================================================ test-run access
def open_stage(ctx: HCtx, stage: str, detail: str) -> None:
    """Test run: PAMWSL_TEST_RUN=1 must be set in this process (main() sets it); fail closed otherwise.
    Dry run: refuses while PAMWSL_TEST_RUN=1 is set."""
    if ctx.dry:
        if splits.test_run_enabled():
            raise RunError(f"dry run refuses to start while {splits.TEST_RUN_ENV}=1 is set in this process")
        return
    splits.require_test_run(f"heldout_run {stage}: {detail}")


def guard_dev(keys: Sequence[str]) -> None:
    """Dry run: every recipient must be development data by audit/splits.py (fail closed)."""
    bad = [k for k in keys if splits.is_heldout_key(str(k))]
    if bad:
        raise RunError(f"dry run: {len(bad)} keys are test-run data (audit/splits.py), e.g. {bad[:3]}")


# ============================================================================================ recipients
def recipient_tables(ctx: HCtx):
    """(FNJV train table, {set: table}) with columns key, audio_path, collection, label_code, strong_events.
    Test run: called only after open_stage."""
    import pandas as pd
    import devu_work as work
    from pamwsl.audio import nfc
    from pamwsl.data import load_anuraset_table, split_anuraset
    train, val, test_keys = work.load_tables(ctx.paths, ctx.sset, check_audio=True)
    s = ctx.sset
    cols = ["key", "audio_path", "collection", "label_code", "strong_events"]
    if ctx.dry:
        import confirm_transplant as CT
        from types import SimpleNamespace
        _, tf = CT.CCtx.tables(SimpleNamespace(paths=ctx.paths, sset=ctx.sset, species=ctx.species))
        tf = tf.assign(label_code="", strong_events=[[] for _ in range(len(tf))])
        val = val.copy()
        val["key"] = val["key"].astype(str)
        tabs = {"adev": val[cols].reset_index(drop=True), "tf437": tf[cols].reset_index(drop=True)}
        for t in tabs.values():
            guard_dev(t["key"])
        return train.reset_index(drop=True), tabs
    arep, tk2 = work.load_arep_table(ctx.paths, ctx.sset, check_audio=True)
    if tk2 != test_keys:
        raise RunError("test key sets differ between table loads")
    anura = load_anuraset_table(s.species, ctx.paths[s.anuraset_labels_key], ctx.paths[s.eval_audio_root_key],
                                check_audio=False)
    _, _, test = split_anuraset(anura, s.validation.test_size, s.validation.split_seed, s.validation.protocol)
    with_target = set(anura["key"].astype(str))
    meta = pd.read_csv(ctx.paths["anuraset_snippet_metadata"])
    tcols = [c for c in ctx.species if c in meta.columns]
    rows = []
    for fname, g in meta.groupby("fname"):
        key = nfc(Path(str(fname)).stem)
        if set(g["subset"].astype(str).str.strip().str.lower()) != {"test"} or key in with_target:
            continue
        if tcols and int(g[tcols].to_numpy().sum()) > 0:
            continue
        site = str(g["site"].iloc[0])
        rows.append({"key": key, "audio_path": str(Path(ctx.paths[s.eval_audio_root_key]) / site / f"{key}.wav"),
                     "collection": site, "label_code": "", "strong_events": []})
    tabs = {"arep": arep, "test": test, "test_tf": pd.DataFrame(rows)}
    for name in tabs:
        t = tabs[name].copy()
        t["key"] = t["key"].astype(str)
        tabs[name] = t[cols].sort_values("key").reset_index(drop=True)
    exp = ctx.params["n_expected"]
    hk = splits.heldout_keys()
    dev = set(val["key"].astype(str)) | set(train["key"].astype(str))
    for name, t in tabs.items():
        if len(t) != int(exp[name]):
            raise RunError(f"{name}: {len(t)} recordings, the parameter file says {exp[name]}")
        if hk is None or not set(t["key"]) <= hk:
            raise RunError(f"{name}: keys outside the test-run key list of audit/splits.py")
        if set(t["key"]) & dev:
            raise RunError(f"{name}: overlaps development data")
        miss = [p for p in t["audio_path"] if not Path(p).exists()]
        if miss:
            raise RunError(f"{name}: {len(miss)} wav files missing, e.g. {miss[:2]}")
    if set(tabs["test"]["key"]) != set(map(str, test_keys)):
        raise RunError("test table differs from the guarded test keys")
    return train.reset_index(drop=True), tabs


def read_recipients(ctx: HCtx) -> Dict[str, Any]:
    p = ctx.root / "plan" / "recipients.json"
    rec = json.loads(p.read_text(encoding="utf-8"))
    h = json.loads((ctx.root / "plan" / "PLAN_HASHES.json").read_text(encoding="utf-8"))
    for fn, k in (("recipients.json", "recipients_json"), ("donors.csv", "donors_csv")):
        if sha256_file(ctx.root / "plan" / fn) != h[k]:
            raise RunError(f"plan/{fn} changed since H00")
    if ctx.dry:
        guard_dev([r["key"] for r in rec["pooled"]] + [k for ks in rec["extra"].values() for k in ks])
    return rec


def pooled_table(ctx: HCtx, tabs) -> "Any":
    import pandas as pd
    return pd.concat([tabs[s].assign(set=s) for s in ctx.pooled_sets], ignore_index=True)


def tables_by_scope(ctx: HCtx):
    """{'pooled': table in recipients.json order, tf set: table}, after open_stage."""
    rec = read_recipients(ctx)
    train, tabs = recipient_tables(ctx)
    pt = pooled_table(ctx, tabs)
    if list(pt["key"]) != [r["key"] for r in rec["pooled"]]:
        raise RunError("recipient tables differ from plan/recipients.json")
    if list(tabs[ctx.tf_set]["key"]) != rec["extra"][ctx.tf_set]:
        raise RunError(f"{ctx.tf_set} differs from plan/recipients.json")
    return train, {"pooled": pt, ctx.tf_set: tabs[ctx.tf_set]}, rec


# ============================================================================================ H00
def stage_h00(ctx: HCtx) -> None:
    import pandas as pd
    import atest_transplant as AT
    import band_ops as BO
    train, tabs = recipient_tables(ctx)
    pt = pooled_table(ctx, tabs)
    keys = list(pt["key"])
    don, sp_list = AT.draw_donors(train, keys, ctx.donor_seed, ctx.R)
    rows = []
    for key, site in zip(pt["key"], pt["collection"].astype(str)):          # run_band.stage_plan field rule
        rng = np.random.default_rng(BO.seed_of(ctx.donor_seed, "field", key, "0"))
        cand = pt[pt["collection"].astype(str) != site].reset_index(drop=True)
        d = cand.iloc[int(rng.integers(len(cand)))]
        labs = sorted({e[2] for e in d["strong_events"]})
        rows.append({"key": key, "src": "field", "round": 0, "donor_key": str(d["key"]),
                     "donor_path": str(d["audio_path"]), "donor_species": " ".join(labs)})
    don = pd.concat([don, pd.DataFrame(rows)], ignore_index=True)
    if set(don.loc[don.src == "fnjv", "donor_key"]) - set(train["key"].astype(str)):
        raise RunError("an FNJV donor is not in the FNJV training table")
    rec = {"pooled": [{"key": k, "set": s, "site": c} for k, s, c in zip(pt["key"], pt["set"], pt["collection"])],
           "extra": {ctx.tf_set: list(tabs[ctx.tf_set]["key"])},
           "order": "A-dev table order (dry run)" if ctx.dry else "sets in plan order, sorted keys inside each set",
           "donor_seed": ctx.donor_seed, "R": ctx.R, "fnjv_species": sp_list, "plan_sha256": ctx.plan_sha256}
    pdir = ctx.root / "plan"
    rsha = write_once(pdir / "recipients.json", json.dumps(rec, indent=1).encode("utf-8"), "recipients.json")
    dsha = write_once(pdir / "donors.csv", don.to_csv(index=False, lineterminator="\n").encode("utf-8"), "donors.csv")
    write_once(pdir / "PLAN_HASHES.json", json.dumps({"recipients_json": rsha, "donors_csv": dsha, "n_pooled": len(pt),
                                                      "n_donor_rows": len(don)}, indent=1, sort_keys=True)
               .encode("utf-8"), "PLAN_HASHES.json")
    ctx.log(f"H00: pooled {pt['set'].value_counts().to_dict()}, {ctx.tf_set} {len(tabs[ctx.tf_set])}; "
            f"donor rows {len(don)}; recipients {rsha[:16]} donors {dsha[:16]}")


# ============================================================================================ H01, H02
def _shard(items: Sequence[Any], shard: int, nshards: int) -> List[Any]:
    return [x for i, x in enumerate(items) if i % int(nshards) == int(shard)]


def stage_h01(ctx: HCtx, shard: int, nshards: int) -> None:
    import devu_work as work
    from pamwsl.birdnet import init_extract_worker, npz_name
    from pamwsl.units import run_pool
    _, tabs, _ = tables_by_scope(ctx)
    tasks = []
    arms = ["full"] + [f"val_plant_m{abs(int(x))}" for x in INJ_LEVELS]
    for arm in arms:
        d = ctx.eroot / "arms" / arm
        for r in _shard(tabs["pooled"].to_dict("records"), shard, nshards):
            out = d / npz_name(r["key"])
            if not out.exists():
                tasks.append({"key": r["key"], "audio_path": r["audio_path"], "cache": arm,
                              "arm": ctx.arm_spec(arm), "out_path": str(out),
                              "native_fn": ctx.enc.get("native_fn") if ctx.native else None})
    ctx.log(f"H01 shard {shard}/{nshards}: {len(tasks)} embeddings to write")
    if tasks:
        outs = run_pool(work.embed_task, tasks, workers=int(ctx.enc["extract_workers"]),
                        initializer=init_extract_worker, initargs=ctx.extract_initargs(), log=ctx.log)
        stats = ctx.eroot / "arms" / f"stats_shard{shard}.jsonl"
        with open(stats, "a", encoding="utf-8") as fh:
            for o in outs:
                if o.ok:
                    fh.write(json.dumps(o.result, default=str) + "\n")
        bad = [o for o in outs if not o.ok]
        for o in bad[:20]:
            ctx.log(f"H01 FAILED {tasks[o.index]['cache']}:{tasks[o.index]['key']}: {o.error}")
        if bad:
            raise RunError(f"H01: {len(bad)} embeddings failed")


def stage_variant_emb(ctx: HCtx, stage: str, shard: int, nshards: int) -> None:
    import pandas as pd
    from pamwsl.birdnet import init_extract_worker
    from pamwsl.units import run_pool
    _, tabs, _ = tables_by_scope(ctx)
    pt = tabs["pooled"]
    don = pd.read_csv(ctx.root / "plan" / "donors.csv", keep_default_na=False, dtype={"key": str, "donor_key": str})
    vlist = core_variants(ctx.R)
    out_root = ctx.eroot / "emb"
    tasks = []
    for r in _shard(pt.to_dict("records"), shard, nshards):
        todo = [v["name"] for v in vlist if not (out_root / v["name"] / f"{r['key']}.npz").exists()]
        if todo:
            tasks.append({"key": r["key"], "audio_path": r["audio_path"], "sr": ctx.sr, "cfg": ctx.bcfg,
                          "variants": vlist, "todo": todo, "plant": ctx.rb_plant_spec(),
                          "plant_donor": ctx.rb_plant_spec(), "bm10": ctx.bm10_spec(), "planted": ctx.planted,
                          "donors": don[don["key"] == r["key"]].to_dict("records"), "out_root": str(out_root),
                          "native": ctx.native})
    workers = int(os.environ.get("REFB_WORKERS", ctx.enc["extract_workers"]))
    ctx.log(f"{stage} shard {shard}/{nshards}: {len(vlist)} variants, {len(tasks)} recordings with work")
    if tasks:
        outs = run_pool(emb_worker, tasks, workers=workers, initializer=init_extract_worker,
                        initargs=ctx.extract_initargs(), log=ctx.log)
        bad = [o for o in outs if not o.ok]
        for o in bad[:20]:
            ctx.log(f"{stage} FAILED {tasks[o.index]['key']}: {o.error}")
        if bad:
            raise RunError(f"{stage}: {len(bad)} recordings failed")
    miss = [(v["name"], r["key"]) for r in _shard(pt.to_dict("records"), shard, nshards) for v in vlist
            if not (out_root / v["name"] / f"{r['key']}.npz").exists()]
    if miss:
        raise RunError(f"{stage}: {len(miss)} embeddings missing, e.g. {miss[:3]}")


# ============================================================================================ H06
def build_truth(ctx: HCtx, table, out: Path) -> None:
    import soundfile as sf
    from pamwsl.bags import build_bags
    from pamwsl.birdnet import EmbeddingStore
    t = table.assign(source="ANURASET")
    bags = build_bags(t, {"ANURASET": EmbeddingStore([ctx.eroot / "arms" / "full"], "eval")}, ctx.species,
                      dim=ctx.dim)
    if [b.key for b in bags] != list(t["key"]):
        raise RunError(f"{out.name}: bag order differs from the table")
    data = {"keys": np.array(list(t["key"])), "n_inst": np.array([b.n_instances for b in bags], dtype=np.int64),
            "Y_bag": np.stack([b.eval_target.numpy() > 0 for b in bags]),
            "Y_seg": np.concatenate([b.segment_target for b in bags], axis=0) > 0,
            "site": np.array(list(t["collection"].astype(str))),
            "seconds": np.array([float(sf.info(str(p)).duration) for p in t["audio_path"]])}
    if out.exists():
        old = np.load(out)
        if any(not np.array_equal(old[k], v) for k, v in data.items()):
            raise RunError(f"{out} exists with other content")
        return
    _savez_atomic(out, data)


def _tmp_name(out: Path) -> Path:
    """Temporary name unique per host and process (parallel shards never share a temporary file)."""
    return out.with_name(f"{out.stem}.tmp_{socket.gethostname()}_{os.getpid()}{out.suffix}")


def _savez_atomic(out: Path, data: Dict[str, Any]) -> None:
    """np.savez into a unique temporary file of the same folder, then an atomic rename (same content from any
    writer: parallel writers of the same file are harmless)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_name(out)
    try:
        np.savez(tmp, **data)
        os.replace(tmp, out)
    finally:
        if tmp.exists():
            tmp.unlink()


def require_params(params: Dict[str, Any], req: Dict[str, Tuple[type, str]], what: str) -> None:
    """The audit/stats.py rule for the keys of one stage: every key present, not null, of its type."""
    bad = []
    for path, (typ, _) in req.items():
        try:
            v = ST._get(params, path)
        except KeyError:
            bad.append(f"{path}: missing")
            continue
        if v is None:
            bad.append(f"{path}: null")
        elif isinstance(v, bool) and typ is not bool or typ is float and not isinstance(v, (int, float)) \
                or typ is not float and not isinstance(v, typ):
            bad.append(f"{path}: {type(v).__name__}, want {typ.__name__}")
    if bad:
        raise ST.ParamsError(f"{what}: run parameters incomplete: " + "; ".join(bad))


def run_scoring(ctx: HCtx, hpath: Path, tasks: List[Dict[str, Any]], what: str) -> None:
    import rev_work as RW
    from pamwsl.units import run_pool
    if not tasks:
        return
    Path(tasks[0]["out_path"]).parent.mkdir(parents=True, exist_ok=True)
    outs = run_pool(score_worker, tasks, workers=int(os.environ.get("AUDIT_SCORE_WORKERS", 8)),
                    initializer=RW.init_score_worker, initargs=(str(hpath), ctx.dim, len(ctx.species)), log=ctx.log)
    bad = [o for o in outs if not o.ok]
    for o in bad:
        ctx.log(f"{what} FAILED {tasks[o.index]['variant']}: {o.error}")
    if bad:
        raise RunError(f"{what}: {len(bad)} score sets failed")


def _check_head_files(heads: Sequence[Dict[str, Any]], what: str) -> None:
    bad = [h["path"] for h in heads if not Path(h["path"]).is_file() or not (Path(h["path"]).parent / "DONE").exists()]
    if bad:
        raise RunError(f"{what}: {len(bad)} head checkpoints missing or unit not DONE, e.g. {bad[:2]}")


def head_list(ctx: HCtx) -> List[Dict[str, Any]]:
    """Linear heads trained on all archive files: arms x losses x seeds x checkpoints of the parameter file."""
    h, u = ctx.params["heads"], roots.u_run(ctx.encoder)
    return [{"family": "refs", "arm": arm, "loss": loss, "seed": int(sd), "ck": ck, "fold": None,
             "path": (u / "heads" / f"{arm}__{loss}__s{int(sd)}" / f"{ck}.pt").as_posix(), "model": {"kind": "linear"}}
            for arm in h["u_arms"] for loss in h["losses"] for sd in h["seeds"] for ck in h["checkpoints"]]


def stage_h06(ctx: HCtx) -> None:
    """Truth of the pooled recipients and bag logits of the linear heads on the H01 embeddings (clamped: LinearMIL)."""
    _, tabs, _ = tables_by_scope(ctx)
    build_truth(ctx, tabs["pooled"], ctx.eroot / "truth_pooled.npz")
    heads = head_list(ctx)
    _check_head_files(heads, "H06")
    sdir = ctx.eroot / "scores"
    sdir.mkdir(parents=True, exist_ok=True)
    hpath = sdir / "heads.json"
    write_once(hpath, json.dumps(heads, indent=1).encode("utf-8"), "scores/heads.json")
    man = {"n_heads": len(heads), "heads": [{"path": h["path"], "sha256": sha256_file(Path(h["path"]))} for h in heads]}
    write_once(sdir / "heads_manifest.json", json.dumps(man, indent=1).encode("utf-8"), "heads_manifest.json")
    keys = list(tabs["pooled"]["key"])
    tasks = [{"variant": f"arm_{arm}__pooled", "emb_dir": str(ctx.eroot / "arms" / arm), "keys": keys,
              "out_path": str(sdir / f"arm_{arm}__pooled.npy")}
             for arm in ["full"] + [f"val_plant_m{abs(int(x))}" for x in INJ_LEVELS]]
    run_scoring(ctx, hpath, tasks, "H06")
    ctx.log(f"H06: {len(heads)} heads x {len(tasks)} score sets")


# ============================================================================================ H07
H07_STEPS = ("VARIANTS", "SCORE", "FROZEN", "ANALYZE")
H07_REQUIRED: Dict[str, Tuple[type, str]] = {
    "h07.families": (list, "FT / CNN families (perch_partial, perch_full, cnn)"),
    "h07.seeds": (list, "training seeds of every family (0-9; = config_ft.yaml)"),
    "h07.checkpoints": (list, "checkpoints scored (best_micro, last)"),
    "h07.primary_checkpoint": (str, "checkpoint of the H07 estimate (best_micro); the others are sensitivity"),
    "h07.frozen_seeds": (list, "seeds of the frozen Perch reference heads (0-9)"),
    "h07.reference_ck_frozen": (str, "checkpoint of the frozen reference in every contrast (best_micro)"),
    "h07.species_list": (list, "fixed A-dev species list of the FT tracking (perch2n dev_band A-dev read-out)"),
    "h07.planted_kept": (list, "fixed planted species of the control"),
    "h07.min_donor_pairs": (int, "pairs with a recipient lacking the species (development: 20)"),
    "h07.seed_boot_seed": (str, "seed string of the seed resamples (band_ops.seed_of(., 'seeds', model))"),
}
FROZEN_ARMS = ("full", "bm10", "plant_m20")


def _fa():
    """experiments/dev_rev/ft_atest.py (imports ft_common, which puts dev_band / dev_used / native_input on sys.path)."""
    ST.ref_paths()
    import ft_atest as FA
    return FA


def h07_params(ctx: HCtx) -> Dict[str, Any]:
    require_params(ctx.params, H07_REQUIRED, "H07")
    P = ctx.params["h07"]
    if P["primary_checkpoint"] not in P["checkpoints"] or P["reference_ck_frozen"] not in P["checkpoints"]:
        raise ST.ParamsError("h07: primary_checkpoint / reference_ck_frozen not in h07.checkpoints")
    return P


def param_checks(params: Dict[str, Any]) -> Dict[str, Any]:
    """Parameter-file checks beyond audit.stats.validate_params (run by `python -m audit.stats check-params`): the
    keys of H07 (H07_REQUIRED + the checkpoint rule) and the static rules the stages would only meet at run time (the
    h07 seeds / checkpoints of config_ft.yaml, the host of every h07 family, the arms H07 FROZEN reads). Raises
    ParamsError."""
    import yaml
    from types import SimpleNamespace
    ST.validate_params(params)
    P = h07_params(SimpleNamespace(params=params))
    bad = []
    for need in FROZEN_ARMS:
        if need not in params["heads"]["u_arms"]:
            bad.append(f"arm {need} missing in heads.u_arms")
    ft = yaml.safe_load((CODE_ROOT / "experiments/dev_rev/config_ft.yaml").read_text(encoding="utf-8"))
    fta = yaml.safe_load((CODE_ROOT / "experiments/dev_rev/config_ft_atest.yaml").read_text(encoding="utf-8"))
    placed = {f for fs in fta["atest"]["adev_mode"]["host_families"].values() for f in fs}
    for f in P["families"]:
        if f not in ft["families"]:
            bad.append(f"h07 family {f} not in config_ft.yaml")
        elif [int(s) for s in ft["families"][f]["seeds"]] != [int(s) for s in P["seeds"]]:
            bad.append(f"h07.seeds != config_ft.yaml {f} seeds")
        if f not in placed:
            bad.append(f"h07 family {f} has no host (config_ft_atest.yaml host_families)")
    if list(ft["checkpoints"]) != list(P["checkpoints"]):
        bad.append("h07.checkpoints != config_ft.yaml checkpoints")
    if bad:
        raise ST.ParamsError("parameter checks: " + "; ".join(bad))
    return {"h07_required": sorted(H07_REQUIRED), "static_rules": "pass"}


def h07_root(ctx: HCtx) -> Path:
    return ctx.root / "ft"


def h07_names(ctx: HCtx) -> List[str]:
    return [v["name"] for v in core_variants(ctx.R)]


def h07_host_ok(profile: str, family: str) -> None:
    """Host of every family (config_ft_atest.yaml atest.adev_mode.host_families): Perch families on the Slurm cluster, CNN on the GPU server."""
    hf = _fa().read_config()["atest"]["adev_mode"]["host_families"]
    if family not in hf.get(profile, []):
        raise RunError(f"H07 {family} is scored on {[h for h, fs in hf.items() if family in fs]} (config_ft_atest.yaml), "
                       f"not on {profile}")


def h07_donors(ctx: HCtx):
    """FNJV rows of plan/donors.csv (H00), file order (the core variants use no field donor)."""
    import pandas as pd
    don = pd.read_csv(ctx.root / "plan" / "donors.csv", keep_default_na=False, dtype={"key": str, "donor_key": str})
    don = don[don["src"].astype(str) == "fnjv"].reset_index(drop=True)
    don["round"] = don["round"].astype(int)
    return don


def _write_plan_copy(ctx: HCtx, root: Path, keys: Sequence[str], don) -> None:
    """plan.json / donors.csv of a score root (the confirm_transplant.Data layout), write-once."""
    write_once(root / "plan.json", json.dumps({"keys": list(keys), "variants": core_variants(ctx.R)}, indent=1)
               .encode("utf-8"), f"{root.name}/plan.json")
    write_once(root / "donors.csv", don.to_csv(index=False, lineterminator="\n").encode("utf-8"),
               f"{root.name}/donors.csv")


def h07_truth(ctx: HCtx, pt) -> Path:
    """Recording-level presence of the pooled recipients (atest_transplant.truth_matrix = pamwsl eval_target).
    Safe when VARIANTS is sharded: every shard writes the same content through its own temporary file
    (host + pid) and an atomic rename; an existing file must hold the same content (checked after the rename too)."""
    import atest_transplant as AT
    out = h07_root(ctx) / "truth_pooled.npz"
    data = {"keys": np.array([str(k) for k in pt["key"]]), "Y_bag": AT.truth_matrix(pt, ctx.species),
            "set": np.array([str(s) for s in pt["set"]]), "site": np.array([str(s) for s in pt["collection"]]),
            "species": np.array(ctx.species)}

    def same() -> bool:
        with np.load(out) as old:
            return set(old.files) == set(data) and all(np.array_equal(old[k], v) for k, v in data.items())
    if out.exists():
        if not same():
            raise RunError(f"{out} exists with other content")
        return out
    _savez_atomic(out, data)
    if not same():
        raise RunError(f"{out}: content differs after writing (another writer with other content)")
    return out


def stage_h07_variants(ctx: HCtx, shard: int, nshards: int, workers: Optional[int] = None) -> None:
    """Core-variant waveforms at 32 kHz of the pooled recipients with the development code path (ft_common.variant_worker
    = run_band.build_signals) and the H00 FNJV donors (paths remapped by donor key on this host) -> ft/var/."""
    import pandas as pd
    F = _fa().F
    train, tabs, _ = tables_by_scope(ctx)
    pt = tabs["pooled"]
    don = h07_donors(ctx)
    tr = train.copy()
    tr["key"] = tr["key"].astype(str)
    Tfn = F.Tables(train=tr, adev=pd.DataFrame({"key": []}), heldout=pd.DataFrame({"key": []}),
                   test_keys=frozenset(), arep_keys=frozenset())
    vl = core_variants(ctx.R)
    names = [v["name"] for v in vl]
    out_root = h07_root(ctx) / "var"
    mine = _shard(pt.to_dict("records"), shard, nshards)
    tasks = []
    for r in mine:
        todo = [n for n in names if not (out_root / n / f"{r['key']}.npy").exists()]
        if todo:
            tasks.append({"key": r["key"], "audio_path": r["audio_path"], "sr": F.SR, "cfg": ctx.bcfg, "variants": vl,
                          "todo": todo, "plant": ctx.rb_plant_spec(), "plant_donor": ctx.rb_plant_spec(),
                          "bm10": ctx.bm10_spec(), "planted": ctx.planted,
                          "donors": [F.remap_donor(Tfn, d) for d in don[don["key"] == r["key"]].to_dict("records")],
                          "out_root": str(out_root)})
    workers = int(os.environ.get("AUDIT_H07_WORKERS", 8)) if workers is None else int(workers)
    ctx.log(f"H07 VARIANTS shard {shard}/{nshards}: {len(names)} variants, {len(tasks)} recordings with work")
    if workers <= 1:
        for t in tasks:
            F.variant_worker(t)
    else:
        F.run_cpu_pool(F.variant_worker, tasks, workers, "H07 VARIANTS")
    miss = [(n, r["key"]) for r in mine for n in names if not (out_root / n / f"{r['key']}.npy").exists()]
    if miss:
        raise RunError(f"H07 VARIANTS: {len(miss)} waveforms missing, e.g. {miss[:3]}")
    h07_truth(ctx, pt)


def stage_h07_score(ctx: HCtx, family: str, fctx=None, check_host: bool = True) -> None:
    """The 60 checkpoints of one family (3 arms x 10 seeds x 2 checkpoints) on the core variants of the pooled
    recipients (ft_atest.score_family) -> ft/<family>/scores/. Dry run: parity with the A-dev scores of ft_rev.py / cnn_rev.py."""
    FA = _fa()
    F = FA.F
    P = h07_params(ctx)
    if family not in P["families"]:
        raise RunError(f"H07: {family} is not a family of the parameter file {P['families']}")
    if check_host:
        h07_host_ok(ctx.paths.profile, family)
    if fctx is None:
        fctx = F.FTContext(F.read_yaml(F.CONFIG), profile=ctx.paths.profile, runs_root=str(roots.base()))
        if Path(fctx.root).as_posix() != roots.sub("ft").as_posix():
            raise RunError(f"FT root {fctx.root} is not the audit root {roots.sub('ft')}")
    fam = fctx.family_cfg(family)
    if [int(s) for s in fam["seeds"]] != [int(s) for s in P["seeds"]]:
        raise RunError(f"H07 {family}: config seeds {fam['seeds']} differ from the parameter file {P['seeds']}")
    if list(fctx.cfg["checkpoints"]) != list(P["checkpoints"]):
        raise RunError("H07: config checkpoints differ from the parameter file")
    heads = F.heads_list(fctx, family, partial_ok=False)
    FA.check_seed_order(heads, fctx.cfg["arms"], fctx.cfg["checkpoints"], fam["seeds"])
    rec = read_recipients(ctx)
    keys = [r["key"] for r in rec["pooled"]]
    names = h07_names(ctx)
    wave = h07_root(ctx) / "var"
    miss = [(n, k) for n in names for k in keys if not (wave / n / f"{k}.npy").exists()]
    if miss:
        raise RunError(f"H07 SCORE: {len(miss)} waveforms missing (run --step VARIANTS on this host), e.g. {miss[:2]}")
    root = h07_root(ctx) / family
    sdir = root / "scores"
    files = []
    for h in heads:
        meta = json.loads((Path(h["path"]) / "model.json").read_text(encoding="utf-8"))
        files += [Path(h["path"]) / "model.json", Path(h["path"]) / meta["weights"]]
    write_once(root / "heads_manifest.json", json.dumps({"family": family, "files": [
        {"path": str(p), "sha256": sha256_file(p)} for p in files]}, indent=1).encode("utf-8"),
        f"ft/{family}/heads_manifest.json")
    write_once(sdir / "heads.json", json.dumps(heads, indent=1).encode("utf-8"), f"ft/{family}/scores/heads.json")
    _write_plan_copy(ctx, root, keys, h07_donors(ctx))
    FA.score_family(heads, keys, wave, names, sdir, int(fam["recipe"]["score_batch"]), f"H07 {family}",
                    species=ctx.species)
    ctx.log(f"H07 SCORE {family}: {len(heads)} checkpoints x {len(names)} variants x {len(keys)} recipients")
    if ctx.dry:
        ref = roots.sub("ft", family, "adev")
        if (ref / "scores" / "heads.json").exists():
            have = [n for n in names if (ref / "scores" / f"{n}.npy").exists()]
            dump_json(root / "DRYRUN_PARITY_H07.json", dict(FA.score_parity(sdir, keys, ref, heads, have),
                                                            family=family, reference=str(ref)))


def stage_h07_frozen(ctx: HCtx) -> None:
    """Frozen Perch 2.0 reference: the main perch2n linear heads (arms full / bm10 / plant_m20, parameter-file frozen seeds,
    BCE, both checkpoints) on the H02 perch2n embeddings of the core variants with run_band.bag_logits (= the
    arithmetic of frozen_toaster_ft.py FROZENREF) -> ft/frozen/scores/. Dry run: parity with FROZENREF."""
    import torch
    import pamwsl.birdnet as bn
    import run_band as RB
    P = h07_params(ctx)
    u = roots.u_run("perch2n")
    heads, Ws, bs = [], [], []
    for arm in FROZEN_ARMS:
        for sd in P["frozen_seeds"]:
            for ck in P["checkpoints"]:
                p = u / "heads" / f"{arm}__bce__s{int(sd)}" / f"{ck}.pt"
                if not p.is_file() or not (p.parent / "DONE").exists():
                    raise RunError(f"frozen head missing or unit not DONE: {p}")
                st = torch.load(p, map_location="cpu", weights_only=True)
                Ws.append(st["linear.weight"].numpy().astype(np.float64))
                bs.append(st["linear.bias"].numpy().astype(np.float64))
                heads.append({"arm": arm, "loss": "bce", "seed": int(sd), "ck": ck, "path": str(p)})
    H, C = len(heads), len(ctx.species)
    Wall, ball = np.concatenate(Ws, 0), np.concatenate(bs, 0)
    rec = read_recipients(ctx)
    keys = [r["key"] for r in rec["pooled"]]
    names = h07_names(ctx)
    eroot = ctx.root / "perch2n" / "emb"
    root = h07_root(ctx) / "frozen"
    sdir = root / "scores"
    write_once(root / "heads_manifest.json", json.dumps({"family": "frozen", "files": [
        {"path": h["path"], "sha256": sha256_file(Path(h["path"]))} for h in heads]}, indent=1).encode("utf-8"),
        "ft/frozen/heads_manifest.json")
    write_once(sdir / "heads.json", json.dumps(heads, indent=1).encode("utf-8"), "ft/frozen/scores/heads.json")
    _write_plan_copy(ctx, root, keys, h07_donors(ctx))
    for v in names:
        out = sdir / f"{v}.npy"
        if out.exists():
            continue
        S = np.empty((len(keys), H, C), np.float32)
        for i, k in enumerate(keys):
            e, _, _ = bn.load_npz(eroot / v / f"{k}.npz")
            if e.ndim != 2 or e.shape[1] != Wall.shape[1] or e.shape[0] == 0 or not np.all(np.isfinite(e)):
                raise RunError(f"{eroot / v / k}.npz: bad embeddings {e.shape}")
            S[i] = RB.bag_logits(e, Wall, ball, H, C)
        tmp = out.with_suffix(".tmp.npy")
        np.save(tmp, S)
        os.replace(tmp, out)
    ctx.log(f"H07 FROZEN: {H} heads x {len(names)} variants x {len(keys)} recipients")
    if ctx.dry:
        ref = roots.sub("ft", "frozen_ref", "perch2n")
        if (ref / "scores" / "heads.json").exists():
            have = [n for n in names if (ref / "scores" / f"{n}.npy").exists()]
            dump_json(root / "DRYRUN_PARITY_H07.json", dict(_fa().score_parity(sdir, keys, ref, heads, have),
                                                            family="frozen", reference=str(ref)))


def h07_data(ctx: HCtx, root: Path, keys: Sequence[str], don, Y: np.ndarray, counts: np.ndarray,
             sp_mean: Sequence[str], planted_kept: Sequence[str]):
    """confirm_transplant.Data on an H07 score root without its file conventions: keys of the parameter file, FNJV donors of
    H00, absent = recipient lacks the species (truth), bw = the shared recording matrix (audit.stats.Resampler)."""
    import confirm_transplant as CT
    from types import SimpleNamespace
    D = object.__new__(CT.Data)
    D.ctx = SimpleNamespace(planted=list(ctx.planted), species=list(ctx.species))
    D.root = Path(root)
    D.plan = {"keys": list(keys)}
    D.keys = list(keys)
    D.n = len(D.keys)
    D.heads = json.loads((D.root / "scores" / "heads.json").read_text(encoding="utf-8"))
    D.sp = list(ctx.species)
    D.planted = np.array([s in set(ctx.planted) for s in D.sp])
    D.don = don.copy()
    D._raw = {}
    D.bw = np.asarray(counts, np.float64).copy()
    S = len({int(h["seed"]) for h in D.heads})
    D.sw = np.full((D.bw.shape[0], S), 1.0 / S)
    D.sp_mean, D.planted_kept = list(sp_mean), list(planted_kept)
    D.absent = (~np.asarray(Y, bool)).astype(np.float64)
    return D


def stage_h07_analyze(ctx: HCtx, families: Sequence[str] = ()) -> Dict[str, Any]:
    """Delta_R = rho_frozen(reference ck) - rho_m(ck) per family and checkpoint (ft_atest.analyze_core): shared
    stratified recording matrix (A-rep / test; dry run: one stratum, the development B and seed), seed resamples per model,
    two-level and recordings-only intervals, planted-control precondition, per-set values (block of the matrix).
    Families: --family or every parameter-file family with scores on this host (results of each family vs the frozen
    reference do not depend on the other families)."""
    import pandas as pd
    import warnings
    FA = _fa()
    P = h07_params(ctx)
    rec = read_recipients(ctx)
    keys = [r["key"] for r in rec["pooled"]]
    sets = [r["set"] for r in rec["pooled"]]
    tp = h07_root(ctx) / "truth_pooled.npz"
    with np.load(tp) as t:
        if [str(k) for k in t["keys"]] != keys:
            raise RunError(f"{tp}: keys differ from plan/recipients.json")
        Y = t["Y_bag"].astype(bool)
    for enc in ENCODERS:                                      # cross-check with the H06 truth where it exists
        p = ctx.root / enc / "truth_pooled.npz"
        if p.exists():
            with np.load(p) as t2:
                if [str(k) for k in t2["keys"]] != keys or not np.array_equal(t2["Y_bag"].astype(bool), Y):
                    raise RunError(f"H07 truth differs from {p}")
    B, seed = (int(ctx.bcfg["bootstrap"]), int(ctx.bcfg["boot_seed"])) if ctx.dry else \
        (int(ctx.params["B"]), int(ctx.params["boot_seed"]))
    rs = ST.Resampler(sets, B, seed)
    don = h07_donors(ctx)
    names = h07_names(ctx)
    fams = list(families) or [f for f in P["families"] if (h07_root(ctx) / f / "scores" / "heads.json").exists()]
    bad = [f for f in fams if f not in P["families"]]
    if bad or not fams or len(set(fams)) != len(fams):
        raise RunError(f"H07 ANALYZE: families {fams} (parameter file {P['families']})")
    out = h07_analysis_dir(ctx, fams)                      # write-once, named by the family set
    ST.refuse_existing([out / n for n in H07_ANALYSIS_FILES], f"H07 ANALYZE {out.name}")
    models = ["frozen"] + fams
    for m in models:
        miss = [n for n in names if not (h07_root(ctx) / m / "scores" / f"{n}.npy").exists()]
        if miss:
            raise RunError(f"H07 ANALYZE: {m} lacks scores {miss[:3]}")
    Ds = {m: h07_data(ctx, h07_root(ctx) / m, keys, don, Y, rs.counts, P["species_list"], P["planted_kept"])
          for m in models}
    cks = list(P["checkpoints"])
    for m, D in Ds.items():
        FA.check_data(D, P["frozen_seeds"] if m == "frozen" else P["seeds"], cks, keys, don)
        if FA.rounds_of(D) != ctx.R:
            raise RunError(f"H07 {m}: {FA.rounds_of(D)} donor rounds, the parameter file says {ctx.R}")
    planted = list(P["planted_kept"])
    used, counts = FA.species_used(Ds["frozen"], P["species_list"], "pairs", int(P["min_donor_pairs"]))
    if not used:
        raise RunError("H07: no species with enough donor pairs")
    sws = {m: FA.seed_weights(m, len(P["frozen_seeds"] if m == "frozen" else P["seeds"]), B, str(P["seed_boot_seed"]))
           for m in models}
    ref_ck = str(P["reference_ck_frozen"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = FA.analyze_core(Ds, cks, used, planted, sws, ref_ck)
    results = []
    fz = res["stats"][("frozen", ref_ck)]
    for m in fams:
        for ck in cks:
            c, st = res["contrasts"][(m, ck)], res["stats"][(m, ck)]
            lo_f, lo_m = ST.interval(fz["C_b2"])[0], ST.interval(st["C_b2"])[0]
            results.append({"family": m, "ck": ck, "frozen_ck": ref_ck,
                            "role": "estimate" if ck == P["primary_checkpoint"] else "sensitivity",
                            "delta_R": float(c["delta_R"]), "two_level": FA.iv(c["delta_R_b2"]),
                            "recordings_only": FA.iv(c["delta_R_b1"]), "rho_m": float(st["rho"]),
                            "rho_frozen": float(fz["rho"]), "T_m": float(st["T"]), "C_m": float(st["C"]),
                            "T_frozen": float(fz["T"]), "C_frozen": float(fz["C"]),
                            "precondition": {"ok": bool(lo_f > 0 and lo_m > 0), "C_lo95_frozen_two_level": lo_f,
                                             "C_lo95_m_two_level": lo_m}})
    per_set = []
    for s in sorted(set(sets)):
        mask = np.array([x == s for x in sets], float)
        keep = {m: D.absent.copy() for m, D in Ds.items()}
        try:
            for m, D in Ds.items():
                D.absent = keep[m] * mask[:, None]
            used_s, _ = FA.species_used(Ds["frozen"], P["species_list"], "pairs", int(P["min_donor_pairs"]))
            if not used_s:
                per_set.append({"set": s, "n": int(mask.sum()), "note": "no species with enough donor pairs"})
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                rs_ = FA.analyze_core(Ds, cks, used_s, planted, {}, ref_ck)
            for (m, ck), c in rs_["contrasts"].items():
                per_set.append({"set": s, "n": int(mask.sum()), "family": m, "ck": ck, "species": " ".join(used_s),
                                "delta_R": float(c["delta_R"]), "recordings_only": FA.iv(c["delta_R_b1"])})
        finally:
            for m, D in Ds.items():
                D.absent = keep[m]
    seed_rows, sp_rows = [], []
    for m, D in Ds.items():
        seeds = FA.heads_seeds(D, "full", cks[0])
        for ck in cks:
            st = res["stats"][(m, ck)]
            for j, r in enumerate(FA.per_seed_stats(D, st, used, planted)):
                for q in ("primary", "control", "ratio"):
                    pt_, b = r[q]
                    seed_rows.append({"model": m, "seed": seeds[j], "ck": ck, "quantity": q, "est": pt_,
                                      "lo": ST.interval(b)[0], "hi": ST.interval(b)[1]})
            for s in used:
                sp_rows.append({"model": m, "ck": ck, "species": s, "pairs_recipient_lacking_s": counts[s],
                                "T_s": st["T_species"][s]})
    csv = lambda rows: pd.DataFrame(rows).to_csv(index=False, lineterminator="\n").encode("utf-8")  # noqa: E731
    files = {"regimes.csv": csv(FA.secondary_rows(res, fams, cks, used, planted, ref_ck=ref_ck)),
             "per_seed_tracking.csv": csv(seed_rows), "per_species_tracking.csv": csv(sp_rows)}
    summary = {"info": {"plan_sha256": ctx.plan_sha256, "dry": ctx.dry, "R": ctx.R, "B": B, "boot_seed": seed,
                        "resampling_sha256": rs.sha256(), "strata": sorted(set(sets)), "n": len(keys),
                        "families": fams, "species_used": used, "pair_counts": counts, "planted_kept": planted,
                        "seed_boot_seed": P["seed_boot_seed"], "variants": names,
                        "seed_weight_sha256": {m: hashlib.sha256(w.tobytes()).hexdigest() for m, w in sws.items()}},
               "results": results, "per_set": per_set}
    if ctx.dry:                                    # point estimates vs the development read-out of frozen_toaster_ft.py COMPARE
        par = {}
        for m in fams:
            f = roots.sub("ft", m, "report_frozen_toaster", "tracking_ratio_vs_frozen.csv")
            if f.exists():
                ref = pd.read_csv(f)
                qmap = {"primary": "T", "control": "C", "ratio": "rho"}
                par[m] = [{"ck": r.ck, "quantity": r.quantity, "ours": res["stats"][(m, r.ck)][qmap[r.quantity]],
                           "stored": float(r.est), "species_equal": str(r.species_used).split() ==
                           (planted if r.quantity == "control" else used)}
                          for r in ref.itertuples() if r.ck in cks and r.quantity in qmap]
        summary["dryrun_vs_d17_compare"] = par
    files["h07_results.json"] = json.dumps(ST._jsonable(summary), indent=1).encode("utf-8")
    with critical():
        for n in H07_ANALYSIS_FILES:
            ST.write_new_file(out / n, files[n], f"H07 ANALYZE {out.name}/{n}")
    ctx.log(f"H07 ANALYZE {out.name}: {[(r['family'], r['ck'], round(r['delta_R'], 5)) for r in results]}")
    return summary


H07_ANALYSIS_FILES = ("regimes.csv", "per_seed_tracking.csv", "per_species_tracking.csv", "h07_results.json")


def h07_analysis_dir(ctx: HCtx, fams: Sequence[str]) -> Path:
    """ft/analysis/<family set>/ (e.g. perch_partial-perch_full on the Slurm cluster, cnn on the GPU server): one write-once folder
    per family set, so the hosts' ANALYZE runs never write the same file."""
    return h07_root(ctx) / "analysis" / "-".join(fams)


def stage_h07(ctx: HCtx, step: str, families: Sequence[str], shard: int, nshards: int) -> None:
    if step == "VARIANTS":
        stage_h07_variants(ctx, shard, nshards)
    elif step == "SCORE":
        if not families:
            raise RunError("H07 --step SCORE needs --family")
        for f in families:
            stage_h07_score(ctx, f)
    elif step == "FROZEN":
        stage_h07_frozen(ctx)
    elif step == "ANALYZE":
        stage_h07_analyze(ctx, families)
    else:
        raise RunError(f"H07: unknown step {step}")


# ============================================================================================ H09
H09_FILES = ("injection_h5.csv",)


def boot_params(ctx: HCtx) -> Tuple[int, int]:
    """(B, boot seed) of the shared matrix: the parameter file's in the test run; the development values of
    dev_band/config.yaml (1000, 20261118) in the dry run, so its outputs compare with the development outputs."""
    if ctx.dry:
        return int(ctx.bcfg["bootstrap"]), int(ctx.bcfg["boot_seed"])
    return int(ctx.params["B"]), int(ctx.params["boot_seed"])


def stage_h09(ctx: HCtx) -> None:
    import pandas as pd
    import devu_report as rep
    ST.refuse_existing([ctx.eroot / "inputs" / n for n in H09_FILES], "H09")      # write-once
    rec = read_recipients(ctx)
    heads = json.loads((ctx.eroot / "scores" / "heads.json").read_text(encoding="utf-8"))
    # injection table: devu_report.table_b on the shared resampling matrix (pooled recipients)
    Y = np.load(ctx.eroot / "truth_pooled.npz")["Y_bag"].astype(bool)
    B, seed = boot_params(ctx)
    rs = ST.Resampler([r["set"] for r in rec["pooled"]], B, seed)
    arms = {f"inj_m{abs(int(x))}": f"arm_val_plant_m{abs(int(x))}__pooled" for x in INJ_LEVELS}
    S = {"clean": np.load(ctx.eroot / "scores" / "arm_full__pooled.npy", mmap_mode="r")}
    S.update({k: np.load(ctx.eroot / "scores" / f"{v}.npy", mmap_mode="r") for k, v in arms.items()})
    outputs, units = {}, []
    for j, h in enumerate(heads):
        lab = f"{h['arm']}__{h['loss']}__s{h['seed']}"
        o = outputs.setdefault(lab, {})
        o[f"{h['ck']}__clean__bag"] = np.asarray(S["clean"][:, j, :])
        for k in arms:
            o[f"{h['ck']}__{k}__bag"] = np.asarray(S[k][:, j, :])
        if h["ck"] == heads[0]["ck"]:
            units.append({"arm": h["arm"], "loss": h["loss"], "seed": int(h["seed"]), "label": lab})
    units = pd.DataFrame(units).drop_duplicates("label")
    tb = rep.table_b(units, outputs, Y, ctx.species, ctx.planted, ctx.ucfg, list(ctx.params["heads"]["checkpoints"]),
                     {k: float(-int(k[5:])) for k in arms}, rs.idx)
    with critical():
        ST.write_new_file(ctx.eroot / "inputs" / H09_FILES[0], tb.to_csv(index=False, lineterminator="\n").encode("utf-8"),
                          f"H09 {H09_FILES[0]}")
    ctx.log(f"H09: injection rows {len(tb)} (B {B}, seed {seed})")


# ============================================================================================ main
def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=STAGES)
    ap.add_argument("--encoder", choices=ENCODERS, default=None)
    ap.add_argument("--shard", type=int, default=None)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--profile", default=None)
    ap.add_argument("--dry-run-adev", action="store_true", help="development recordings only, no test-run key")
    ap.add_argument("--params", default=str(DEFAULT_PARAMS),
                    help="parameter file with one ```audit-params block (default configs/test_run_params.md)")
    ap.add_argument("--step", choices=H07_STEPS, default=None, help="H07 only: VARIANTS | SCORE | FROZEN | ANALYZE")
    ap.add_argument("--family", action="append", default=[],
                    help="H07 SCORE / ANALYZE: perch_partial | perch_full (A100) | cnn (GPU server)")
    a = ap.parse_args(argv)
    needs_enc = a.stage not in ("H00", "H07")
    if needs_enc != bool(a.encoder):
        print(f"--encoder is {'required' if needs_enc else 'not used'} for {a.stage}", file=sys.stderr)
        return 2
    if (a.stage == "H07") != bool(a.step) or (a.family and a.stage != "H07"):
        print("--step (and --family) belong to H07, and H07 needs --step", file=sys.stderr)
        return 2
    if a.stage == "H07" and a.step == "SCORE" and not a.family:
        print("H07 --step SCORE needs --family", file=sys.stderr)
        return 2
    shard = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)) if a.shard is None else int(a.shard)
    detail = f"encoder={a.encoder} shard={shard}/{a.nshards}"
    if a.stage == "H07":
        detail += f" step={a.step} families={','.join(a.family) or '-'}"
    install_requeue_handlers()                                   # USR1 / TERM -> exit 75 (run_cpu.sh requeues)
    try:
        if a.dry_run_adev:
            if splits.test_run_enabled():
                raise RunError(f"dry run refuses to start while {splits.TEST_RUN_ENV}=1 is set in this process")
        else:
            os.environ[splits.TEST_RUN_ENV] = "1"                    # test-run access in this process only
        ctx = HCtx(a.encoder, a.dry_run_adev, Path(a.params), a.profile)
        open_stage(ctx, a.stage, detail)
        t0 = time.perf_counter()
        ctx.log(f"=== {a.stage} {detail} dry={ctx.dry} params {ctx.plan_sha256[:16]} ===")
        if a.stage == "H00":
            stage_h00(ctx)
        elif a.stage == "H01":
            stage_h01(ctx, shard, a.nshards)
        elif a.stage == "H02":
            stage_variant_emb(ctx, a.stage, shard, a.nshards)
        elif a.stage == "H06":
            stage_h06(ctx)
        elif a.stage == "H07":
            stage_h07(ctx, a.step, a.family, shard, a.nshards)
        else:
            stage_h09(ctx)
        ctx.log(f"=== {a.stage} finished in {time.perf_counter() - t0:.0f}s ===")
    except (splits.SplitError, RunError, ST.ParamsError, ST.WriteOnceError, NotImplementedError) as exc:
        print(f"FAILURE: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    except Exception:  # noqa: BLE001
        print(traceback.format_exc(), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
