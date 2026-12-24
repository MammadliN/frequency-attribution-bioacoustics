#!/usr/bin/env python
"""Recordist-fold classifiers: linear classifiers trained without one of five recordist-grouped folds of the archive
recordings. paper/analysis/masking_folds.py scores the held-out inputs with them.

Stages (one encoder per job, --encoder birdnet | perch2n):
  PRE      tables, guards against the held-out recordings, input parity with the main classifiers, folds, cache coverage
  HEADS    every classifier (CPU pool)

Outputs <runs_root>/dev_rev/<encoder>/{pre.json, pre/, heads/, logs/}. The held-out recordings are never read; their
keys are derived from the label CSV only for the disjointness checks. Exit codes: 0 ok, 75 stop requested (requeue),
2 config / data failure, 1 task failures.

  python experiments/dev_rev/heads_rev.py --encoder birdnet --stages PRE,HEADS
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parents[1]
for _p in (str(CODE_ROOT), str(CODE_ROOT / "experiments" / "dev_used"), str(CODE_ROOT / "experiments" / "dev_band"),
           str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

import devu_work as work  # noqa: E402
import rev_lib as L  # noqa: E402
import rev_work as RW  # noqa: E402
from pamwsl.birdnet import EmbeddingStore  # noqa: E402
from pamwsl.paths import load_paths  # noqa: E402
from pamwsl.provenance import code_hash, read_json, sha256_file, sha256_text, utc_now, write_json  # noqa: E402
from pamwsl.species import get_species_set  # noqa: E402
from pamwsl.units import (EXIT_REQUEUE, StopRequested, cleanup_stale_tmp, install_signal_handlers,  # noqa: E402
                          job_id, restart_count, run_pool)

ALL_STAGES = ["PRE", "HEADS"]
FAMILIES = ["fold"]


class Failure(RuntimeError):
    """Hard failure: stop without requeue (exit 2)."""


def load_yaml(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        from rev_lib import expand_cfg

        return expand_cfg(yaml.safe_load(fh))


class Ctx:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.cfg = load_yaml(Path(args.config))
        self.ucfg = load_yaml(CODE_ROOT / self.cfg["devu_config"])
        self.encoder = args.encoder
        if self.encoder not in self.cfg["encoders"]:
            raise SystemExit(f"encoder {self.encoder} not in {self.cfg['encoders']}")
        self.enc = self.ucfg["encoders"][self.encoder]
        self.native = bool(self.enc.get("native_windows"))
        self.dim = int(self.enc["dim"])
        self.paths = load_paths(args.profile)
        self.sset = get_species_set(self.cfg["species_set"])
        self.species = list(self.sset.species)
        self.planted = list(self.ucfg["plant"]["planted_species"])
        self.families = list(FAMILIES)
        self.root = self.paths["runs_root"] / self.cfg["experiment"] / self.encoder
        for d in ("logs", "pre", "heads"):
            (self.root / d).mkdir(parents=True, exist_ok=True)
        self.u_run = Path(self.cfg["u_runs"][self.encoder])
        self.cache_root = self.paths["data_root"] / "cache" / self.ucfg["cache_folder"] / "full" / self.encoder
        self.job, self.restart = job_id(), restart_count()
        self.failures: List[str] = []
        self._tables = None
        if self.native:
            from devu_native import use_native_validation

            use_native_validation()

    def log(self, msg: str) -> None:
        line = f"[{utc_now()}] [{self.job} r{self.restart}] {msg}"
        print(line, flush=True)
        with open(self.root / "logs" / "driver.log", "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    # ---------------- tables and guards ----------------
    def tables(self):
        """(FNJV train, A-dev, test keys, A-rep keys). FNJV / A-dev audio paths resolved and checked (as U1 PRE);
        A-rep / test: keys only, from the label CSV (no A-rep audio is touched: check_audio=False)."""
        if self._tables is None:
            train, val, test_keys = work.load_tables(self.paths, self.sset, check_audio=True)
            arep_keys = L.heldout_guard_keys(test_keys)     # held-out key list of audit.splits (load_arep_table refuses test-run data)
            if len(arep_keys) != int(self.cfg["arep_expected_n"]):
                raise Failure(f"A-rep has {len(arep_keys)} keys, the config says {self.cfg['arep_expected_n']}")
            for keys, what in ((val["key"], "A-dev"), (train["key"], "FNJV train")):
                work.assert_not_test(keys, test_keys)
                L.assert_disjoint(keys, arep_keys, f"{what} vs A-rep")
            self._tables = (train.reset_index(drop=True), val.reset_index(drop=True), test_keys, arep_keys)
        return self._tables

    def guard(self, keys, what: str) -> None:
        _, _, test_keys, arep_keys = self.tables()
        work.assert_not_test(keys, test_keys)
        L.assert_disjoint(keys, arep_keys, f"{what} vs A-rep")

    # ---------------- stores ----------------
    @property
    def full_dirs(self) -> List[Path]:
        return [self.cache_root / "full"]

    def inj_dirs(self) -> Dict[str, List[str]]:
        return {name: [str(self.cache_root / f"val_plant_m{abs(int(lv))}")] for name, lv in self.cfg["injections"].items()}

    def planted_keys(self) -> List[str]:
        train = self.tables()[0]
        return list(train.loc[train["label_code"].isin(self.planted), "key"].astype(str))

    def part(self, arm: str) -> Dict[str, Any]:
        """Store spec of one band version of the FNJV training files."""
        a = self.ucfg["arms"].get(arm)
        if arm == "full":
            return {"tag": arm, "dirs": [str(d) for d in self.full_dirs], "override_dirs": None, "override_keys": None}
        if arm == "bl22":
            return {"tag": arm, "dirs": [str(self.cache_root / "bl22")], "override_dirs": None, "override_keys": None}
        if a is None:
            raise Failure(f"unknown arm {arm}")
        if a["kind"] == "filt":
            return {"tag": arm, "dirs": [str(self.cache_root / arm)], "override_dirs": None, "override_keys": None}
        if a["kind"] == "plant":
            return {"tag": arm, "dirs": [str(self.cache_root / a["base"])], "override_dirs": [str(self.cache_root / arm)],
                    "override_keys": self.planted_keys()}
        raise Failure(f"arm {arm}: no store")

    def u1_head(self, arm: str, loss: str, seed: int) -> Path:
        return self.u_run / "heads" / f"{arm}__{loss}__s{seed}"


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False)


def log_outcomes(ctx: Ctx, stage: str, outcomes, tasks) -> int:
    bad = 0
    for o in outcomes:
        if not o.ok:
            bad += 1
            t = tasks[o.index] if o.index < len(tasks) else {}
            name = t.get("label") or t.get("variant") or f"{t.get('cache')}:{t.get('key')}"
            ctx.failures.append(f"{stage}:{name}")
            ctx.log(f"{stage}: {name} FAILED\n{o.error}")
    return bad


# --------------------------------------------------------------------------------------------------------------
# head specs
# --------------------------------------------------------------------------------------------------------------

def _spec(ctx: Ctx, family: str, arm: str, loss: str, seed: int, parts, mode: str = "union",
          model: Optional[Dict[str, Any]] = None, train_keys=None, mix_seed=None) -> Dict[str, Any]:
    label = f"{arm}__{loss}__s{seed}"
    s = {"unit_dir": str(ctx.root / "heads" / label), "label": label, "profile": ctx.paths.profile,
         "species_set": ctx.sset.name, "family": family, "arm": arm, "loss": loss, "seed": int(seed),
         "train_cfg": dict(ctx.ucfg["train"]), "dim": ctx.dim, "model": model or {"kind": "linear"},
         "parts": parts, "mode": mode, "mix_seed": mix_seed, "train_keys": train_keys,
         "val_dirs": [str(d) for d in ctx.full_dirs], "inj_dirs": ctx.inj_dirs(),
         "checkpoints": list(ctx.cfg["checkpoints"])}
    if ctx.native:
        s["native"] = True
    return s


def head_specs(ctx: Ctx, families: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    cfg = ctx.cfg
    fams = families or ctx.families
    seeds = [int(x) for x in cfg["seeds"]]
    specs = []
    if "fold" in fams:
        folds = read_csv(ctx.root / "pre" / "folds.csv")
        folds["fold"] = folds["fold"].astype(int)
        train = ctx.tables()[0]
        order = list(train["key"].astype(str))
        fold_of = dict(zip(folds["key"].astype(str), folds["fold"]))
        for a in cfg["fold"]["arms"]:
            for f in range(int(cfg["fold"]["k"])):
                keys = [k for k in order if fold_of[k] != f]
                if cfg["fold"].get("exposure_match"):     # exposure-matched sensitivity analysis
                    keys = L.exposure_matched_keys(keys, dict(zip(train["key"].astype(str), train["label_code"].astype(str))),
                                                   fold_of, int(cfg["fold"]["k"]), int(cfg["fold"]["exposure_match"]["seed"]) + f)
                for loss in cfg["fold"]["losses"]:
                    for sd in seeds:
                        specs.append(_spec(ctx, "fold", f"fold_{a}_f{f}", loss, sd, [ctx.part(a)], train_keys=keys))
    labels = [s["label"] for s in specs]
    if len(labels) != len(set(labels)):
        raise Failure("duplicate head labels")
    return specs


# --------------------------------------------------------------------------------------------------------------
# PRE
# --------------------------------------------------------------------------------------------------------------

def _u1_planted_draw(counts: Dict[str, int], seed: int) -> List[str]:
    """dev_used/run.py planted_draw, loaded from that file (one definition of the rule)."""
    spec = importlib.util.spec_from_file_location("devu_run", CODE_ROOT / "experiments" / "dev_used" / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.planted_draw(counts, seed)


def group_table(cfg: Dict[str, Any]) -> Optional[Dict[str, str]]:
    """Recordist name -> recordist_group_id (config fold.group_table, sha256 checked against fold.group_table_sha256);
    None without the key (folds on the recordist name strings)."""
    fc = cfg["fold"]
    if not fc.get("group_table"):
        return None
    p = CODE_ROOT / fc["group_table"]
    table = L.load_group_table(p)
    sha = sha256_file(p)
    if sha != fc.get("group_table_sha256"):
        raise Failure(f"group table {p}: sha256 {sha} != config {fc.get('group_table_sha256')}")
    return table


def pre_folds(ctx: Ctx) -> Dict[str, Any]:
    train = ctx.tables()[0]
    fc = ctx.cfg["fold"]
    folds = L.make_folds(list(train["key"].astype(str)), list(train["label_code"].astype(str)), int(fc["k"]),
                         int(fc["seed"]), groups=group_table(ctx.cfg))
    path = ctx.root / "pre" / "folds.csv"
    if path.exists():
        old = read_csv(path)
        if list(old["key"].astype(str)) != list(folds["key"]) or list(old["fold"].astype(int)) != list(folds["fold"]):
            raise Failure("folds.csv exists and differs from the fold rule (config or table changed)")
    else:
        folds.to_csv(path, index=False)
    summ = L.fold_summary(folds, int(fc["k"]))
    write_json(ctx.root / "pre" / "fold_summary.json", summ)
    single = [s for s, v in summ["species"].items() if v["single_fold"]]
    ctx.log(f"PRE folds: {summ['n_groups']} recordist groups, files per fold "
            f"{[f['n_files'] for f in summ['folds']]}; species held in one fold only: {single}")
    return summ


def pre_u1_parity(ctx: Ctx) -> Dict[str, Any]:
    """The stores and recipe resolved here must be exactly those of the U1 heads."""
    out = {}
    tr = dict(ctx.ucfg["train"])
    for arm in ctx.cfg["fold"]["arms"]:
        p = ctx.u1_head(arm, "bce", 0) / "unit.json"
        if not p.exists():
            raise Failure(f"U1 head {p} missing")
        u = read_json(p)
        mine = ctx.part(arm)
        exp_fnjv = mine["dirs"]
        C = work.canon_store_paths          # store-path aliases (identity unless AUDIT_STORE_ALIASES is set)
        ok = (C(u["fnjv_dirs"]) == C(exp_fnjv) and C(u.get("plant_dirs") or None) == C(mine["override_dirs"])
              and C(u["val_dirs"]) == C([str(d) for d in ctx.full_dirs]) and u["train_cfg"] == tr
              and C(u["inj_dirs"]) == C(ctx.inj_dirs()) and u["checkpoints"] == list(ctx.cfg["checkpoints"]))
        out[arm] = ok
        if not ok:
            raise Failure(f"U1 head {arm}: stores / recipe differ from this driver's ({u['fnjv_dirs']} vs {exp_fnjv})")
    return out


def coverage(ctx: Ctx, specs: List[Dict[str, Any]]) -> Dict[str, Any]:
    train, val, _, _ = ctx.tables()
    cov, seen = {}, set()
    for s in specs:
        for p in s["parts"]:
            if p["tag"] in seen:
                continue
            seen.add(p["tag"])
            L.assert_no_arep_dir(p["dirs"] + (p["override_dirs"] or []))
            st = EmbeddingStore([Path(d) for d in p["dirs"]], p["tag"])
            ov = set(p["override_keys"] or [])
            miss = [k for k in train["key"].astype(str) if k not in ov and not st.has(k)]
            if ov:
                so = EmbeddingStore([Path(d) for d in p["override_dirs"]], p["tag"] + "_ovr")
                miss += [k for k in ov if not so.has(k)]
            cov[p["tag"]] = {"missing": len(miss), "examples": miss[:3]}
    vs = EmbeddingStore(ctx.full_dirs, "val")
    cov["val"] = {"missing": sum(not vs.has(k) for k in val["key"].astype(str))}
    for name, dirs in ctx.inj_dirs().items():
        st = EmbeddingStore([Path(d) for d in dirs], name)
        cov[name] = {"missing": sum(not st.has(k) for k in val["key"].astype(str))}
    return cov


def stage_pre(ctx: Ctx) -> None:
    train, val, test_keys, arep_keys = ctx.tables()
    counts = {sp: int((train["label_code"] == sp).sum()) for sp in ctx.species}
    want = _u1_planted_draw(counts, int(ctx.ucfg["plant"]["draw_seed"]))
    if want != ctx.planted:
        raise Failure(f"planted species {ctx.planted} != the U1 draw {want}")
    info: Dict[str, Any] = {"written_utc": utc_now(), "encoder": ctx.encoder, "code_hash": code_hash()[0],
                            "config_sha256": sha256_text(json.dumps(ctx.cfg, sort_keys=True)),
                            "n_train": len(train), "n_adev": len(val), "n_arep_keys_guarded": len(arep_keys),
                            "n_test_keys_guarded": len(test_keys), "families": ctx.families}
    info["u1_input_parity"] = pre_u1_parity(ctx)
    info["folds"] = pre_folds(ctx)            # read by HEADS and the analysis
    specs = head_specs(ctx)
    cov = coverage(ctx, specs)
    info["coverage"] = cov
    bad = {k: v for k, v in cov.items() if v["missing"]}
    if bad:
        raise Failure(f"PRE coverage: {bad}")
    info["n_head_specs"] = len(specs)
    write_json(ctx.root / "pre.json", info)
    (ctx.root / "provenance").mkdir(exist_ok=True)
    write_json(ctx.root / "provenance" / f"job_{ctx.job}_r{ctx.restart}.json",
               {"config": ctx.cfg, "paths": ctx.paths.as_dict(), "code_hash": code_hash()[0], "argv": sys.argv,
                "written_utc": utc_now()})
    ctx.log(f"PRE: train={len(train)} A-dev={len(val)} A-rep keys guarded={len(arep_keys)}; {len(specs)} head specs "
            f"({ctx.families}); U1 input parity {info['u1_input_parity']}")


# --------------------------------------------------------------------------------------------------------------
# HEADS
# --------------------------------------------------------------------------------------------------------------

def stage_heads(ctx: Ctx) -> None:
    specs = head_specs(ctx)
    cov = coverage(ctx, specs)
    bad = {k: v for k, v in cov.items() if v["missing"]}
    if bad:
        raise Failure(f"HEADS coverage: {bad}")
    pending = [s for s in specs if not work.head_done(s)]
    ctx.log(f"HEADS: {len(specs)} units ({ctx.families}), {len(pending)} to run")
    if pending:
        t0 = time.perf_counter()
        outcomes = run_pool(RW.head_unit, pending, workers=int(ctx.cfg["parallel"]["head_workers"]), log=ctx.log)
        bad_n = log_outcomes(ctx, "HEADS", outcomes, pending)
        ctx.log(f"HEADS: {len(outcomes) - bad_n} done, {bad_n} failed in {time.perf_counter() - t0:.0f}s")


STAGES = {"PRE": stage_pre, "HEADS": stage_heads}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder", required=True, choices=["birdnet", "perch2n"])
    ap.add_argument("--stages", default="", help="comma list (default PRE,HEADS)")
    ap.add_argument("--config", default=str(HERE / "config_heads.yaml"))
    ap.add_argument("--profile", default=None)
    args = ap.parse_args(argv)
    stages = [s.strip().upper() for s in args.stages.split(",") if s.strip()] or ALL_STAGES
    if any(s not in STAGES for s in stages):
        print(f"unknown stages in {stages}", file=sys.stderr)
        return 2
    ctx = Ctx(args)
    install_signal_handlers()
    try:
        removed = cleanup_stale_tmp(ctx.root)
        ctx.log(f"start encoder={ctx.encoder} stages={stages} families={ctx.families} root={ctx.root} "
                f"code_hash={code_hash()[0][:16]} (removed {len(removed)} stale tmp dirs)")
        for stage in stages:
            t0 = time.perf_counter()
            ctx.log(f"=== {stage} ===")
            STAGES[stage](ctx)
            ctx.log(f"=== {stage} finished in {time.perf_counter() - t0:.0f}s ===")
            if ctx.failures:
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
