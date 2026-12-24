#!/usr/bin/env python
"""Transplant read-out of the fine-tuned and scratch models on the A-dev subset of the explanation experiments, and the
functions that audit/heldout_run.py H07 uses for the held-out recordings.

Models: perch_partial, perch_full, cnn (3 arms x 10 seeds x best_micro + last = 60 checkpoints per family) and the
frozen Perch 2.0 reference (linear classifiers, same arms and seeds; frozen_toaster_ft.py FROZENREF), on the 100 A-dev
recordings of dose_xai.py / freq_xai.py (freq_xai_lib.pick_subset of the A-dev keys, n_recordings 100, subset_seed
20261121 of config_dosexai.yaml and config_freqxai.yaml; checked, and checked against the freq_xai pre.json of this host
when it exists). Core transplant variants = clean_shap_31 + clean_{tp,tp_pr}_{fnjv,fnjvplant}_r{0..7}: all 8 FNJV donor
rounds (fnjv_rounds of config_ft.yaml). Inference = the rules of H07: recording resamples
default_rng(20261121).integers(0, n, (2000, n)) over the sorted subset keys, seed resamples per model
(band_ops.seed_of(seed_boot_seed, "seeds", model)), two-level replicates, species of the dev_band perch2n A-dev list
kept with >= 20 donor pairs whose recipient lacks the species, planted control over the kept planted species;
Delta_R = rho_frozen - rho_m (rho = T / C) per family and checkpoint, frozen at best_micro. --adev-keys all runs the same
code on all 446 A-dev recordings with the resamples of ft_common ANALYZE (B 1000, seed 20261118, species list as is) and
must reproduce frozen_toaster_ft.py COMPARE (report_frozen_toaster/) and ft_common ANALYZE (report/a_pairs.csv).
Outputs: <runs root>/ft/adev_table8/<subset|all>/. No held-out or test key is read here.

Stages:
  VARIANTS  CPU: rebuilds the core-variant waveforms of the first `vars_keys` subset recordings with the held-out code
            path (run_band.build_signals through ft_common.variant_worker) and requires them bit-identical to
            ft/cache/adev_var
  SCORE     GPU, --family F: the 60 checkpoints of F on the core variants of the subset (cached waveforms) ->
            <out>/rescored/<F>/scores/<variant>.npy [n, 60, 15]; parity with the stored scores ft/<F>/adev/scores
            (same rows) -> score_parity.json
  ANALYZE   CPU, --adev-source stored (stored scores, subset rows) | rescored (SCORE output); families = --family or the
            families of this host; the frozen reference is always the FROZENREF output (subset rows)
            -> <out>/analysis_<source>/{summary.json, regimes.csv, per_seed_tracking.csv, per_species_tracking.csv}

  python experiments/dev_rev/ft_atest.py --stages VARIANTS
  python experiments/dev_rev/ft_atest.py --stages SCORE --family perch_partial --family perch_full    (env anat_jax)
  python experiments/dev_rev/ft_atest.py --stages VARIANTS,SCORE --family cnn                         (env x2_torch)
  python experiments/dev_rev/ft_atest.py --stages ANALYZE --adev-source stored
  python experiments/dev_rev/ft_atest.py --stages ANALYZE --adev-source rescored
  python experiments/dev_rev/ft_atest.py --adev-keys all --stages ANALYZE --adev-source stored

Inputs: ft/<F>/models/*/DONE, ft/cache/adev_var (ft_rev.py / cnn_rev.py VARIANTS), ft/<F>/adev/scores (SCORE), the
FROZENREF folder (Slurm cluster ft/frozen_ref/perch2n; GPU server its copy inputs/ft_frozen_ref/perch2n), for
--adev-keys all also COMPARE and ft_common ANALYZE. Seeds and recording resamples are the same on both hosts, so the
per-host ANALYZE results equal one joint run (each family is contrasted with the frozen reference only).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ft_common as F  # noqa: E402  (also puts dev_band, dev_used, native_input and the code root on sys.path)
from audit import roots as AUDITR  # noqa: E402

CONFIG = HERE / "config_ft_atest.yaml"
BASE_CONFIG = HERE / "config_ft.yaml"
LOSS = "bce"
STAGES = ("VARIANTS", "SCORE", "ANALYZE")
def core_variant_names(R: int) -> List[str]:
    """confirm_transplant.variants with R FNJV donor rounds: clean_shap_31 + 4 R transplants."""
    import confirm_transplant as CT

    return [v["name"] for v in CT.variants({"fnjv_rounds": int(R)})]


def rounds_of(D) -> int:
    """FNJV donor rounds of a data object (donors.csv rows); they must be 0..R-1 for every recipient."""
    d = D.don[D.don["src"].astype(str) == "fnjv"]
    rs = sorted({int(r) for r in d["round"]})
    if not rs or rs != list(range(len(rs))):
        raise RuntimeError(f"FNJV donor rounds {rs} are not 0..R-1")
    if len(d) != len(rs) * D.n:
        raise RuntimeError(f"{len(d)} FNJV donor rows for {D.n} recipients x {len(rs)} rounds")
    return len(rs)


# ==============================================================================================================
# config, code hashes, layout
# ==============================================================================================================

def read_config(path=CONFIG) -> Dict[str, Any]:
    cfg = F.read_yaml(path)
    base = F.read_yaml(BASE_CONFIG)
    a = {k: v for k, v in cfg.items() if k != "atest"}
    b = dict(base)
    if a != b:
        diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        raise SystemExit(f"{Path(path).name} differs from config_ft.yaml outside the atest block: {diff}")
    return cfg


def code_files() -> List[Path]:
    exp = HERE.parent
    root = HERE.parents[1]
    out = [HERE / f for f in ("ft_atest.py", "config_ft_atest.yaml", "atest_common.py",
                              "ft_common.py", "ft_rev.py", "cnn_rev.py", "config_ft.yaml",
                              "frozen_toaster_ft.py", "freq_xai_lib.py", "config_dosexai.yaml", "config_freqxai.yaml")]
    out += [root / "audit" / f for f in ("splits.py", "roots.py")]
    out += [exp / "dev_band" / f for f in ("run_band.py", "confirm_transplant.py", "band_ops.py", "confirm_config.yaml",
                                          "config.yaml")]
    out += [exp / "dev_used" / f for f in ("devu_work.py", "devu_report.py", "devu_audio.py", "devu_native.py",
                                          "config.yaml")]
    out += [exp / "native_input" / f for f in ("anat_ft_perch.py", "anat_cnn.py")]
    out += sorted((root / "pamwsl").glob("*.py"))
    out += [root / "configs" / "paths.yaml", root / "configs" / "species_sets.yaml"]
    return [p for p in out if p.exists()]


def code_sha() -> Dict[str, str]:
    root = HERE.parents[1]
    return {str(p.relative_to(root)).replace("\\", "/"): F.sha256_file(p) for p in code_files()}


class Lay:
    """Folders: <runs root>/ft/<adev_mode.out>/<subset|all>/ (rescored/<F>, stored/<model>, cache/var,
    analysis_<source>)."""

    def __init__(self, ctx, adev_keys: str = "subset") -> None:
        A = ctx.cfg["atest"]
        self.adev_keys = adev_keys
        if adev_keys not in ("subset", "all"):
            raise SystemExit(f"--adev-keys {adev_keys}: subset | all")
        self.base = ctx.root / A["adev_mode"]["out"] / adev_keys
        self.var = self.base / "cache" / "var"

    def fam(self, family: str) -> Path:
        """SCORE output of a family."""
        return self.base / "rescored" / family


# ==============================================================================================================
# test-split access and the test-split role
# ==============================================================================================================

# ==============================================================================================================
# donor plan (from the Slurm cluster; checked here, never generated here)
# ==============================================================================================================

# ==============================================================================================================
# CHECKPLAN, MANIFEST
# ==============================================================================================================

def species_fixed_files(ctx) -> List[Path]:
    """<F>/report_frozen_toaster/tracking_ratio_vs_frozen.csv of every family (frozen_toaster_ft.py COMPARE)."""
    rel = Path(ctx.cfg["atest"]["species_fixed_from"])
    return [ctx.root / f / rel for f in ctx.cfg["atest"]["families"]]


def frozen_ref_root(ctx) -> Path:
    """the audit frozen reference scores: frozen_toaster_ft.py FROZENREF output (Slurm cluster:
    ft/frozen_ref/perch2n; GPU server:
    the sha256-checked copy inputs/ft_frozen_ref/perch2n). ctx.refs['frozen_ref'] overrides (self-check only)."""
    if "frozen_ref" in ctx.refs:
        return Path(ctx.refs["frozen_ref"])
    import frozen_toaster_ft as FT

    return FT.frozen_root(ctx.profile)


# ==============================================================================================================
# VARIANTS
# ==============================================================================================================

def build_task(ctx, key: str, audio_path: str, todo: Sequence[str], variants, don, vcfg, out_root: Path):
    """= ft_common.variant_task with the recipient audio path given."""
    pspec = F.plant_spec(ctx.ucfg, float(vcfg["pc_level_db"]))
    T = ctx.donor_tables()
    return {"key": key, "audio_path": str(audio_path), "sr": F.SR, "cfg": vcfg, "variants": variants,
            "todo": list(todo), "plant": pspec, "plant_donor": pspec,
            "bm10": {"kind": "filt", "via_sr": int(ctx.ucfg["arms"]["bm10"]["via_sr"])}, "planted": ctx.planted,
            "donors": [F.remap_donor(T, r) for r in don[don["key"].astype(str) == key].to_dict("records")],
            "out_root": str(out_root)}


def adev_plan_core(ctx):
    """The stored A-dev perch2n plan (FNJV rounds capped to config fnjv_rounds by ft_common.load_band_plan) reduced
    to the core transplant variants (clean_shap_31 + 4 R); recipients and donors unchanged."""
    plan, don, cfg = F.load_band_plan(ctx, "adev")
    byname = {v["name"]: v for v in plan["variants"]}
    names = core_variant_names(int(cfg["fnjv_rounds"]))
    miss = [n for n in names if n not in byname]
    if miss:
        raise RuntimeError(f"A-dev plan lacks core variants {miss[:4]}")
    return dict(plan, variants=[byname[n] for n in names]), don, cfg


def adev_keys(ctx, which: str) -> List[str]:
    """`all`: the A-dev plan keys in plan order (= read-out of ft_rev.py / cnn_rev.py). `subset`: the dose-XAI / freq-XAI subset
    freq_xai_lib.pick_subset(A-dev keys, n_recordings, subset_seed), sorted keys; n and seed must equal those of
    config_dosexai.yaml / config_freqxai.yaml, and the keys those of every freq_xai pre.json of this host."""
    plan, _, _ = adev_plan_core(ctx)
    keys = [str(k) for k in plan["keys"]]
    if which == "all":
        return keys
    if which != "subset":
        raise ValueError(which)
    M = ctx.cfg["atest"]["adev_mode"]
    n, seed = int(M["n_recordings"]), int(M["subset_seed"])
    for f in M.get("subset_same_as") or []:
        c = F.read_yaml(F.CODE_ROOT / f)
        if int(c["n_recordings"]) != n or int(c["subset_seed"]) != seed:
            raise SystemExit(f"A-dev subset ({n}, {seed}) differs from {f} ({c['n_recordings']}, {c['subset_seed']})")
    import freq_xai_lib as FX

    sub = FX.pick_subset(ctx.tables().keys("adev"), n, seed)
    if not set(sub) <= set(keys):
        raise RuntimeError("A-dev subset keys outside the A-dev plan")
    pre: Dict[str, str] = {}
    if M.get("ref_pre_config"):
        pre = (F.read_yaml(F.CODE_ROOT / M["ref_pre_config"]).get("ref_pre") or {}).get(ctx.profile) or {}
    for model, p in pre.items():
        if Path(p).exists() and [str(k) for k in json.loads(Path(p).read_text(encoding="utf-8"))["keys"]] != sub:
            raise SystemExit(f"A-dev subset differs from the freq_xai PRE keys of {model} ({p})")
    return sub


def materialize_subset(src: Path, dst: Path, keys: Sequence[str], names: Sequence[str]) -> Path:
    """A score root (plan.json, donors.csv, scores/heads.json, scores/<variant>.npy) restricted to `keys` (in the
    given order) and to the variants `names`; rows copied from `src` by key. Idempotent: subset.json (written last)
    records the source sha256 of every file; a second call with the same inputs returns at once."""
    import pandas as pd

    src, dst = Path(src), Path(dst)
    plan = json.loads((src / "plan.json").read_text(encoding="utf-8"))
    skeys = [str(k) for k in plan["keys"]]
    if list(keys) == skeys and [v["name"] for v in plan["variants"]] == list(names):
        return src
    pos = {k: i for i, k in enumerate(skeys)}
    miss = [k for k in keys if k not in pos]
    if miss:
        raise RuntimeError(f"{src}: {len(miss)} keys not in the stored plan, e.g. {miss[:3]}")
    byname = {v["name"]: v for v in plan["variants"]}
    if [n for n in names if n not in byname]:
        raise RuntimeError(f"{src}: variants missing in plan.json: {[n for n in names if n not in byname][:4]}")
    files = ["plan.json", "donors.csv", "scores/heads.json"] + [f"scores/{v}.npy" for v in names]
    info = {"source": str(src), "keys_sha256": hashlib.sha256("\n".join(keys).encode()).hexdigest(),
            "n_keys": len(keys), "variants": list(names), "source_sha256": {f: F.sha256_file(src / f) for f in files}}
    marker = dst / "subset.json"
    if marker.exists() and json.loads(marker.read_text(encoding="utf-8")) == info:
        return dst
    idx = [pos[k] for k in keys]
    F.write_json(dst / "plan.json", dict(plan, keys=list(keys), variants=[byname[n] for n in names]))
    don = pd.read_csv(src / "donors.csv", keep_default_na=False)
    don = don[don["key"].astype(str).isin(set(keys))].reset_index(drop=True)
    tmp = dst / f"donors.csv.tmp{os.getpid()}"
    don.to_csv(tmp, index=False)
    os.replace(tmp, dst / "donors.csv")
    F.write_json(dst / "scores" / "heads.json", json.loads((src / "scores" / "heads.json").read_text()))
    for v in names:
        F.save_npy(dst / "scores" / f"{v}.npy", np.load(src / "scores" / f"{v}.npy")[idx])
    F.write_json(marker, info)
    return dst


def check_root(ctx) -> None:
    """The FT root must be <audit runs root>/ft of this host (audit/roots.py), never a foreign root."""
    want = AUDITR.sub("ft", h=ctx.profile)
    if Path(ctx.root).as_posix() != Path(want).as_posix():
        raise SystemExit(f"FT root {ctx.root} is not the audit root {want} (set PAMWSL_RUNS_ROOT to the audit runs root)")


def host_families(ctx) -> List[str]:
    return list(ctx.cfg["atest"]["adev_mode"]["host_families"][ctx.profile])


def stage_variants(ctx, lay: Lay, args) -> None:
    plan, don, vcfg = adev_plan_core(ctx)
    keys = adev_keys(ctx, lay.adev_keys)[: int(ctx.cfg["atest"]["adev_parity"]["vars_keys"])]
    T = ctx.tables()
    paths = {k: T.path_of(k, "adev") for k in keys}
    variants = plan["variants"]
    tasks = []
    for k in keys:
        todo = [v["name"] for v in variants if not (lay.var / v["name"] / f"{k}.npy").exists()]
        if todo:
            tasks.append(build_task(ctx, k, paths[k], todo, variants, don, vcfg, lay.var))
    F.log(f"VARIANTS adev: {len(variants)} variants x {len(keys)} recipients, {len(tasks)} with work")
    F.run_cpu_pool(F.variant_worker, tasks, args.workers, "VARIANTS adev")
    miss = [(v["name"], k) for k in keys for v in variants if not (lay.var / v["name"] / f"{k}.npy").exists()]
    if miss:
        raise RuntimeError(f"VARIANTS: {len(miss)} waveforms missing, e.g. {miss[:3]}")
    info = {"dataset": "adev", "n_keys": len(keys), "variants": [v["name"] for v in variants],
            "code_sha256": code_sha(), "written": time.strftime("%F %T")}
    worst, neq = 0.0, 0
    for v in variants:
        for k in keys:
            a = np.load(lay.var / v["name"] / f"{k}.npy")
            b = np.load(ctx.cache / "adev_var" / v["name"] / f"{k}.npy")
            if a.shape != b.shape:
                worst, neq = float("inf"), neq + 1
                continue
            worst = max(worst, float(np.max(np.abs(a.astype(np.float64) - b))))
            neq += int(not np.array_equal(a, b))
    info.update(parity_vs_cache_adev_var={"n_files": len(keys) * len(variants), "n_not_bit_identical": neq,
                                          "max_abs_diff": worst, "passed": bool(neq == 0)})
    F.log(f"VARIANTS adev parity: {info['parity_vs_cache_adev_var']}")
    F.write_json(lay.base / "variants_READY.json", info)


# ==============================================================================================================
# SCORE (trained families)
# ==============================================================================================================

def check_seed_order(heads: Sequence[Mapping[str, Any]], arms: Sequence[str], cks: Sequence[str], seeds) -> None:
    for ck in cks:
        for arm in arms:
            got = [int(h["seed"]) for h in heads if h["arm"] == arm and h["ck"] == ck and h.get("loss", LOSS) == LOSS]
            if got != list(seeds):
                raise RuntimeError(f"heads {arm}/{ck}: seed order {got}, expected {list(seeds)}")


def score_family(heads: Sequence[Mapping[str, Any]], keys: Sequence[str], wave_root: Path, names: Sequence[str],
                 sdir: Path, bs: int, what: str = "", species: Optional[Sequence[str]] = None) -> None:
    """Every checkpoint of `heads` on the waveforms <wave_root>/<variant>/<key>.npy -> <sdir>/<variant>.npy
    [n, H, C] float32 bag logits (native grid, lin pooling; ft_common.score_recordings). Restartable per variant
    (atomic writes; an existing file is kept). Shared by the A-dev mode and heldout_run.py H07. `species`: the class
    order every checkpoint's model.json must declare (anura15)."""
    if species is not None:
        for h in heads:
            sp = F.read_meta(h["path"]).get("species")
            if sp is not None and list(sp) != list(species):
                raise RuntimeError(f"{h['path']}: class order {sp} differs from {list(species)}")
    sdir.mkdir(parents=True, exist_ok=True)
    todo = [v for v in names if not (sdir / f"{v}.npy").exists()]
    if not todo:
        return
    fns = [F.load_model(h["path"])[0] for h in heads]
    for v in todo:
        t0 = time.perf_counter()
        es = F.EvalSet(keys, [wave_root / v / f"{k}.npy" for k in keys])
        bag, _, _ = F.score_recordings(fns, es, bs)
        F.save_npy(sdir / f"{v}.npy", np.transpose(bag, (1, 0, 2)).astype(np.float32))       # [n, H, C]
        F.log(f"SCORE {what} {v}: {len(keys)} recordings x {len(heads)} heads ({time.perf_counter() - t0:.0f}s)")
        if F.STOP["flag"]:
            raise F.Requeue()


def score_parity(sdir: Path, keys: Sequence[str], ref_root: Path, heads, names: Sequence[str]) -> Dict[str, Any]:
    """Our scores vs a stored score root (rows matched by key, same head list required)."""
    ref = ref_root / "scores"
    rkeys = [str(k) for k in json.loads((ref_root / "plan.json").read_text(encoding="utf-8"))["keys"]]
    pos = {k: i for i, k in enumerate(rkeys)}
    idx = [pos[k] for k in keys]
    same_heads = json.loads((ref / "heads.json").read_text()) == list(heads)
    rows = {}
    for v in names:
        a, b = np.load(sdir / f"{v}.npy"), np.load(ref / f"{v}.npy")[idx]
        rows[v] = {"bit_identical": bool(np.array_equal(a, b)),
                   "max_abs_diff": float(np.max(np.abs(a.astype(np.float64) - b))) if a.shape == b.shape else None}
    diffs = [r["max_abs_diff"] for r in rows.values()]
    return {"heads_json_equal": same_heads, "variants": rows, "n_keys": len(keys),
            "max_abs_diff": None if any(d is None for d in diffs) else max(diffs),
            "all_bit_identical": all(r["bit_identical"] for r in rows.values())}


def stage_score(ctx, lay: Lay, family: str) -> None:
    fam = ctx.family_cfg(family)
    heads = F.heads_list(ctx, family, partial_ok=False)
    check_seed_order(heads, ctx.cfg["arms"], ctx.cfg["checkpoints"], fam["seeds"])
    plan, don, _ = adev_plan_core(ctx)
    keys = adev_keys(ctx, lay.adev_keys)
    F.guard(keys, ctx.tables(), "adev")
    plan = dict(plan, keys=keys)
    don = don[don["key"].astype(str).isin(set(keys))].reset_index(drop=True)
    wave_root, names = ctx.cache / "adev_var", [v["name"] for v in plan["variants"]]
    root = lay.fam(family)
    sdir = root / "scores"
    hj = sdir / "heads.json"
    if hj.exists() and json.loads(hj.read_text()) != heads:
        raise SystemExit(f"{hj} lists other heads")
    sdir.mkdir(parents=True, exist_ok=True)
    F.write_json(root / "plan.json", plan)
    don.to_csv(root / "donors.csv", index=False)
    F.write_json(hj, heads)
    score_family(heads, keys, wave_root, names, sdir, int(fam["recipe"]["score_batch"]), f"adev {family}",
                 species=ctx.species)
    par = dict(family=family, **score_parity(sdir, keys, ctx.root / family / "adev", heads, names))
    F.write_json(root / "score_parity.json", par)
    F.log(f"SCORE adev parity {family}: heads equal {par['heads_json_equal']}, max |diff| {par['max_abs_diff']}, "
          f"bit identical {par['all_bit_identical']}")


# ==============================================================================================================
# ANALYZE: data objects and the two-level bootstrap
# ==============================================================================================================

def make_data(ctx, root: Path, boot: Tuple[int, int], seeds: Sequence[int]):
    """confirm_transplant.Data on a score root (absent from the A-dev truth file, ft_common.ct_adev_data)."""
    return F.ct_adev_data(F._band_ctx(ctx, root, ctx.refs["u_run"], ctx.bcfg, seeds), root, boot)


def boot_matrix(n: int, seed: int, B: int) -> np.ndarray:
    return np.random.default_rng(int(seed)).integers(0, n, size=(int(B), n))


def seed_weights(model: str, S: int, B: int, seed_string: str) -> np.ndarray:
    """[B, S] seed weights (counts / S) of seeds resampled with replacement; generator per model."""
    import band_ops as Bo

    idx = np.random.default_rng(Bo.seed_of(seed_string, "seeds", model)).integers(0, S, size=(int(B), S))
    return np.stack([np.bincount(r, minlength=S) for r in idx]).astype(np.float64) / S


def donor_m1(dsp: np.ndarray, s: str, n: int) -> np.ndarray:
    """[n, R] indicator 'the FNJV donor of (recipient, round) is species s'; R = dsp.shape[1]."""
    return np.array([[1.0 if dsp[i, r] == s else 0.0 for r in range(dsp.shape[1])] for i in range(n)])


def species_used(D, fixed: Sequence[str], rule: str, minp: int) -> Tuple[List[str], Dict[str, int]]:
    """fixed: the A-dev list as is (A-dev parity); otherwise (atest / pairs): members with >= minp donor pairs whose
    recipient lacks s. Pairs over all R rounds of the data."""
    dsp = D.donor_species(rounds_of(D))
    counts = {s: int((donor_m1(dsp, s, D.n) * D.absent[:, D.sp.index(s)][:, None]).sum()) for s in fixed}
    if rule == "fixed":
        return list(fixed), counts
    return [s for s in fixed if counts[s] >= minp], counts


def model_stats(D, ck: str, used: Sequence[str], planted_kept: Sequence[str], sw: Optional[np.ndarray]
                ) -> Dict[str, Any]:
    """T (full - bm10, FNJV donors, total), C (plant_m20 - bm10, planted-prepared donors, planted group), rho; point
    estimates (equal seed weights), recordings-only replicates (*_b1) and two-level replicates (*_b2, with sw)."""
    import confirm_transplant as CT

    R = rounds_of(D)
    dsp = D.donor_species(R)
    if sw is not None:
        D.sw = sw
    E = CT.effects(D, "fnjv", "total", "full-minus-bm10", LOSS, ck, R)
    T1 = [CT.track(D, E, donor_m1(dsp, s, D.n), D.sp.index(s)) for s in used]
    Ec = CT.effects(D, "fnjvplant", "total", "plant_m20-minus-bm10", LOSS, ck, R)
    grp = np.array([[1.0 if dsp[i, r] in D.ctx.planted else 0.0 for r in range(R)] for i in range(D.n)])
    G1 = [CT.track(D, Ec, grp, D.sp.index(s)) for s in planted_kept]
    out = {"T": float(np.mean([t[0] for t in T1])), "T_b1": np.mean([t[1] for t in T1], 0),
           "C": float(np.mean([g[0] for g in G1])), "C_b1": np.mean([g[1] for g in G1], 0),
           "T_species": {s: float(t[0]) for s, t in zip(used, T1)},
           "T_species_ci95": {s: F._ci(t[1]) for s, t in zip(used, T1)}, "E": E, "Ec": Ec}
    out["rho"] = out["T"] / out["C"]
    out["rho_b1"] = out["T_b1"] / out["C_b1"]
    if sw is not None:
        T2 = [CT.track(D, E, donor_m1(dsp, s, D.n), D.sp.index(s), two_level=True) for s in used]
        G2 = [CT.track(D, Ec, grp, D.sp.index(s), two_level=True) for s in planted_kept]
        out["T_b2"] = np.mean([t[1] for t in T2], 0)
        out["C_b2"] = np.mean([g[1] for g in G2], 0)
        out["rho_b2"] = out["T_b2"] / out["C_b2"]
    return out


def per_seed_stats(D, st: Mapping[str, Any], used, planted_kept) -> List[Dict[str, Any]]:
    """T, C, rho of each seed alone (recordings-only intervals) from the effects of model_stats."""
    import confirm_transplant as CT

    R = rounds_of(D)
    dsp = D.donor_species(R)
    grp = np.array([[1.0 if dsp[i, r] in D.ctx.planted else 0.0 for r in range(R)] for i in range(D.n)])
    rows = []
    for j in range(st["E"].shape[2]):
        E, Ec = st["E"][:, :, j:j + 1, :], st["Ec"][:, :, j:j + 1, :]
        T = [CT.track(D, E, donor_m1(dsp, s, D.n), D.sp.index(s)) for s in used]
        G_ = [CT.track(D, Ec, grp, D.sp.index(s)) for s in planted_kept]
        t, tb = float(np.mean([x[0] for x in T])), np.mean([x[1] for x in T], 0)
        c, cb = float(np.mean([x[0] for x in G_])), np.mean([x[1] for x in G_], 0)
        rows.append({"seed_index": j, "primary": (t, tb), "control": (c, cb), "ratio": (t / c, tb / cb)})
    return rows


def p_two_sided_plus1(b: np.ndarray) -> float:
    b = np.asarray(b, np.float64)
    b = b[np.isfinite(b)]
    if b.size == 0:
        return float("nan")
    return float(min(1.0, 2.0 * (1 + min(int((b <= 0).sum()), int((b >= 0).sum()))) / (b.size + 1)))


def p_two_sided_old(b: np.ndarray) -> float:
    """ft_common._ratio_rows' p (no +1), only for the A-dev parity comparison."""
    return float(min(1.0, 2 * min(np.mean(b <= 0), np.mean(b >= 0))))


def heads_seeds(D, arm: str, ck: str) -> List[int]:
    return [int(h["seed"]) for h in D.heads if h["arm"] == arm and h["loss"] == LOSS and h["ck"] == ck]


def check_data(D, seeds, cks, ref_keys: Sequence[str], ref_don) -> None:
    if list(D.keys) != list(ref_keys):
        raise RuntimeError(f"{D.root}: recipient keys differ")
    cols = ["key", "src", "round", "donor_key", "donor_species"]
    a = D.don[cols].astype(str).reset_index(drop=True)
    b = ref_don[cols].astype(str).reset_index(drop=True)
    if not a.equals(b):
        raise RuntimeError(f"{D.root}: donors differ from the reference donors")
    for ck in cks:
        for arm in ("full", "bm10", "plant_m20"):
            if heads_seeds(D, arm, ck) != list(seeds):
                raise RuntimeError(f"{D.root}: seeds of {arm}/{ck} are {heads_seeds(D, arm, ck)}")


# ==============================================================================================================
# cmAP5 (secondary): U1's per-species AP and cmAP5 pairing (devu_work.ap, devu_report.table_a)
# ==============================================================================================================

def cmap_pair(S_of, seeds, Y: np.ndarray, bidx: np.ndarray, species, planted, min_pos: int, ck: str,
              arm: str = "full", ref: str = "bm10") -> Dict[str, Any]:
    """cmAP5(arm) - cmAP5(ref), mean over seeds, paired bootstrap over recordings (bidx [B, n]); per-species
    bootstrap AP stored as float32 like devu_work.eval_unit, then devu_report.table_a's group mean and intervals."""
    import devu_report as rep
    import devu_work as W

    mask = rep.species_groups(Y, species, planted, min_pos)["cmAP5"]
    Yb = Y.astype(bool)

    def ap_all(S):
        pt = W.per_species(W.ap, Yb, S)
        bb = np.full((bidx.shape[0], Y.shape[1]), np.nan, dtype=np.float32)
        for b in range(bidx.shape[0]):
            bb[b] = W.per_species(W.ap, Yb[bidx[b]], S[bidx[b]])
        return pt, bb
    pts, boots = {}, {}
    for a in (arm, ref):
        for s in seeds:
            pts[(a, s)], boots[(a, s)] = ap_all(S_of(a, ck, s))
    d_seed = np.array([float(rep.nanmean_cols(pts[(arm, s)], mask) - rep.nanmean_cols(pts[(ref, s)], mask))
                       for s in seeds])
    bd = np.mean([rep.nanmean_cols(boots[(arm, s)], mask) - rep.nanmean_cols(boots[(ref, s)], mask) for s in seeds],
                 axis=0)
    bv = bd[~np.isnan(bd)]
    return {"ck": ck, "pair": f"{arm} - {ref}", "n_species": int(mask.sum()),
            "species": " ".join(s for s, m in zip(species, mask) if m), "n_seeds": len(seeds),
            "diff": float(np.mean(d_seed)), "ci95": list(rep.interval(bd, 2.5, 97.5)),
            "ci90": list(rep.interval(bd, 5, 95)), "p_raw": p_two_sided_plus1(bv),
            "sd_seeds": float(np.std(d_seed, ddof=1)) if len(seeds) > 1 else float("nan"),
            "cmap_arm": float(np.mean([rep.nanmean_cols(pts[(arm, s)], mask) for s in seeds])),
            "cmap_ref": float(np.mean([rep.nanmean_cols(pts[(ref, s)], mask) for s in seeds]))}


# ==============================================================================================================
# ANALYZE
# ==============================================================================================================

def analyze_core(Ds: Mapping[str, Any], cks: Sequence[str], used: Sequence[str], planted_kept: Sequence[str],
                 sws: Mapping[str, np.ndarray], ref_ck: str, frozen: str = "frozen") -> Dict[str, Any]:
    """Every model's stats at every checkpoint (frozen: both, contrasts use ref_ck) and the FT - frozen contrasts.
    Pure function of the data objects (used by ANALYZE, the A-dev parity and the self-check)."""
    st = {(m, ck): model_stats(D, ck, used, planted_kept, sws.get(m)) for m, D in Ds.items() for ck in cks}
    con = {}
    fz = st[(frozen, ref_ck)]
    for m in Ds:
        if m == frozen:
            continue
        for ck in cks:
            a = st[(m, ck)]
            c = {"delta_R": fz["rho"] - a["rho"], "delta_R_b1": fz["rho_b1"] - a["rho_b1"],
                 "diff_T": a["T"] - fz["T"], "diff_T_b1": a["T_b1"] - fz["T_b1"],
                 "diff_C": a["C"] - fz["C"], "diff_C_b1": a["C_b1"] - fz["C_b1"],
                 "diff_rho": a["rho"] - fz["rho"], "diff_rho_b1": a["rho_b1"] - fz["rho_b1"]}
            if "rho_b2" in a and "rho_b2" in fz:
                c.update(delta_R_b2=fz["rho_b2"] - a["rho_b2"], diff_T_b2=a["T_b2"] - fz["T_b2"],
                         diff_C_b2=a["C_b2"] - fz["C_b2"])
            con[(m, ck)] = c
    return {"stats": st, "contrasts": con}


def iv(b) -> Dict[str, Any]:
    b = np.asarray(b, np.float64)
    return {"ci95": F._ci(b), "ci90": F._ci(b, 5, 95), "p_raw": p_two_sided_plus1(b),
            "n_finite": int(np.isfinite(b).sum())}


def secondary_rows(res, models: Sequence[str], cks, used, planted_kept, frozen="frozen", ref_ck="best_micro"):
    rows = []
    for (m, ck), s in res["stats"].items():
        for q, b1, b2 in (("T", "T_b1", "T_b2"), ("C", "C_b1", "C_b2"), ("rho", "rho_b1", "rho_b2")):
            r = {"kind": "model", "model": m, "ck": ck, "quantity": q, "est": s[q],
                 "ci95_recordings_only": F._ci(s[b1]), "p_recordings_only": p_two_sided_plus1(s[b1])}
            if b2 in s:
                r.update(ci95_two_level=F._ci(s[b2]), ci90_two_level=F._ci(s[b2], 5, 95),
                         p_two_level=p_two_sided_plus1(s[b2]))
            r["species"] = " ".join(planted_kept if q == "C" else used)
            rows.append(r)
    for (m, ck), c in res["contrasts"].items():
        for q in ("delta_R", "diff_T", "diff_C", "diff_rho"):
            r = {"kind": "contrast", "model": m, "ck": ck, "frozen_ck": ref_ck, "quantity": q, "est": c[q],
                 "ci95_recordings_only": F._ci(c[f"{q}_b1"]), "ci90_recordings_only": F._ci(c[f"{q}_b1"], 5, 95),
                 "p_recordings_only": p_two_sided_plus1(c[f"{q}_b1"])}
            if f"{q}_b2" in c:
                r.update(ci95_two_level=F._ci(c[f"{q}_b2"]), ci90_two_level=F._ci(c[f"{q}_b2"], 5, 95),
                         p_two_level=p_two_sided_plus1(c[f"{q}_b2"]))
            rows.append(r)
    return rows


def adev_reference_parity(ctx, res, Ds, used, planted_kept, families, tol: float) -> Dict[str, Any]:
    """Compare with the stored GPU-server rows (ft_common._ratio_rows via frozen_toaster_ft.compare)."""
    import pandas as pd

    worst, rows = 0.0, []

    def cmp(name, a, b):
        nonlocal worst
        a, b = np.atleast_1d(np.asarray(a, np.float64)), np.atleast_1d(np.asarray(b, np.float64))
        d = float(np.max(np.abs(a - b)))
        worst = max(worst, d)
        rows.append({"what": name, "ours": a.tolist(), "stored": b.tolist(), "abs_diff": d})
    fz = res["stats"][("frozen", "best_micro")]
    qmap = {"primary": ("T", "T_b1"), "control": ("C", "C_b1"), "ratio": ("rho", "rho_b1")}
    for f in families:
        ref = pd.read_csv(ctx.root / f / "report_frozen_toaster" / "tracking_ratio_vs_frozen.csv")
        for r in ref.itertuples():
            q, qb = qmap[r.quantity]
            a = res["stats"][(f, r.ck)]
            tag = f"{f}/{r.ck}/{r.quantity}"
            cmp(f"{tag}/est", a[q], r.est)
            cmp(f"{tag}/ci95", F._ci(a[qb]), json.loads(r.ci95))
            cmp(f"{tag}/frozen_est", fz[q], r.frozen_bce_best_micro)
            cmp(f"{tag}/frozen_ci95", F._ci(fz[qb]), json.loads(r.frozen_ci95))
            d = a[qb] - fz[qb]
            cmp(f"{tag}/diff_ft_minus_frozen", a[q] - fz[q], r.diff_ft_minus_frozen)
            cmp(f"{tag}/diff_ci95", F._ci(d), json.loads(r.diff_ci95))
            cmp(f"{tag}/diff_p_two_sided", p_two_sided_old(d), r.diff_p_two_sided)
            want = " ".join(planted_kept if r.quantity == "control" else used)
            if str(r.species_used) != want:
                rows.append({"what": f"{tag}/species_used", "ours": want, "stored": r.species_used, "abs_diff": None})
                worst = float("inf")
        # frozen heads per seed (frozen_per_seed_tracking.csv)
        ps = pd.read_csv(ctx.root / f / "report_frozen_toaster" / "frozen_per_seed_tracking.csv")
        seeds = heads_seeds(Ds["frozen"], "full", "best_micro")
        for ck in ctx.cfg["checkpoints"]:
            st = res["stats"][("frozen", ck)]
            per = per_seed_stats(Ds["frozen"], st, used, planted_kept)
            for j, sd in enumerate(seeds):
                for q in ("primary", "control", "ratio"):
                    rr = ps[(ps.seed.astype(str) == str(sd)) & (ps.ck == ck) & (ps.quantity == q)].iloc[0]
                    pt, b = per[j][q]
                    cmp(f"{f}/frozen_seed{sd}/{ck}/{q}", [pt] + F._ci(b), [rr.est, rr.lo, rr.hi])
            for q in ("primary", "control", "ratio"):
                rr = ps[(ps.seed.astype(str) == "all") & (ps.ck == ck) & (ps.quantity == q)].iloc[0]
                key, kb = qmap[q]
                cmp(f"{f}/frozen_all/{ck}/{q}", [st[key]] + F._ci(st[kb]), [rr.est, rr.lo, rr.hi])
    return {"max_abs_diff": worst, "tol": tol, "passed": bool(worst <= tol), "n_compared": len(rows), "rows": rows}


def adev_cmap_parity(ctx, families, tol: float) -> Dict[str, Any]:
    """cmap_pair on the stored A-dev unit outputs (val_outputs.npz, U1n resamples) vs <F>/report/a_pairs.csv."""
    import pandas as pd

    u_run = ctx.refs["u_run"]
    t = np.load(u_run / "eval" / "val_truth.npz")
    bidx = np.load(u_run / "eval" / "boot_idx.npy")
    Y = t["Y_bag"].astype(bool)
    tkeys = [str(k) for k in t["keys"]]
    out, worst = [], 0.0
    for f in families:
        seeds = ctx.family_cfg(f)["seeds"]
        cache: Dict[Tuple[str, int], Any] = {}

        def S_of(arm, ck, seed, f=f):
            if (arm, seed) not in cache:
                cache[(arm, seed)] = np.load(ctx.unit_dir(f, f"{arm}__{LOSS}__s{seed}") / "val_outputs.npz")
            z = cache[(arm, seed)]
            if [str(k) for k in z["keys"]] != tkeys:
                raise RuntimeError("val_outputs keys differ from the truth keys")
            return np.asarray(z[f"{ck}__clean__bag"], np.float64)
        ref = pd.read_csv(ctx.root / f / "report" / "a_pairs.csv")
        for ck in ctx.cfg["checkpoints"]:
            r = cmap_pair(S_of, seeds, Y, bidx, ctx.species, ctx.planted, int(ctx.ucfg["eval"]["min_pos"]), ck)
            q = ref[(ref.checkpoint == ck) & (ref.loss == LOSS) & (ref.level == "bag") & (ref.pair == "full - bm10")
                    & (ref.group == "cmAP5")].iloc[0]
            d = max(abs(r["diff"] - q["diff"]), abs(r["ci95"][0] - q["ci95_lo"]), abs(r["ci95"][1] - q["ci95_hi"]),
                    abs(r["ci90"][0] - q["ci90_lo"]), abs(r["ci90"][1] - q["ci90_hi"]),
                    abs(r["p_raw"] - q["p_boot_two_sided"]))
            worst = max(worst, d)
            out.append({"family": f, "ck": ck, "ours": r, "stored": {k: float(q[k]) for k in
                        ("diff", "ci95_lo", "ci95_hi", "ci90_lo", "ci90_hi", "p_boot_two_sided")}, "abs_diff": d})
    return {"max_abs_diff": worst, "tol": tol, "passed": bool(worst <= tol), "rows": out}


def stage_analyze(ctx, lay: Lay, args) -> Dict[str, Any]:
    import pandas as pd

    A = ctx.cfg["atest"]
    cks = list(ctx.cfg["checkpoints"])
    fz_seeds = list(A["frozen"]["seeds"])
    # A-dev mode: subset = H07 inference rules; all = the development resamples and species list (parity)
    fams = list(getattr(args, "family", None) or host_families(ctx))
    if lay.adev_keys == "subset":
        boot, rule = (int(A["boot_seed"]), int(A["bootstrap"])), "pairs"
    else:
        P = A["adev_parity"]
        boot, rule = (int(P["boot_seed"]), int(P["bootstrap"])), "fixed"
    plan, ref_don, _ = adev_plan_core(ctx)
    keys = adev_keys(ctx, lay.adev_keys)
    F.guard(keys, ctx.tables(), "adev")
    ref_don = ref_don[ref_don["key"].astype(str).isin(set(keys))].reset_index(drop=True)
    names = [v["name"] for v in plan["variants"]]
    if args.adev_source == "stored":
        roots = {f: materialize_subset(ctx.root / f / "adev", lay.base / "stored" / f, keys, names) for f in fams}
    else:
        roots = {f: lay.fam(f) for f in fams}
    roots["frozen"] = materialize_subset(frozen_ref_root(ctx), lay.base / "stored" / "frozen", keys, names)
    out = lay.base / f"analysis_{args.adev_source}"
    out.mkdir(parents=True, exist_ok=True)
    Ds = {m: make_data(ctx, roots[m], boot, fz_seeds if m == "frozen" else ctx.family_cfg(m)["seeds"])
          for m in ["frozen"] + fams}
    for m, D in Ds.items():
        check_data(D, fz_seeds if m == "frozen" else ctx.family_cfg(m)["seeds"], cks, keys, ref_don)
    n = Ds["frozen"].n
    bidx = boot_matrix(n, boot[0], boot[1])
    bw = np.stack([np.bincount(r, minlength=n) for r in bidx]).astype(np.float64)
    for m, D in Ds.items():
        if not np.array_equal(D.bw, bw):
            raise RuntimeError(f"{m}: recording resamples differ from default_rng({boot[0]}).integers(0, n, ({boot[1]}, n))")
    bw_sha = hashlib.sha256(np.ascontiguousarray(bidx.astype(np.int64)).tobytes()).hexdigest()
    # fixed species lists: test-split = config lists; the audit = the audit dev_band perch2n A-dev read-out that
    # every data object reads (species_from), cross-checked with every stored COMPARE report of this host
    fixed = list(A["species_fixed"]) if A.get("species_fixed") else list(Ds["frozen"].sp_mean)
    planted = list(A["planted_fixed"]) if A.get("planted_fixed") else list(Ds["frozen"].planted_kept)
    for m, D in Ds.items():
        if list(D.sp_mean) != fixed or list(D.planted_kept) != planted:
            raise RuntimeError(f"{m}: species lists of the data object differ from the fixed lists")
    for sf in [p for p in species_fixed_files(ctx) if p.exists()]:
        sref = pd.read_csv(sf)
        srow = sref[(sref.ck == "best_micro") & (sref.quantity == "primary")].iloc[0]
        crow = sref[(sref.ck == "best_micro") & (sref.quantity == "control")].iloc[0]
        if str(srow.species_used).split() != fixed or str(crow.species_used).split() != planted:
            raise RuntimeError(f"fixed species lists differ from the stored A-dev read-out {sf}")
    used, counts = species_used(Ds["frozen"], fixed, rule, int(A["min_donor_pairs"]))
    S_by = {m: len(fz_seeds if m == "frozen" else ctx.family_cfg(m)["seeds"]) for m in Ds}
    sws = {m: seed_weights(m, S_by[m], boot[1], str(A["seed_boot_seed"])) for m in Ds}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = analyze_core(Ds, cks, used, planted, sws, str(A["reference_ck_frozen"]))
    info = {"dataset": "adev", "n_recordings": n, "bootstrap": boot[1], "boot_seed": boot[0],
            "bw_sha256": bw_sha, "seed_boot_seed": A["seed_boot_seed"], "species_fixed": fixed,
            "species_used": used, "pair_counts_recipient_lacking_s": counts, "planted_kept": planted,
            "roots": {m: str(r) for m, r in roots.items()}, "code_sha256": code_sha(),
            "seed_weight_sha256": {m: hashlib.sha256(w.tobytes()).hexdigest() for m, w in sws.items()},
            "written": time.strftime("%F %T")}
    rows = secondary_rows(res, fams, cks, used, planted)
    pd.DataFrame(rows).to_csv(out / "regimes.csv", index=False)
    seed_rows, sp_rows = [], []
    for m, D in Ds.items():
        seeds = heads_seeds(D, "full", "best_micro")
        for ck in cks:
            st = res["stats"][(m, ck)]
            for j, r in enumerate(per_seed_stats(D, st, used, planted)):
                for q in ("primary", "control", "ratio"):
                    pt, b = r[q]
                    seed_rows.append({"model": m, "seed": seeds[j], "ck": ck, "quantity": q, "est": pt,
                                      "lo": F._ci(b)[0], "hi": F._ci(b)[1]})
            for s in used:
                sp_rows.append({"model": m, "ck": ck, "species": s, "pairs_recipient_lacking_s": counts[s],
                                "T_s": st["T_species"][s], "ci95_recordings_only": st["T_species_ci95"][s]})
    pd.DataFrame(seed_rows).to_csv(out / "per_seed_tracking.csv", index=False)
    pd.DataFrame(sp_rows).to_csv(out / "per_species_tracking.csv", index=False)
    summary: Dict[str, Any] = {"info": info}
    info.update(adev_keys=lay.adev_keys, adev_source=args.adev_source, families=fams, rule=rule,
                rounds=rounds_of(Ds["frozen"]), variants=[v["name"] for v in plan["variants"]],
                keys_sha256=hashlib.sha256("\n".join(keys).encode()).hexdigest())
    # table rows: Delta_R = rho_frozen(best_micro) - rho_m(ck), two-level and recordings-only intervals
    summary["table8"] = [
        {"model": m, "ck": ck, "frozen_ck": str(A["reference_ck_frozen"]), "delta_R": c["delta_R"],
         "rho_m": res["stats"][(m, ck)]["rho"], "rho_frozen": res["stats"][("frozen", str(A["reference_ck_frozen"]))]["rho"],
         "T_m": res["stats"][(m, ck)]["T"], "C_m": res["stats"][(m, ck)]["C"],
         "two_level": iv(c["delta_R_b2"]) if "delta_R_b2" in c else None,
         "recordings_only": iv(c["delta_R_b1"])}
        for (m, ck), c in res["contrasts"].items()]
    if lay.adev_keys == "all":
        tol = float(A["adev_parity"]["tol"])
        par = adev_reference_parity(ctx, res, Ds, used, planted, fams, tol)
        F.write_json(out / "parity_vs_stored.json", par)
        summary["parity_vs_stored"] = {k: v for k, v in par.items() if k != "rows"}
        if args.adev_source == "stored" and not args.skip_cmap_parity:
            cp = adev_cmap_parity(ctx, fams, tol)
            F.write_json(out / "parity_cmap_vs_a_pairs.json", cp)
            summary["parity_cmap"] = {k: v for k, v in cp.items() if k != "rows"}
    summary["secondary"] = rows
    F.write_json(out / "summary.json", summary)
    F.log(f"ANALYZE adev: {out}; species used {used}")
    if "parity_vs_stored" in summary:
        F.log(f"ANALYZE adev parity: {summary['parity_vs_stored']} {summary.get('parity_cmap', '')}")
        if not summary["parity_vs_stored"]["passed"] or not summary.get("parity_cmap", {"passed": True})["passed"]:
            raise SystemExit("A-dev parity FAILED")
    return summary


# ==============================================================================================================
# driver
# ==============================================================================================================

def make_ctx(cfg):
    ctx = F.FTContext(cfg)
    return ctx


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", required=True, help=",".join(STAGES))
    ap.add_argument("--family", action="append", default=[],
                    help="SCORE / ANALYZE: perch_partial | perch_full (Slurm cluster) | cnn (GPU server)")
    ap.add_argument("--adev-keys", choices=["subset", "all"], default="subset",
                    help="subset: the 100 dose-XAI A-dev recordings; all: the 446 (parity with ft_rev.py / cnn_rev.py)")
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    ap.add_argument("--adev-source", choices=["stored", "rescored"], default="stored",
                    help="ANALYZE: the stored A-dev scores (subset rows) or this script's SCORE output")
    ap.add_argument("--skip-cmap-parity", action="store_true")
    a = ap.parse_args(argv)
    stages = [s.strip().upper() for s in a.stages.split(",") if s.strip()]
    for s in stages:
        if s not in STAGES:
            raise SystemExit(f"unknown stage {s}")
    cfg = read_config(a.config)
    ctx = make_ctx(cfg)
    if ctx.profile not in ("pegasus", "toaster"):
        raise SystemExit(f"profile {ctx.profile}: the A-dev mode runs on the Slurm cluster (Perch families) or the GPU server (CNN)")
    check_root(ctx)
    bad = [f for f in a.family if f not in host_families(ctx)]
    if bad:
        raise SystemExit(f"families {bad} do not run on {ctx.profile} (host_families: {host_families(ctx)})")
    if "SCORE" in stages and not a.family:
        raise SystemExit("SCORE needs --family")
    lay = Lay(ctx, a.adev_keys)
    lay.base.mkdir(parents=True, exist_ok=True)
    F.write_json(lay.base / "provenance" / f"ft_atest_{os.environ.get('PAMWSL_JOB_ID', 'local')}_{int(time.time())}.json",
                 {"argv": sys.argv, "profile": ctx.profile, "code_sha256": code_sha(),
                  "host": os.uname().nodename if hasattr(os, "uname") else ""})
    for s in stages:
        t0 = time.perf_counter()
        F.log(f"=== {s} ===")
        if s == "VARIANTS":
            stage_variants(ctx, lay, a)
        elif s == "SCORE":
            for fam in a.family:
                stage_score(ctx, lay, fam)
        elif s == "ANALYZE":
            stage_analyze(ctx, lay, a)
        F.log(f"=== {s} finished in {time.perf_counter() - t0:.0f}s ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
