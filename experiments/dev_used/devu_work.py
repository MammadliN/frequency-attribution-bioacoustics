"""Worker-side functions of experiment U1 (process-pool entry points; plain-dict tasks).

  load_tables   FNJV training table + AnuraSet VALIDATION table. The AnuraSet test rows are dropped
                here and only their keys are kept, as a guard (`assert_not_test`).
  embed_task    one recording through one audio arm -> encoder -> NPZ (segment-cache format)
  head_unit     one linear MIL head (pamwsl.train.train_model) + validation outputs
  eval_unit     per-species AP / AUROC of one head with bootstrap arrays over validation recordings
  probe_task    one cross-validated linear probe (grouped by recording)
"""

from __future__ import annotations

import os
import time
import traceback
import zlib
from pathlib import Path
from typing import Any, Dict, FrozenSet, Mapping, Tuple

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------------------
# Tables (never the test split)
# --------------------------------------------------------------------------------------

def load_tables(paths, sset, check_audio: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame, FrozenSet[str]]:
    """(FNJV train table, AnuraSet validation table, keys of the AnuraSet test files).

    The label CSV has to be read to derive the pamwsl validation split; the test rows are discarded
    immediately. Nothing else of the test split (audio, embeddings, predictions) is ever opened.
    """
    from pamwsl.data import DataCheckError, load_anuraset_table, load_fnjv_train_table, split_anuraset

    train, _ = load_fnjv_train_table(sset, paths, resolve_audio=check_audio)
    anura = load_anuraset_table(sset.species, paths[sset.anuraset_labels_key], paths[sset.eval_audio_root_key],
                                check_audio=False)
    _, val, test = split_anuraset(anura, sset.validation.test_size, sset.validation.split_seed,
                                  sset.validation.protocol)
    test_keys = frozenset(test["key"].astype(str))
    del test, anura
    val = val.reset_index(drop=True)
    assert_not_test(val["key"], test_keys)
    assert_not_test(train["key"], test_keys)
    if check_audio:
        missing = [p for p in val["audio_path"] if not Path(p).exists()]
        if missing:
            raise DataCheckError(f"{len(missing)} validation wav files missing, e.g. {missing[:3]}")
    return train, val, test_keys


def load_arep_table(paths, sset, check_audio: bool = True) -> Tuple[pd.DataFrame, FrozenSet[str]]:
    """A-rep: the official AnuraSet TRAIN pool minus the pamwsl validation split (A-dev).
    Returns (A-rep table, test keys). The test subset is dropped immediately (keys only, never read).
    Test-run data: refused unless the test-run stage is active (audit.splits.require_test_run)."""
    from audit.splits import require_test_run
    require_test_run("load_arep_table")
    from pamwsl.data import DataCheckError, load_anuraset_table, split_anuraset

    anura = load_anuraset_table(sset.species, paths[sset.anuraset_labels_key], paths[sset.eval_audio_root_key],
                                check_audio=False)
    pool, val, test = split_anuraset(anura, sset.validation.test_size, sset.validation.split_seed,
                                     sset.validation.protocol)
    test_keys = frozenset(test["key"].astype(str))
    del test, anura
    vk = set(val["key"].astype(str))
    arep = pool[~pool["key"].astype(str).isin(vk)].reset_index(drop=True)
    assert_not_test(arep["key"], test_keys)
    if set(arep["key"].astype(str)) & vk:
        raise RuntimeError("A-rep overlaps A-dev")
    if check_audio:
        missing = [p for p in arep["audio_path"] if not Path(p).exists()]
        if missing:
            raise DataCheckError(f"{len(missing)} A-rep wav files missing, e.g. {missing[:3]}")
    return arep, test_keys


def assert_not_test(keys, test_keys: FrozenSet[str]) -> None:
    bad = sorted(set(map(str, keys)) & set(test_keys))
    if bad:
        raise RuntimeError(f"AnuraSet TEST recordings requested (forbidden): {bad[:5]}")


# --------------------------------------------------------------------------------------
# Embedding
# --------------------------------------------------------------------------------------

def embed_task(task: Dict[str, Any]) -> Dict[str, Any]:
    """{'key', 'audio_path', 'cache', 'arm', ['out_path'], ['measure_only', 'sr']} -> status dict with
    the realised band levels. Uses the embedder of pamwsl.birdnet.init_extract_worker."""
    import pamwsl.birdnet as bn
    from pamwsl.audio import birdnet_batch

    from devu_audio import arm_audio

    t0 = time.perf_counter()
    emb = bn._WORKER_EMBEDDER
    res: Dict[str, Any] = {"key": task["key"], "cache": task["cache"]}
    if task.get("measure_only"):
        _, stats = arm_audio(Path(task["audio_path"]), task["key"], int(task["sr"]), task["arm"])
        res.update(stats, status="measured", seconds=time.perf_counter() - t0)
        return res
    if emb is None:
        raise RuntimeError("extract worker not initialised")
    out_path = Path(task["out_path"])
    if task.get("native_fn"):
        from devu_native import validate_native as check
    else:
        check = bn.validate_segments
    if out_path.exists():
        try:
            e, s, n = bn.load_npz(out_path)
            check(e, s, n, dim=emb.dim, where=str(out_path))
            res.update(status="exists", rows=int(e.shape[0]))
            return res
        except Exception:
            out_path.unlink()
    mono, stats = arm_audio(Path(task["audio_path"]), task["key"], int(emb.sample_rate), task["arm"])
    if task.get("native_fn"):
        # native-input Perch: windowing and embedding by the named native path,
        # contract fn(embedder, mono, sr) -> (emb [W, dim], starts_s [W], ends_s [W], info).
        import importlib

        mod, fn = str(task["native_fn"]).split(":")
        e, starts, ends, info = getattr(importlib.import_module(mod), fn)(emb, mono, int(emb.sample_rate))
        e, starts, ends = np.asarray(e, np.float32), np.asarray(starts, np.float32), np.asarray(ends, np.float32)
        del mono
        res.update(native_fn=task["native_fn"], native_grid=info.get("grid"), tiled=bool(info.get("tiled")),
                   seconds_audio=float(info.get("seconds", np.nan)))
    else:
        batch, starts, ends = birdnet_batch(mono, int(emb.sample_rate))
        del mono
        e = emb.embed(batch)
        del batch
    check(e, starts, ends, dim=emb.dim, where=str(task["audio_path"]))
    bn.save_npz(out_path, e, starts, ends)
    e2, s2, n2 = bn.load_npz(out_path)
    check(e2, s2, n2, expected_rows=e.shape[0], dim=emb.dim, where=str(out_path))
    res.update(stats, status="extracted", rows=int(e.shape[0]), seconds=time.perf_counter() - t0)
    return res


# --------------------------------------------------------------------------------------
# Heads
# --------------------------------------------------------------------------------------

def parse_store_aliases(text: str) -> Tuple[Tuple[str, str], ...]:
    """'old=>new;old2=>new2' -> ((old, new), (old2, new2)); empty or blank text -> ()."""
    out = []
    for item in str(text or "").split(";"):
        if not item.strip():
            continue
        if "=>" not in item:
            raise ValueError(f"store alias {item!r}: expected 'old=>new'")
        a, b = item.split("=>", 1)
        if not a.strip():
            raise ValueError(f"store alias {item!r}: empty old path")
        out.append((a.strip(), b.strip()))
    return tuple(out)


# Store-path aliases: two directory names that hold the same bytes (e.g. an embedding cache copied byte-equal to a
# new location). Spec comparisons (fingerprint, recipe parity) map the old name to the new one; no file is read under
# the old name. Empty by default; set AUDIT_STORE_ALIASES="old=>new;old2=>new2" to use it.
_STORE_ALIASES: Tuple[Tuple[str, str], ...] = parse_store_aliases(os.environ.get("AUDIT_STORE_ALIASES", ""))


def canon_store_paths(obj: Any) -> Any:
    """Copy of obj with every string path of an aliased store written under its new name (recursive).
    Without aliases obj itself is returned unchanged."""
    if not _STORE_ALIASES:
        return obj
    if isinstance(obj, str):
        for a, b in _STORE_ALIASES:
            obj = obj.replace(a, b)
        return obj
    if isinstance(obj, dict):
        return {k: canon_store_paths(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [canon_store_paths(v) for v in obj]
    return obj


HEAD_VOLATILE = ("unit_dir", "label")


def head_fingerprint(spec: Mapping[str, Any]) -> str:
    from pamwsl.provenance import canonical_json, sha256_text

    return sha256_text(canonical_json({k: canon_store_paths(v) for k, v in spec.items() if k not in HEAD_VOLATILE}))


def head_done(spec: Mapping[str, Any]) -> bool:
    from pamwsl.provenance import read_json
    from pamwsl.units import UnitDir

    unit = UnitDir(Path(spec["unit_dir"]))
    if not unit.done:
        return False
    stored = read_json(unit.final / "unit.json")
    if head_fingerprint(stored) != head_fingerprint(spec):
        raise RuntimeError(f"{unit.final} is DONE but was produced by a different spec; use a new runs root")
    return True


def _outputs(model, bags) -> Tuple[np.ndarray, np.ndarray]:
    import torch

    bag, inst = [], []
    with torch.no_grad():
        model.eval()
        for b in bags:
            bl, il = model(b.embeddings)
            bag.append(bl.cpu().numpy())
            inst.append(il.cpu().numpy())
    return np.asarray(bag, dtype=np.float32), np.concatenate(inst, axis=0).astype(np.float32)


def head_unit(spec: Dict[str, Any]) -> Dict[str, Any]:
    """Train one head on FNJV (arm stores) with the AnuraSet validation bags and
    store its validation outputs: clean audio (bag + instance logits) and every cue-injection cache
    (bag logits). spec keys: unit_dir, label, profile, species_set, arm, loss, seed, train_cfg, dim,
    fnjv_dirs, plant_dirs (or None), planted_species, val_dirs, inj_dirs {name: [dirs]}, checkpoints,
    train_keys / val_keys (smoke subsets or None)."""
    import torch

    from pamwsl.bags import build_bags
    from pamwsl.birdnet import EmbeddingStore
    from pamwsl.model import load_model
    from pamwsl.paths import load_paths
    from pamwsl.provenance import code_hash, utc_now, write_json
    from pamwsl.species import get_species_set
    from pamwsl.train import Seeds, TrainConfig, train_model
    from pamwsl.units import UnitDir, job_id

    if spec.get("native"):
        from devu_native import use_native_validation

        use_native_validation()
    unit = UnitDir(Path(spec["unit_dir"]))
    if head_done(spec):
        return {"label": spec["label"], "status": "skipped"}
    tmp = unit.begin()
    log_fh = open(tmp / "log.txt", "w", encoding="utf-8")

    def log(msg: str) -> None:
        log_fh.write(f"{msg}\n")
        log_fh.flush()

    t0 = time.perf_counter()
    try:
        torch.set_num_threads(1)
        log(f"[{utc_now()}] unit {spec['label']} job={job_id()}")
        write_json(tmp / "unit.json", spec)
        paths = load_paths(spec["profile"])
        sset = get_species_set(spec["species_set"])
        species = list(sset.species)
        train, val, test_keys = load_tables(paths, sset, check_audio=False)
        if spec.get("train_keys") is not None:
            train = train[train["key"].isin(set(spec["train_keys"]))].reset_index(drop=True)
        if spec.get("val_keys") is not None:
            val = val[val["key"].isin(set(spec["val_keys"]))].reset_index(drop=True)
        assert_not_test(val["key"], test_keys)
        dim = int(spec["dim"])
        stores = {"FNJV": EmbeddingStore([Path(d) for d in spec["fnjv_dirs"]], f"fnjv:{spec['arm']}"),
                  "ANURASET": EmbeddingStore([Path(d) for d in spec["val_dirs"]], "val")}
        train = train.copy()
        if spec.get("plant_dirs"):
            # Planted-species recordings are read ONLY from the plant cache (no fall-back to bm10).
            planted = train["label_code"].astype(str).isin(set(spec["planted_species"]))
            train.loc[planted, "source"] = "FNJV_PLANT"
            stores["FNJV_PLANT"] = EmbeddingStore([Path(d) for d in spec["plant_dirs"]], f"plant:{spec['arm']}")
        train_bags = build_bags(train, stores, species, dim=dim)
        val_bags = build_bags(val, stores, species, dim=dim)
        train[["key", "label_code", "source"]].to_csv(tmp / "train_order.csv", index=False)
        log(f"bags: train={len(train_bags)} val={len(val_bags)}")

        cfg = TrainConfig.from_dict(spec["train_cfg"])
        result = train_model(train_bags, val_bags, species, spec["loss"], cfg, Seeds.same(int(spec["seed"])), tmp,
                             log=log)
        write_json(tmp / "history.json", result.history)
        write_json(tmp / "selection.json", {
            "rule": "best_micro (validation bag micro-F1, strict >, earliest epoch on ties); last = final epoch",
            "best_micro_epoch": result.best_micro_epoch, "best_micro_val": result.best_micro_val,
            "stop_epoch": result.stop_epoch, "early_stopped": result.early_stopped})

        inj_bags = {name: build_bags(val, {"ANURASET": EmbeddingStore([Path(d) for d in dirs], name)}, species,
                                     dim=dim)
                    for name, dirs in (spec.get("inj_dirs") or {}).items()}
        out: Dict[str, np.ndarray] = {"keys": np.array([b.key for b in val_bags]),
                                      "n_inst": np.array([b.n_instances for b in val_bags], dtype=np.int64)}
        for ck in spec["checkpoints"]:
            model = load_model(Path(result.checkpoints[ck]), dim, len(species), cfg.pooling)
            bag, inst = _outputs(model, val_bags)
            out[f"{ck}__clean__bag"], out[f"{ck}__clean__inst"] = bag, inst
            for name, bags in inj_bags.items():
                out[f"{ck}__{name}__bag"] = _outputs(model, bags)[0]
        np.savez_compressed(tmp / "val_outputs.npz", **out)
        write_json(tmp / "provenance.json", {"unit": spec["label"], "job_id": job_id(), "finished_utc": utc_now(),
                                             "code_hash": code_hash()[0], "fingerprint": head_fingerprint(spec),
                                             "seconds": time.perf_counter() - t0,
                                             "stores": {k: [str(d) for d in s.dirs] for k, s in stores.items()}})
        log(f"done in {time.perf_counter() - t0:.0f}s; best_micro epoch {result.best_micro_epoch}, "
            f"stop epoch {result.stop_epoch}")
        log_fh.close()
        unit.commit(tmp)
        return {"label": spec["label"], "status": "done", "best_micro_epoch": result.best_micro_epoch,
                "stop_epoch": result.stop_epoch, "seconds": time.perf_counter() - t0}
    except BaseException:
        log(traceback.format_exc())
        log_fh.close()
        raise


def score_unit(task: Dict[str, Any]) -> Dict[str, Any]:
    """A-rep / replay: score a FROZEN head of the U run on another AnuraSet set, no training.
    task: {'spec' (the new unit's spec = its unit.json), 'source_dir' (U unit dir, DONE), 'eval_dirs', 'eval_keys'
    (table order), 'profile', 'eval_set'} -> writes unit.json, selection.json (copied), val_outputs.npz
    (same keys as head_unit, clean only), scoring.json (source, checkpoint sha256)."""
    import shutil

    from pamwsl.bags import build_bags
    from pamwsl.birdnet import EmbeddingStore
    from pamwsl.model import load_model
    from pamwsl.provenance import code_hash, read_json, sha256_file, utc_now, write_json
    from pamwsl.species import get_species_set
    from pamwsl.units import UnitDir, job_id

    import torch

    torch.set_num_threads(1)         # as in head_unit (the stored U outputs were computed single-threaded)
    spec, src = task["spec"], Path(task["source_dir"])
    if spec.get("native"):
        from devu_native import use_native_validation

        use_native_validation()
    unit = UnitDir(Path(spec["unit_dir"]))
    if head_done(spec):
        return {"label": spec["label"], "status": "skipped"}
    if not (src / "DONE").exists():
        raise RuntimeError(f"source head {src} is not DONE")
    sspec = read_json(src / "unit.json")
    same = ("arm", "loss", "seed", "train_cfg", "dim", "fnjv_dirs", "plant_dirs", "planted_species", "checkpoints",
            "species_set", "native")
    diff = [k for k in same if sspec.get(k) != spec.get(k)]
    if diff:
        raise RuntimeError(f"source head {src} differs from the scoring spec in {diff}")
    t0 = time.perf_counter()
    tmp = unit.begin()
    write_json(tmp / "unit.json", spec)
    shutil.copy2(src / "selection.json", tmp / "selection.json")
    sset = get_species_set(spec["species_set"])
    species = list(sset.species)
    table = pd.DataFrame({"key": task["eval_keys"], "label_code": task["eval_labels"],
                          "strong_events": task["eval_events"], "source": "ANURASET"})
    bags = build_bags(table, {"ANURASET": EmbeddingStore([Path(d) for d in task["eval_dirs"]], "eval")}, species,
                      dim=int(spec["dim"]))
    pooling = spec["train_cfg"].get("pooling", "lin")
    out: Dict[str, np.ndarray] = {"keys": np.array([b.key for b in bags]),
                                  "n_inst": np.array([b.n_instances for b in bags], dtype=np.int64)}
    shas = {}
    for ck in spec["checkpoints"]:
        p = src / f"{ck}.pt"
        shas[ck] = sha256_file(p)
        model = load_model(p, int(spec["dim"]), len(species), pooling)
        out[f"{ck}__clean__bag"], out[f"{ck}__clean__inst"] = _outputs(model, bags)
    np.savez_compressed(tmp / "val_outputs.npz", **out)
    write_json(tmp / "scoring.json", {"source_dir": str(src), "checkpoint_sha256": shas, "eval_set": task["eval_set"],
                                      "eval_dirs": task["eval_dirs"], "n_eval": len(bags), "job_id": job_id(),
                                      "code_hash": code_hash()[0], "finished_utc": utc_now(),
                                      "seconds": time.perf_counter() - t0})
    write_json(tmp / "provenance.json", {"unit": spec["label"], "fingerprint": head_fingerprint(spec),
                                         "scored_from": str(src)})
    unit.commit(tmp)
    return {"label": spec["label"], "status": "scored", "seconds": time.perf_counter() - t0}


# --------------------------------------------------------------------------------------
# Threshold-free metrics with bootstrap arrays
# --------------------------------------------------------------------------------------

def ap(y: np.ndarray, s: np.ndarray) -> float:
    """Average precision, tie-aware (= sklearn average_precision_score; same as ref_gate/matched_metrics.ap):
    precision is taken at the end of each block of tied scores, so the result does not depend on row order.
    ranking tied scores by row order would depend on the file order."""
    y = np.asarray(y, dtype=bool)
    n = int(y.sum())
    if n == 0:
        return float("nan")
    s = np.asarray(s, dtype=np.float64)
    o = np.argsort(-s, kind="stable")
    ss = s[o]
    tp = np.cumsum(y[o])
    last = np.r_[np.flatnonzero(ss[1:] != ss[:-1]), len(ss) - 1]
    tpl = tp[last].astype(np.float64)
    return float(np.sum(np.diff(np.r_[0.0, tpl]) * (tpl / (last + 1))) / n)


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    from scipy.stats import rankdata

    n1 = int(y.sum())
    n0 = int(y.size - n1)
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def per_species(fn, Y: np.ndarray, S: np.ndarray) -> np.ndarray:
    return np.array([fn(Y[:, k], S[:, k]) for k in range(Y.shape[1])], dtype=np.float64)


def eval_unit(task: Dict[str, Any]) -> Dict[str, Any]:
    """{'unit_npz', 'truth', 'boot_idx', 'out_path', 'checkpoints'} -> writes per-species AP (bag, segment)
    and AUROC (bag) with their bootstrap arrays [B, K] (resampled validation recordings)."""
    out_path = Path(task["out_path"])
    if out_path.exists():
        return {"out_path": str(out_path), "status": "exists"}
    t0 = time.perf_counter()
    z = np.load(task["unit_npz"])
    truth = np.load(task["truth"])
    idx = np.load(task["boot_idx"])
    if list(z["keys"]) != list(truth["keys"]) or not np.array_equal(z["n_inst"], truth["n_inst"]):
        raise RuntimeError(f"{task['unit_npz']}: validation keys / window counts differ from the truth file")
    Yb, Ys, n_inst = truth["Y_bag"].astype(bool), truth["Y_seg"].astype(bool), truth["n_inst"]
    off = np.concatenate([[0], np.cumsum(n_inst)])
    seg_of = [np.arange(off[i], off[i + 1]) for i in range(len(n_inst))]
    K = Yb.shape[1]
    res: Dict[str, np.ndarray] = {}
    for ck in task["checkpoints"]:
        Sb, Si = z[f"{ck}__clean__bag"], z[f"{ck}__clean__inst"]
        res[f"{ck}__ap_bag"] = per_species(ap, Yb, Sb)
        res[f"{ck}__auc_bag"] = per_species(auroc, Yb, Sb)
        res[f"{ck}__ap_seg"] = per_species(ap, Ys, Si)
        B = idx.shape[0]
        b_ap, b_auc, b_seg = (np.full((B, K), np.nan, dtype=np.float32) for _ in range(3))
        for b in range(B):
            ix = idx[b]
            b_ap[b] = per_species(ap, Yb[ix], Sb[ix])
            b_auc[b] = per_species(auroc, Yb[ix], Sb[ix])
            six = np.concatenate([seg_of[i] for i in ix])
            b_seg[b] = per_species(ap, Ys[six], Si[six])
        res[f"{ck}__boot_ap_bag"], res[f"{ck}__boot_auc_bag"], res[f"{ck}__boot_ap_seg"] = b_ap, b_auc, b_seg
    tmp = out_path.with_name(out_path.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **res)
    tmp.replace(out_path)
    return {"out_path": str(out_path), "status": "done", "seconds": time.perf_counter() - t0}


# --------------------------------------------------------------------------------------
# Linear probes
# --------------------------------------------------------------------------------------

def sample_rows(n_rows: int, key: str, seed: int, max_rows: int) -> np.ndarray:
    """The same window indices for every version of a recording with the same row count."""
    if n_rows <= max_rows:
        return np.arange(n_rows)
    rng = np.random.default_rng([int(seed), zlib.crc32(str(key).encode("utf-8"))])
    return np.sort(rng.choice(n_rows, size=max_rows, replace=False))


def probe_task(task: Dict[str, Any]) -> Dict[str, Any]:
    """Logistic-regression probe, GroupKFold by recording.
    task: {'name', 'items': [{'dirs': [...], 'keys': [...], 'label': 0 | 1}], 'max_windows', 'folds',
           'seed', 'C'} -> AUROC and balanced accuracy (mean and sd over folds)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from pamwsl.birdnet import EmbeddingStore

    t0 = time.perf_counter()
    X, y, g = [], [], []
    for item in task["items"]:
        store = EmbeddingStore([Path(d) for d in item["dirs"]], task["name"])
        for key in item["keys"]:
            e, _, _ = store.load(key)
            rows = sample_rows(e.shape[0], key, int(task["seed"]), int(task["max_windows"]))
            X.append(np.asarray(e[rows], dtype=np.float32))
            y.append(np.full(len(rows), int(item["label"]), dtype=np.int64))
            g.extend([key] * len(rows))
    X, y, g = np.concatenate(X), np.concatenate(y), np.asarray(g)
    aucs, bas = [], []
    for tr, te in GroupKFold(n_splits=int(task["folds"])).split(X, y, g):
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            continue
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=float(task["C"]), max_iter=2000))
        clf.fit(X[tr], y[tr])
        score = clf.decision_function(X[te])
        aucs.append(roc_auc_score(y[te], score))
        bas.append(balanced_accuracy_score(y[te], (score > 0).astype(int)))
    return {"probe": task["name"], "n_windows": int(len(y)), "n_recordings": int(len(set(g))),
            "n_pos_windows": int(y.sum()), "folds_used": len(aucs),
            "auroc_mean": float(np.mean(aucs)) if aucs else float("nan"),
            "auroc_sd": float(np.std(aucs)) if aucs else float("nan"),
            "bal_acc_mean": float(np.mean(bas)) if bas else float("nan"),
            "bal_acc_sd": float(np.std(bas)) if bas else float("nan"),
            "seconds": time.perf_counter() - t0}
