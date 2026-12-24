"""Worker-side functions (process-pool entry points).

  head_unit   one linear MIL classifier, trained exactly as dev_used/devu_work.head_unit does, on a subset of the FNJV
              files (heads_rev.py: classifiers that omit one recordist fold)
  score_bag   bag logits of every loaded classifier on one bag
"""

from __future__ import annotations

import json
import time
import traceback
from pathlib import Path
from typing import Any, Dict

import numpy as np


# --------------------------------------------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------------------------------------------

def _outputs(model, bags):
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
    """spec keys: unit_dir, label, profile, species_set, family, arm, loss, seed, train_cfg, dim, model
    ({'kind': 'linear'}), parts [{'tag', 'dirs', 'override_dirs', 'override_keys'}] (one part), mode ('union'),
    mix_seed (None), train_keys (None = all FNJV files), val_dirs, inj_dirs {name: [dirs]}, checkpoints, native."""
    import torch

    import devu_work as work
    import rev_lib as L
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
    if work.head_done(spec):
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
        train, val, test_keys = work.load_tables(paths, sset, check_audio=False)
        arep_keys = L.heldout_guard_keys(test_keys)          # held-out key list of audit.splits (load_arep_table refuses test-run data)
        L.assert_disjoint(val["key"], arep_keys, "A-dev table vs A-rep")
        L.assert_disjoint(train["key"], arep_keys, "FNJV table vs A-rep")
        all_dirs = list(spec["val_dirs"]) + [d for p in spec["parts"] for d in p["dirs"] + (p.get("override_dirs") or [])]
        all_dirs += [d for ds in (spec.get("inj_dirs") or {}).values() for d in ds]
        L.assert_no_arep_dir(all_dirs)
        if spec.get("train_keys") is not None:
            keep = set(map(str, spec["train_keys"]))
            train = train[train["key"].astype(str).isin(keep)].reset_index(drop=True)
            if len(train) != len(keep):
                raise RuntimeError(f"train_keys: {len(keep)} requested, {len(train)} found in the FNJV table")
        work.assert_not_test(val["key"], test_keys)
        work.assert_not_test(train["key"], test_keys)
        dim = int(spec["dim"])
        stores = {"ANURASET": EmbeddingStore([Path(d) for d in spec["val_dirs"]], "val")}
        for p in spec["parts"]:
            stores[f"FNJV_{p['tag']}"] = EmbeddingStore([Path(d) for d in p["dirs"]], f"fnjv:{p['tag']}")
            if p.get("override_keys"):
                stores[f"FNJV_{p['tag']}_OVR"] = EmbeddingStore([Path(d) for d in p["override_dirs"]],
                                                                f"override:{p['tag']}")
        tables = L.part_tables(train, spec["parts"])
        part_bags = [build_bags(t, stores, species, dim=dim) for t in tables]
        val_bags = build_bags(val, stores, species, dim=dim)
        import pandas as pd

        pd.concat(tables)[["key", "label_code", "source"]].to_csv(tmp / "train_order.csv", index=False)

        if spec["mode"] != "union" or spec["model"]["kind"] != "linear":
            raise ValueError(f"mode {spec['mode']}, model {spec['model']}: only 'union' and the linear model")
        train_bags = [b for bags in part_bags for b in bags]
        log(f"bags: train={len(train_bags)} (parts {[len(b) for b in part_bags]}, mode {spec['mode']}) "
            f"val={len(val_bags)} model={spec['model']}")

        cfg = TrainConfig.from_dict(spec["train_cfg"])
        result = train_model(train_bags, val_bags, species, spec["loss"], cfg, Seeds.same(int(spec["seed"])), tmp,
                             log=log)
        write_json(tmp / "history.json", result.history)
        write_json(tmp / "selection.json", {
            "rule": "best_micro (validation bag micro-F1, strict >, earliest epoch on ties); last = final epoch",
            "best_micro_epoch": result.best_micro_epoch, "best_micro_val": result.best_micro_val,
            "stop_epoch": result.stop_epoch, "early_stopped": result.early_stopped})

        inj_bags = {name: build_bags(val, {"ANURASET": EmbeddingStore([Path(d) for d in dirs], name)}, species, dim=dim)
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
        prov = {"unit": spec["label"], "job_id": job_id(), "finished_utc": utc_now(),
                "code_hash": code_hash()[0], "fingerprint": work.head_fingerprint(spec),
                "seconds": time.perf_counter() - t0,
                "stores": {k: [str(d) for d in s.dirs] for k, s in stores.items()}}
        write_json(tmp / "provenance.json", prov)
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


# --------------------------------------------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------------------------------------------

_SCORER: Dict[str, Any] = {}


def init_score_worker(heads_json: str, dim: int, n_classes: int) -> None:
    """Load every scored (linear) head once per worker, stacked."""
    import rev_lib as L

    heads = json.loads(Path(heads_json).read_text(encoding="utf-8"))
    if any(h["model"]["kind"] != "linear" for h in heads):
        raise ValueError(f"{heads_json}: linear heads only")
    arr = [L.head_arrays(h["path"]) for h in heads]
    for h, a in zip(heads, arr):
        if a["W"].shape != (n_classes, dim):
            raise ValueError(f"head {h['path']}: weight shape {a['W'].shape}")
    _SCORER.clear()
    _SCORER.update(H=len(heads), C=int(n_classes), dim=int(dim), Wall=np.concatenate([a["W"] for a in arr], 0),
                   ball=np.concatenate([a["b"] for a in arr], 0))


def score_bag(E: np.ndarray) -> np.ndarray:
    """[H, C] bag logits of the loaded heads."""
    import rev_lib as L

    s = _SCORER
    return L.linear_bag_logits(E, s["Wall"], s["ball"], s["H"], s["C"])
