#!/usr/bin/env python
"""Masking and removal with classifiers that did or did not train on the donor.

Same 500 modified held-out inputs, 500 masks per input, frozen encoders and read-out as masking.py; no training. Every
version of an input is embedded once and scored with 220 stored classifiers (BCE, best_micro, ten seeds):
  base   20: unfiltered and band-matched, trained on all archive files (compared with the scores stored by masking.py)
  fold   100: two arms x five recordist folds, each trained without one fold (heads_rev.py)
  count  100: the same with equal numbers of training files per species (heads_rev.py, config_heads_expmatch.yaml)
Scores: K2 = no clipping, pooling offset 1e-8; K4 = no clipping, no offset; K1 (main analysis) = K2 clipped at 1e-6.

Stages: HEADS (weights and training lists of the classifiers) / EMB (one file per input, resumable; --shard -1 =
SLURM_ARRAY_TASK_ID). masking_folds_analyze.py computes the table."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "common")]
import locations as L  # noqa: E402
import masking as T  # noqa: E402
import tp_common as X  # noqa: E402
from masking_noclip import FLOOR  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

O = X.OUT / "masking_folds"
ARMS, FOLDS, SEEDS = ("full", "bm10"), range(5), range(10)
ROOT = {"fold": X.RUNS / "dev_rev", "count": L.EXPMATCH / "dev_rev"}
TOL = 0.02                                                  # largest accepted difference to the stored scores


def base_rows(enc: str):
    """Rows of masking.py's classifier stack that hold the 20 base classifiers (15 outputs each)."""
    meta = json.loads((T.FX / enc / "heads.json").read_text())
    ix = {(h["arm"], h["loss"], h["ck"], int(h["seed"])): i for i, h in enumerate(meta)}
    return np.concatenate([np.arange(15) + 15 * ix[arm, "bce", "best_micro", s] for arm in ARMS for s in SEEDS])


def heads(enc: str) -> int:
    import torch

    z, rows = np.load(T.FX / enc / "heads.npz"), base_rows(enc)
    W, b = [z["W"][rows]], [z["b"][rows]]
    meta = [{"set": "base", "arm": arm, "fold": -1, "seed": s} for arm in ARMS for s in SEEDS]
    lists = {}
    for name, root in ROOT.items():
        for arm in ARMS:
            for f in FOLDS:
                for s in SEEDS:
                    d = root / enc / "heads" / f"fold_{arm}_f{f}__bce__s{s}"
                    q = torch.load(d / "best_micro.pt", map_location="cpu", weights_only=True)
                    W.append(q["linear.weight"].numpy().astype(np.float64))
                    b.append(q["linear.bias"].numpy().astype(np.float64))
                    assert W[-1].shape[0] == 15 and np.isfinite(W[-1]).all() and np.isfinite(b[-1]).all(), d
                    meta.append({"set": name, "arm": arm, "fold": f, "seed": s})
                    keys = sorted(pd.read_csv(d / "train_order.csv", dtype=str, keep_default_na=False)["key"])
                    assert lists.setdefault(f"{name}|{f}", keys) == keys, f"{d}: training list differs between classifiers"
    assert len(meta) == 220
    X.write_json(O / enc / "heads.json", meta)
    X.write_json(O / enc / "training_lists.json", lists)
    X.atomic_npz(O / enc / "heads.npz", W=np.concatenate(W), b=np.concatenate(b))
    print(enc, "classifiers", len(meta), "training files", {k: len(v) for k, v in lists.items()})
    return 0


def unit(t):
    """One modified input: the intact input, the input without band H, the clean recording, then the masks."""
    t0 = time.perf_counter()
    enc, key, r = t["model"], t["key"], int(t["round"])
    p = Path(t["out"]) / f"{key}__r{r}.npz"
    if p.exists():
        return "skip"
    hz = np.load(t["heads"])
    W, b = hz["W"], hz["b"]
    mk, mc, _ = T.unit_signals(key, r, X.SR[enc], t["edges"], t["donor"])
    M = np.asarray(t["M"], np.uint8)
    K, rows, n0 = M.shape[1], np.asarray(t["rows"]), len(t["rows"])
    hoff = np.ones(K)
    hoff[t["H"]] = 0.0
    sd = Path(t["stored"]) / f"{key}__r{r}"
    ref = np.load(sd / "ref.npz")
    stored = np.concatenate([[ref[f"{n}_bag"][rows] for n in ("tp", "hoff", "clean")]]
                            + [np.load(sd / f"chunk_{c:02d}.npz")["bag"][:, rows] for c in range(5)])
    waves = [lambda: mk.apply(np.ones(K)), lambda: mk.apply(hoff), lambda: mc.apply(np.ones(K))]
    waves += [lambda m=m: mk.apply(m) for m in M]
    K2, K4, worst = [], [], 0.0
    for j, wave in enumerate(waves):
        e, _, _ = X.embed(wave(), enc, key)
        k2, k4 = X.bag24(e, W, b)
        assert np.isfinite(k2).all() and np.isfinite(k4).all()
        worst = max(worst, float(np.abs(np.clip(k2[:n0], FLOOR, -FLOOR) - stored[j]).max()))
        if j >= 7 and worst > TOL:
            raise RuntimeError(f"differs from the stored scores by {worst:.3g}")
        K2.append(k2.astype(np.float32))
        K4.append(k4.astype(np.float32))
    X.atomic_npz(p, K2=np.stack(K2), K4=np.stack(K4), stored_max_abs_diff=worst)
    return f"{key}__r{r} {time.perf_counter() - t0:.0f}s, difference to the stored scores {worst:.2e}"


def emb(a) -> int:
    from pamwsl.birdnet import init_extract_worker
    from pamwsl.units import run_pool

    T.SET, T.OUTA = "heldout", X.OUT / "masking_heldout"
    X.heldout_access()
    pre, Ms, _ = T.fx_pre(a.model)
    keys, out = pre["keys"], O / a.model / "scores"
    row = {k: i for i, k in enumerate(keys)}
    don = X.donors("heldout", T.ROUNDS)
    drow = {(str(d["key"]), int(d["round"])): d for d in don[don["key"].isin(keys)].to_dict("records")}
    todo = [u for u in T.units(keys, a.shard, a.nshards) if not (out / f"{u[0]}__r{u[1]}.npz").exists()]
    todo = todo[:a.limit] if a.limit else todo
    tasks = [{"model": a.model, "key": k, "round": r, "out": str(out), "stored": str(T.OUTA / a.model / "units"),
              "heads": str(O / a.model / "heads.npz"), "rows": base_rows(a.model).tolist(), "donor": drow[(k, r)],
              "M": Ms[row[k]].tolist(), "edges": pre["edges_hz"], "H": pre["groups"]["H"]} for k, r in todo]
    lg = O / a.model / "logs" / f"emb_{a.shard}.log"
    X.log(lg, f"{a.model} shard {a.shard}/{a.nshards}: {len(tasks)} inputs, {a.workers} workers; {X.gpu_record()['gpus']}")
    outs = run_pool(unit, tasks, workers=a.workers, initializer=init_extract_worker, initargs=X.init_args(a.model),
                    log=lambda m: X.log(lg, m))
    for o in outs:
        X.log(lg, str(o.result) if o.ok else f"FAILED {tasks[o.index]['key']} r{tasks[o.index]['round']}: {o.error}")
    bad = sum(not o.ok for o in outs)
    X.log(lg, f"done, failed {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["HEADS", "EMB"])
    ap.add_argument("--model", required=True, choices=list(T.FROZEN))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    a.shard = int(os.environ["SLURM_ARRAY_TASK_ID"]) if a.shard < 0 else a.shard
    sys.exit(heads(a.model) if a.stage == "HEADS" else emb(a))
