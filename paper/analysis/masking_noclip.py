#!/usr/bin/env python
"""Unclipped-score sensitivity of the BirdNET masking-versus-removal comparison.

Same modified inputs, same 500 masks per input, same frozen encoder and the same 20 stored heads (unfiltered and
band-matched, BCE, best_micro) as masking.py. Only the pooled score is read out twice more:
  K2  no clipping, pooling offset 1e-8      K4  no clipping, no offset
K1 (stored analysis: clip 1e-6, offset 1e-8) is recomputed as clip(K2) and compared with the stored scores.
One file per input, resumable (CPU pool; --shard -1 = SLURM_ARRAY_TASK_ID); masking_noclip_analyze.py compares the rules.
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "common")]
import tp_common as X
from tp_common import bag24
import masking as T
import numpy as np

FLOOR = float(np.log(1e-6 / (1 - 1e-6)))
MODEL = "birdnet"


def unit(task):
    t0 = time.perf_counter()
    enc, key, r = task["model"], task["key"], int(task["round"])
    p = Path(task["out"]) / f"{key}__r{r}.npz"
    if p.exists():
        return "skip"
    hz = np.load(task["heads"])
    rows = np.asarray(task["rows"])
    W, b = hz["W"][rows].astype(np.float64), hz["b"][rows].astype(np.float64)
    mk, mc, _ = T.unit_signals(key, r, X.SR[enc], task["edges"], task["donor"])
    M = np.asarray(task["M"], np.uint8)
    K = M.shape[1]
    hoff = np.ones(K); hoff[task["H"]] = 0.0
    stored = Path(task["stored"]) / f"{key}__r{r}"
    out, worst = {}, 0.0
    ref = np.load(stored / "ref.npz")
    for nm, w in (("tp", mk.apply(np.ones(K))), ("hoff", mk.apply(hoff)), ("clean", mc.apply(np.ones(K)))):
        e, _, _ = X.embed(w, enc, key)
        k2, k4 = bag24(e, W, b)
        out[f"{nm}_K2"], out[f"{nm}_K4"] = k2.astype(np.float32), k4.astype(np.float32)
        worst = max(worst, float(np.abs(np.clip(k2, FLOOR, -FLOOR) - ref[f"{nm}_bag"][rows]).max()))
    Z2 = np.empty((len(M), len(rows)), np.float32); Z4 = np.empty_like(Z2)
    st = np.concatenate([np.load(stored / f"chunk_{c:02d}.npz")["bag"][:, rows] for c in range(5)])
    for j, m in enumerate(M):
        e, _, _ = X.embed(mk.apply(m), enc, key)
        k2, k4 = bag24(e, W, b)
        Z2[j], Z4[j] = k2, k4
        worst = max(worst, float(np.abs(np.clip(k2, FLOOR, -FLOOR) - st[j]).max()))
        if j == 4:
            X.log(Path(task["out"]).parent / "early.log", f"{key}__r{r} first 8 scores: K1 max abs diff {worst:.2e}")
            if worst > 0.02:
                raise RuntimeError(f"K1 differs from the stored scores by {worst:.3g}")
    X.atomic_npz(p, Z2=Z2, Z4=Z4, k1_max_abs_diff=worst, **out)
    return f"{key}__r{r} {time.perf_counter() - t0:.0f}s k1diff {worst:.2e}"


def setup(a):
    T.SET = a.set
    T.OUTA = X.OUT / ("masking_heldout" if a.set == "heldout" else "masking")
    if a.set == "heldout":
        X.heldout_access()
    pre, Ms, pair = T.fx_pre(MODEL)
    meta = json.loads((T.FX / MODEL / "heads.json").read_text())
    j = {arm: [i for i, h in enumerate(meta) if (h["arm"], h["loss"], h["ck"]) == (arm, "bce", "best_micro")]
         for arm in ("full", "bm10")}
    assert len(j["full"]) == len(j["bm10"]) == 10
    heads = j["full"] + j["bm10"]
    rows = np.concatenate([np.arange(15) + 15 * i for i in heads])
    out = X.OUT / "masking_noclip" / a.set / "units"
    return pre, Ms, rows, out


def emb(a):
    from pamwsl.birdnet import init_extract_worker
    from pamwsl.units import run_pool
    pre, Ms, rows, out = setup(a)
    keys = pre["keys"]; row = {k: i for i, k in enumerate(keys)}
    don = X.donors(a.set, T.ROUNDS); don = don[don["key"].isin(keys)]
    drow = {(str(d["key"]), int(d["round"])): d for d in don.to_dict("records")}
    todo = [u for u in T.units(keys, a.shard, a.nshards) if not (out / f"{u[0]}__r{u[1]}.npz").exists()]
    if a.limit:
        todo = todo[:a.limit]
    tasks = [{"model": MODEL, "key": k, "round": r, "out": str(out), "stored": str(T.OUTA / MODEL / "units"),
              "heads": str(T.FX / MODEL / "heads.npz"), "rows": rows.tolist(), "donor": drow[(k, r)],
              "M": Ms[row[k]].tolist(), "edges": pre["edges_hz"], "H": pre["groups"]["H"]} for k, r in todo]
    lg = X.OUT / "masking_noclip" / a.set / f"emb_{a.shard}.log"
    X.log(lg, f"{a.set} shard {a.shard}/{a.nshards}: {len(tasks)} inputs, {a.workers} workers")
    outs = run_pool(unit, tasks, workers=a.workers, initializer=init_extract_worker, initargs=X.init_args(MODEL),
                    log=lambda m: X.log(lg, m))
    bad = [o for o in outs if not o.ok]
    for o in outs:
        X.log(lg, str(getattr(o, "value", getattr(o, "result", ""))) if o.ok else f"FAILED {tasks[o.index]['key']}: {o.error}")
    X.log(lg, f"done, failed {len(bad)}")
    return 1 if bad else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["adev", "heldout"], required=True)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--workers", type=int, default=1); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    a.shard = int(os.environ["SLURM_ARRAY_TASK_ID"]) if a.shard < 0 else a.shard
    sys.exit(emb(a))
