#!/usr/bin/env python
"""Compact copy of the stored masked scores of the 500 held-out inputs: seed means per arm. usage: context_export.py <model>"""
import json, sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "common")]
import numpy as np, tp_common as X, masking as T
from concurrent.futures import ThreadPoolExecutor
mod = sys.argv[1]; base = "birdnet" if mod == "birdnet_noclip" else mod
T.SET = "heldout"; T.OUTA = X.OUT / "masking_heldout"; O = X.OUT / "context_size"
pre, Ms, _ = T.fx_pre(base); keys = pre["keys"]; us = [(k, r) for k in keys for r in T.ROUNDS]
spec = None if base in T.FROZEN else T.fn_spec(base)[0]
if spec is None:
    meta = json.loads((T.FX / base / "heads.json").read_text())
    J = [[i for i, h in enumerate(meta) if (h["arm"], h["loss"], h["ck"]) == (a, "bce", "best_micro")] for a in ("full", "bm10")]


def one(u):
    n = f"{u[0]}__r{u[1]}"
    if mod == "birdnet_noclip":
        z = np.load(X.OUT / "masking_noclip/heldout/units" / f"{n}.npz"); f = lambda v: v.reshape(-1, 2, 10, 15).astype(float).mean(2)
        return f(z["Z2"]), f(z["tp_K2"][None])[0], f(z["hoff_K2"][None])[0]
    if spec is None:
        d = T.OUTA / mod / "units" / n; z = np.load(d / "ref.npz")
        f = lambda v: np.stack([v.reshape(-1, len(meta), 15)[:, j].astype(float).mean(1) for j in J], 1)
        return np.concatenate([f(np.load(d / f"chunk_{c:02d}.npz")["bag"]) for c in range(5)]), f(z["tp_bag"][None])[0], f(z["hoff_bag"][None])[0]
    q = [[np.load(T.OUTA / mod / "fn" / f"{a}__s{s}" / f"{n}.npz") for s in spec["seeds"]] for a in ("full", "bm10")]
    f = lambda nm: np.stack([np.mean([z[nm].astype(float) for z in g], 0) for g in q], -2)
    return f("z"), f("tp"), f("hoff")


with ThreadPoolExecutor(8) as ex:
    R = list(ex.map(one, us))
X.atomic_npz(O / f"Z_{mod}.npz", Z=np.stack([r[0] for r in R]).astype(np.float32), tp=np.stack([r[1] for r in R]), hoff=np.stack([r[2] for r in R]), M=np.asarray(Ms, np.uint8), keys=np.array(keys))
print(mod, np.stack([r[0] for r in R]).shape)
