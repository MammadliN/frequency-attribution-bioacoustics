#!/usr/bin/env python
"""Exact Shapley values of five frequency bands on the 500 modified held-out inputs of masking.py.

Same inputs, encoders, heads / checkpoints and read-outs as masking.py; instead of 500 random masks every one of the
32 coalitions of five bands (0-2, 2-4, 4-7, 7-10 kHz, H) is scored once. The bands are unions of the 32 FreqRISE bands
and go through the same filter bank, so coalition 31 is the intact input and coalition 15 the input without H: both are
compared with the stored scores. No training, no new donors, no new masks.
Stages: EMB (frozen encoders) / FN (fine-tuned Perch). One file per input (and checkpoint); resumable.
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "common")]
import tp_common as X
import masking as T
import numpy as np

GROUPS = [list(range(0, 4)), list(range(4, 8)), list(range(8, 14)), list(range(14, 20)), list(range(20, 32))]
MASKS = np.zeros((32, 32))
for _c in range(32):
    for _g in range(5):
        if _c >> _g & 1:
            MASKS[_c, GROUPS[_g]] = 1.0
OUT = X.OUT / "band_combinations"
TOL = 0.05


def check(name, got, ref, lg):
    d = float(np.abs(np.asarray(got, np.float64) - np.asarray(ref, np.float64)).max())
    if not d <= TOL:
        X.log(lg, f"PARITY FAILED {name}: {d:.4g}")
        raise RuntimeError(f"parity {name} {d:.4g}")
    return d


def frozen_unit(task):
    import freq_xai_lib as F
    from tp_common import bag24
    t0 = time.perf_counter()
    enc, key, r = task["model"], task["key"], int(task["round"])
    p = Path(task["out"]) / f"{key}__r{r}.npz"
    if p.exists():
        return "skip"
    hz = np.load(task["heads"]); rows = np.asarray(task["rows"])
    W, b = hz["W"][rows].astype(np.float64), hz["b"][rows].astype(np.float64)
    mk, _, _ = T.unit_signals(key, r, X.SR[enc], task["edges"], task["donor"])
    ref = np.load(Path(task["stored"]) / f"{key}__r{r}" / "ref.npz"); w = int(ref["widx"])
    bag, win, k2 = [], [], []
    lg = Path(task["out"]).parent / "parity.log"
    d = {}
    for c in [31, 15] + [c for c in range(32) if c not in (31, 15)]:
        e, _, _ = X.embed(mk.apply(MASKS[c]), enc, key)
        z = (c, F.heads_bag_logits(e, W, b), F.heads_bag_logits(e[w:w + 1], W, b), bag24(e, W, b)[0])
        if not all(np.isfinite(v).all() for v in z[1:]):
            raise RuntimeError(f"non-finite score, coalition {c}")
        if c in (31, 15):
            d[c] = check(f"{key} r{r} coalition {c}", z[1], ref["tp_bag" if c == 31 else "hoff_bag"][rows], lg)
        bag.append(z)
    bag.sort(key=lambda q: q[0])
    X.atomic_npz(p, bag=np.stack([q[1] for q in bag]).astype(np.float32), win=np.stack([q[2] for q in bag]).astype(np.float32),
                 k2=np.stack([q[3] for q in bag]).astype(np.float32), parity=np.array([d[31], d[15]]))
    return f"{key}__r{r} {time.perf_counter() - t0:.0f}s parity {d[31]:.1e} {d[15]:.1e}"


def common(a):
    T.SET = "heldout"; T.OUTA = X.OUT / "masking_heldout"; X.heldout_access()
    pre, _, _ = T.fx_pre(a.model)
    assert pre["groups"]["H"] == GROUPS[4] and pre["edges_hz"][4] == 2000 and pre["edges_hz"][8] == 4000 \
        and pre["edges_hz"][14] == 7000 and pre["edges_hz"][20] == 10000
    keys = pre["keys"]
    don = X.donors("heldout", T.ROUNDS); don = don[don["key"].isin(keys)]
    drow = {(str(d["key"]), int(d["round"])): d for d in don.to_dict("records")}
    us = T.units(keys, a.shard, a.nshards)
    return pre, drow, us[:a.limit] if a.limit else us


def emb(a):
    pre, drow, us = common(a)
    meta = json.loads((T.FX / a.model / "heads.json").read_text())
    j = {arm: [i for i, h in enumerate(meta) if (h["arm"], h["loss"], h["ck"]) == (arm, "bce", "best_micro")] for arm in ("full", "bm10")}
    assert len(j["full"]) == len(j["bm10"]) == 10
    rows = np.concatenate([np.arange(15) + 15 * i for i in j["full"] + j["bm10"]]).tolist()
    out = OUT / a.model / "units"
    todo = [u for u in us if not (out / f"{u[0]}__r{u[1]}.npz").exists()]
    tasks = [{"model": a.model, "key": k, "round": r, "out": str(out), "stored": str(T.OUTA / a.model / "units"),
              "heads": str(T.FX / a.model / "heads.npz"), "rows": rows, "donor": drow[(k, r)], "edges": pre["edges_hz"]} for k, r in todo]
    lg = OUT / a.model / f"emb_{a.shard}.log"
    X.log(lg, f"EMB {a.model} shard {a.shard}/{a.nshards}: {len(tasks)} inputs, {a.workers} workers; {X.gpu_record()['gpus']}")
    if a.workers <= 1:
        X.init_encoder(a.model)
        for t in tasks:
            X.log(lg, str(frozen_unit(t)))
        bad = 0
    else:
        from pamwsl.birdnet import init_extract_worker
        from pamwsl.units import run_pool
        outs = run_pool(frozen_unit, tasks, workers=a.workers, initializer=init_extract_worker, initargs=X.init_args(a.model),
                        log=lambda m: X.log(lg, m))
        bad = [o for o in outs if not o.ok]
        for o in bad:
            X.log(lg, f"FAILED {tasks[o.index]['key']}: {o.error}")
        bad = len(bad)
    X.log(lg, f"done, failed {bad}")
    return 1 if bad else 0


def fn(a):
    import freq_xai_lib as F
    import ft_common
    from pamwsl.windows import make_grid
    spec, ft_root = T.fn_spec(a.model)
    pre, drow, us = common(a)
    sp = X.anura15(); out = OUT / a.model / "fn"; lg = OUT / a.model / f"fn_{a.shard}.log"
    ck = [(arm, sd) for arm in ("full", "bm10") for sd in spec["seeds"]]
    done = lambda u, lab: (out / lab / f"{u[0]}__r{u[1]}.npz").exists()
    us = [u for u in us if not all(done(u, f"{m}__s{s}") for m, s in ck)]
    X.log(lg, f"FN {a.model} shard {a.shard}/{a.nshards}: {len(us)} inputs x {len(ck)} checkpoints; {X.gpu_record()['gpus']}")
    t0 = time.perf_counter(); R, grid = [], None
    for k, r in us:
        mk, _, _ = T.unit_signals(k, r, 32000, pre["edges_hz"], drow[(k, r)])
        if grid is None or grid[0] != mk.n:
            grid = (mk.n, F.ScoreFnModel(lambda z: z, 32000, spec, sp, make_grid=make_grid).grid(mk.n))
        s_, e_ = grid[1][F.window_index(k, len(grid[1]))]
        R.append(np.stack([mk.apply(m, slice(s_, e_)) for m in MASKS]).astype(np.float32))
    X.log(lg, f"  inputs prepared ({time.perf_counter() - t0:.0f}s)")
    for arm, sd in ck:
        lab = f"{arm}__s{sd}"
        need = [i for i, u in enumerate(us) if not done(u, lab)]
        if not need:
            continue
        h = ft_common.load_handle(str(Path(str(spec["ckpt"]).format(ft_root=ft_root, arm=arm, seed=sd))))
        m = F.ScoreFnModel(h["score_fn"], int(h["sr"]), spec, sp, make_grid=make_grid, fn_species=h.get("species"))
        Z = m._call(np.concatenate([R[i] for i in need])).reshape(len(need), 32, 15)
        assert np.isfinite(Z).all()
        worst = 0.0
        for i, z in zip(need, Z):
            k, r = us[i]; q = np.load(T.OUTA / a.model / "fn" / lab / f"{k}__r{r}.npz")
            d = [check(f"{lab} {k} r{r} coalition {c}", z[c], q[nm], lg) for c, nm in ((31, "tp"), (15, "hoff"))]
            worst = max(worst, *d)
            X.atomic_npz(out / lab / f"{k}__r{r}.npz", z=z.astype(np.float32), parity=np.array(d))
        del m, h
        X.log(lg, f"  {lab}: {len(need)} inputs, parity max {worst:.1e} ({time.perf_counter() - t0:.0f}s)")
    X.log(lg, "done")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--workers", type=int, default=1); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.shard < 0:
        a.shard = int(os.environ["SLURM_ARRAY_TASK_ID"])
    sys.exit(fn(a) if a.model in T.FT else emb(a))
