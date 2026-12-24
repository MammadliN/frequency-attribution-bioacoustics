#!/usr/bin/env python
"""How the contribution of band H depends on the replacement and on the neighbouring bands (100 clean development
recordings of experiments/dev_rev/freq_xai.py; classifiers trained with the cue at -20 dB minus band-matched ones).

  embed    BirdNET bag logits of the intact input and of inputs with one band region replaced by zeros, by its own
           magnitude with random phase, or by flat noise at the band's median bin power -> <out>/scores/<key>.npz
  fills    intact minus replaced contrast, planted minus other kept species            -> fill_contrasts.csv
  context  masking contrast after grouping the 500 random masks of a recording by the bands they keep, OLS refitted
           inside each group (BirdNET, Perch 2.0; stored masked scores)               -> context_split.csv

  python paper/analysis/replacement_context.py embed fills context --workers 8"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import tp_common as X  # noqa: E402  (code folders on sys.path)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FX = X.RUNS / "dev_rev" / "freq_xai"                 # stored masks, heads and masked scores (read only)
OUT = X.OUT / "replacement_context"
C = 15                                               # outputs of a classifier
REGIONS = [("no_b9_10", [18, 19]), ("no_b10_11", [20, 21]), ("no_b11_11p5", [22]), ("no_plant", list(range(23, 29))),
           ("no_H", list(range(20, 32)))]
GROUPS = {"b9_10": [18, 19], "b10_11": [20, 21], "b11_11p5": [22], "plant": list(range(23, 29)),
          "b14p5_24": [29, 30, 31], "H": list(range(20, 32))}
CUED, MATCHED = "plant_m20", "bm10"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def boot(v, B=1000, seed=20261121):
    v = np.asarray(v, np.float64)
    v = v[np.isfinite(v)]
    bs = v[np.random.default_rng(seed).integers(0, v.size, (B, v.size))].mean(1)
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), int(v.size)


def model_info(model):
    """Head rows of both arms (BCE, best_micro, all seeds) and the kept species with and without the planted cue."""
    meta = json.loads((FX / model / "heads.json").read_text())
    pre = json.loads((FX / model / "pre.json").read_text())
    sp = pre["species"]
    hs = {a: [h for h, m in enumerate(meta) if m["arm"] == a and m["loss"] == "bce" and m["ck"] == "best_micro"]
          for a in (CUED, MATCHED)}
    if not hs[CUED] or sorted(meta[h]["seed"] for h in hs[CUED]) != sorted(meta[h]["seed"] for h in hs[MATCHED]):
        raise RuntimeError(f"{model}: the seeds of the two arms differ")
    return {"heads": hs, "pre": pre, "planted": [i for i, s in enumerate(sp) if s in pre["kept"] and s in pre["planted"]],
            "other": [i for i, s in enumerate(sp) if s in pre["kept"] and s not in pre["planted"]]}


# ------------------------------------------------------------------------------------------------ replacements
def embed_one(task):
    """Runs in a BirdNET worker of pamwsl.birdnet.init_extract_worker."""
    import torch

    import band_ops as B
    import freq_xai as FQ
    import freq_xai_lib as F
    import pamwsl.birdnet as bn
    from pamwsl.audio import birdnet_batch

    out = Path(task["out"])
    if out.exists():
        return {"key": task["key"], "skipped": True}
    emb, sr, key = bn._WORKER_EMBEDDER, int(task["sr"]), task["key"]
    x = FQ.load_signal(task["audio_path"], key, sr, "clean", task["plant"])
    mk = F.Masker(x, sr, task["edges"])
    z = np.load(task["heads"])
    W, b = z["W"].astype(np.float64), z["b"].astype(np.float64)
    names, bag = [], []

    def score(name, y):
        t = torch.from_numpy(np.ascontiguousarray(y, np.float32)).reshape(1, -1)
        batch, s, nd = birdnet_batch(t, sr)
        e = np.asarray(emb.embed(batch), np.float32)
        bn.validate_segments(e, s, nd, dim=emb.dim, where=key)
        names.append(name)
        bag.append(F.bag_logits_lin(e.astype(np.float64) @ W.T + b))

    score("ref", mk.apply(np.ones(mk.bg.K)))
    for name, bands in REGIONS:
        keep = np.ones(mk.bg.K)
        keep[bands] = 0.0
        score(f"zero:{name}", mk.apply(keep))
        w = np.sum([mk.bg.weight(k) for k in bands], 0)
        Y = B.apply_op(mk.X, w, "road", seed=B.seed_of("signcheck_fill_pr", key, name))
        score(f"pr:{name}", mk.sf.irfft(Y, mk.L)[: mk.n])
        pmed = float(np.median(np.abs(mk.X[w > 0.5]) ** 2))
        g = np.random.default_rng(B.seed_of("signcheck_fill_noise", key, name))
        N = np.sqrt(pmed / 2.0) * (g.standard_normal(mk.X.size) + 1j * g.standard_normal(mk.X.size))
        score(f"noise:{name}", mk.sf.irfft(mk.X * (1.0 - w) + w * N, mk.L)[: mk.n])
    X.atomic_npz(out, names=np.array(names), bag=np.stack(bag).astype(np.float32))
    return {"key": key}


def cmd_embed(args):
    from pamwsl.birdnet import init_extract_worker
    from pamwsl.paths import load_paths
    from pamwsl.units import run_pool

    pre = json.loads((FX / "birdnet" / "pre.json").read_text())
    sub = pd.read_csv(FX / "birdnet" / "subset.csv")
    if list(sub["key"]) != pre["keys"]:
        raise RuntimeError("subset.csv and pre.json name different recordings")
    u = X.ucfg()
    p, enc = u["plant"], u["encoders"]["birdnet"]
    plant = {"band_hz": list(p["band_hz"]), "ref_band_hz": list(p["ref_band_hz"]), "order": int(p["order"]),
             "seed": int(p["seed"]), "level_db": -20.0}
    tasks = [{"key": k, "audio_path": ap, "sr": 48000, "edges": pre["edges_hz"], "plant": plant,
              "heads": str(FX / "birdnet" / "heads.npz"), "out": str(OUT / "scores" / f"{k}.npz")}
             for k, ap in zip(sub["key"], sub["audio_path"])]
    init = (str(load_paths(None)[enc["model_key"]]), enc["model_sha256"], int(enc["num_threads"]), enc["max_batch"])
    outs = run_pool(embed_one, tasks, workers=args.workers, initializer=init_extract_worker, initargs=init, log=log)
    bad = [o for o in outs if not o.ok]
    if bad:
        raise SystemExit(f"{len(bad)} recordings failed, e.g. {tasks[bad[0].index]['key']}: {bad[0].error}")


def cmd_fills(args):
    info = model_info("birdnet")

    def arm_mean(A, arm, species):                   # A [n_rec, n_heads * C] -> mean over seeds, then over species
        Z = np.stack([A[:, h * C:(h + 1) * C] for h in info["heads"][arm]], 0).mean(0)
        return Z[:, species]

    files = [np.load(OUT / "scores" / f"{k}.npz") for k in info["pre"]["keys"]]
    rows = []
    for name, _ in REGIONS:
        for fill in ("zero", "pr", "noise"):
            A = np.stack([z["bag"][0] - z["bag"][list(z["names"]).index(f"{fill}:{name}")] for z in files])
            pl = (arm_mean(A, CUED, info["planted"]) - arm_mean(A, MATCHED, info["planted"])).mean(-1)
            ot = (arm_mean(A, CUED, info["other"]) - arm_mean(A, MATCHED, info["other"])).mean(-1)
            est, lo, hi, n = boot(pl - ot)
            rows.append({"variant": name, "fill": fill, "contrast_bag": est, "lo": lo, "hi": hi, "n_rec": n,
                         "planted_part": boot(pl)[0], "nonplanted_part": boot(ot)[0]})
    pd.DataFrame(rows).to_csv(OUT / "fill_contrasts.csv", index=False)
    log("wrote fill_contrasts.csv")


# ------------------------------------------------------------------------------------------------ spectral context
def ols(M, Y):
    D = np.concatenate([np.ones((M.shape[0], 1)), M.astype(float) - 0.5], 1)
    return np.linalg.lstsq(D, Y.astype(float), rcond=None)[0][1:]


def cmd_context(args):
    masks = np.load(FX / "birdnet" / "masks.npz")["masks"]                       # [recordings, 500, 32]
    nlow, n7 = masks[:, :, :20].sum(2), masks[:, :, 14:20].sum(2)
    nb = masks[:, :, 18].astype(int) + masks[:, :, 19]
    splits = {"ctx_low<=8": nlow <= 8, "ctx_low9-11": (nlow >= 9) & (nlow <= 11), "ctx_low>=12": nlow >= 12,
              "nb9_10_both_kept": nb == 2, "nb9_10_both_removed": nb == 0, "b7_10_kept>=4of6": n7 >= 4,
              "b7_10_kept<=2of6": n7 <= 2, "all": np.ones_like(nlow, bool)}
    rows = []
    for model in ("birdnet", "perch2n"):
        info = model_info(model)
        cols = {a: np.array([h * C + c for h in hs for c in range(C)]) for a, hs in info["heads"].items()}
        nh = len(info["heads"][CUED])
        for cond in ("clean", "cue"):
            S = np.load(FX / model / "scores" / f"{cond}.npz")["bag"]
            for split, sel in splits.items():
                stat, parts, nmask = {g: [] for g in GROUPS}, {g: ([], []) for g in GROUPS}, []
                for r in range(S.shape[0]):
                    idx = np.where(sel[r])[0]
                    nmask.append(idx.size)
                    if idx.size < 60:
                        for g in GROUPS:
                            stat[g].append(np.nan)
                        continue
                    beta = {a: ols(masks[r, idx], S[r][idx][:, cols[a]]) for a in cols}
                    for g, bands in GROUPS.items():
                        d = (beta[CUED][bands].sum(0).reshape(nh, C).mean(0)
                             - beta[MATCHED][bands].sum(0).reshape(nh, C).mean(0))
                        parts[g][0].append(d[info["planted"]].mean())
                        parts[g][1].append(d[info["other"]].mean())
                        stat[g].append(parts[g][0][-1] - parts[g][1][-1])
                for g in GROUPS:
                    est, lo, hi, n = boot(stat[g])
                    rows.append({"model": model, "cond": cond, "split": split, "group": g, "est": est, "lo": lo, "hi": hi,
                                 "n_rec": n, "median_masks": float(np.median(nmask)),
                                 "planted_part": boot(parts[g][0])[0] if parts[g][0] else np.nan,
                                 "nonplanted_part": boot(parts[g][1])[0] if parts[g][1] else np.nan})
            log(f"{model} {cond} done")
    pd.DataFrame(rows).to_csv(OUT / "context_split.csv", index=False)
    log("wrote context_split.csv")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("commands", nargs="+", choices=["embed", "fills", "context"])
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for c in args.commands:
        {"embed": cmd_embed, "fills": cmd_fills, "context": cmd_context}[c](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
