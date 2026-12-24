#!/usr/bin/env python
"""Frozen Perch 2.0 reference of the fine-tuning comparison. A-dev only.

  FROZENREF        (Slurm cluster, CPU) main classifiers <u_run>/heads/<arm>__bce__s<seed>/{best_micro,last}.pt
                   (arms / seeds / checkpoints of config_ft.yaml) scored with run_band.bag_logits on the stored dev_band
                   emb/<variant>/<key>.npz of the A-dev variants (FNJV donor rounds capped to config_ft fnjv_rounds);
                   classifiers also in the dev_band scores must reproduce them
                   -> <runs root>/ft/frozen_ref/perch2n/{plan.json, donors.csv, scores/}
  COMPARE --family F [...]
                   fine-tuned minus frozen: ft_common._ratio_rows with the scores ft/F/adev and the frozen scores (same
                   recipients, donors, resamples B = 1000 seed 20261118) ->
                   ft/F/report_frozen_toaster/tracking_ratio_vs_frozen.csv; and the frozen classifiers' own per-seed
                   tracking -> frozen_per_seed_tracking.csv. Slurm cluster: Perch families; GPU server (CNN): reads the
                   copy of the FROZENREF folder under <runs root of the GPU server>/inputs/ft_frozen_ref/perch2n
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ft_common as F  # noqa: E402
from audit import roots as AUDIT  # noqa: E402


def frozen_root(profile: str) -> Path:
    """Slurm cluster (profile pegasus) = the FROZENREF output; GPU server (profile toaster) = its copy in inputs/."""
    if profile == "toaster":
        return AUDIT.sub("inputs", "ft_frozen_ref", "perch2n", h="toaster")
    return AUDIT.sub("ft", "frozen_ref", "perch2n", h="pegasus")


def frozenref(ctx, root: Path) -> None:
    import torch

    import pamwsl.birdnet as bn
    import run_band as R

    plan, don, _ = F.load_band_plan(ctx, "adev")               # FNJV donor rounds capped (config_ft fnjv_rounds)
    names = F.variant_names(ctx, "adev", plan)
    plan = dict(plan, variants=[v for v in plan["variants"] if v["name"] in names])
    seeds = sorted({int(s) for f in ctx.cfg["families"] for s in ctx.family_cfg(f)["seeds"]})
    hdir = ctx.refs["u_run"] / "heads"
    heads, Ws, bs = [], [], []
    for arm in ctx.cfg["arms"]:
        for sd in seeds:
            for ck in ctx.cfg["checkpoints"]:
                p = hdir / f"{arm}__{ctx.cfg['loss']}__s{sd}" / f"{ck}.pt"
                st = torch.load(p, map_location="cpu", weights_only=True)
                Ws.append(st["linear.weight"].numpy().astype(np.float64))
                bs.append(st["linear.bias"].numpy().astype(np.float64))
                heads.append({"arm": arm, "loss": ctx.cfg["loss"], "seed": sd, "ck": ck, "path": str(p)})
    H, C = len(heads), ctx.C
    Wall, ball = np.concatenate(Ws, 0), np.concatenate(bs, 0)
    band = ctx.refs["band"]
    bheads = json.loads((band / "scores" / "heads.json").read_text())
    bidx = {(h["arm"], h["loss"], int(h["seed"]), h["ck"]): j for j, h in enumerate(bheads)}
    common = [(i, bidx[(h["arm"], h["loss"], h["seed"], h["ck"])]) for i, h in enumerate(heads)
              if (h["arm"], h["loss"], h["seed"], h["ck"]) in bidx]
    (root / "scores").mkdir(parents=True, exist_ok=True)
    F.write_json(root / "plan.json", plan)
    don.to_csv(root / "donors.csv", index=False)
    F.write_json(root / "scores" / "heads.json", heads)
    worst = 0.0
    for v in names:
        S = np.empty((len(plan["keys"]), H, C), np.float32)
        for i, k in enumerate(plan["keys"]):
            e, _, _ = bn.load_npz(band / "emb" / v / f"{k}.npz")
            S[i] = R.bag_logits(e, Wall, ball, H, C)
        if common:
            ref = np.load(band / "scores" / f"{v}.npy", mmap_mode="r")
            a, b = [i for i, _ in common], [j for _, j in common]
            worst = max(worst, float(np.max(np.abs(S[:, a, :].astype(np.float64) - np.asarray(ref[:, b, :], np.float64)))))
        F.save_npy(root / "scores" / f"{v}.npy", S)
    info = {"u_run": str(ctx.refs["u_run"]), "band": str(band), "variants": names, "seeds": seeds, "n_heads": H,
            "n_heads_also_in_dev_band": len(common), "max_abs_vs_dev_band_scores": worst,
            "fnjv_rounds": int(ctx.bcfg["fnjv_rounds"]), "code_sha256": F.code_sha(), "platform": ctx.profile}
    F.write_json(root / "frozenref.json", info)
    if worst > 1e-4:
        raise SystemExit(f"FROZENREF: scores differ from the dev_band scores of the same heads ({worst})")
    F.log(f"FROZENREF: {len(names)} variants x {len(plan['keys'])} recordings x {H} heads -> {root}; "
          f"parity vs dev_band ({len(common)} heads) max |d| {worst:.2e}")


def compare(ctx, family: str) -> None:
    import pandas as pd

    FROZEN_ROOT = frozen_root(ctx.profile)
    R_, minp = int(ctx.bcfg["fnjv_rounds"]), int(ctx.bcfg["min_donor_pairs"])
    bseed = int(ctx.bcfg["boot_seed"])
    u_run = ctx.refs["u_run"]
    ad = ctx.root / family / "adev"
    fam = ctx.family_cfg(family)
    bctx = F._band_ctx(ctx, ad, u_run, ctx.bcfg, fam["seeds"])
    Dft = F.ct_adev_data(bctx, ad, (bseed, int(bctx.cfg["bootstrap"])))
    fheads = json.loads((FROZEN_ROOT / "scores" / "heads.json").read_text())
    fseeds = sorted({int(h["seed"]) for h in fheads})
    fctx = F._band_ctx(ctx, FROZEN_ROOT, u_run, ctx.bcfg, fseeds)
    Dfz = F.ct_adev_data(fctx, FROZEN_ROOT, (bseed, int(fctx.cfg["bootstrap"])))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rows = F._ratio_rows("adev", Dft, Dfz, list(ctx.cfg["checkpoints"]), "adev", R_, minp, family)
    out = ctx.root / family / "report_frozen_toaster"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "tracking_ratio_vs_frozen.csv", index=False)
    # the frozen heads alone, per seed and pooled (best_micro and last)
    orig = list(Dfz.heads)
    prow = []
    for sd in fseeds + ["all"]:
        Dfz.heads = [h if sd == "all" or int(h["seed"]) == sd else dict(h, arm="_other") for h in orig]
        for ck in ctx.cfg["checkpoints"]:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                t = F.tracking_stats(Dfz, ck, "adev", R_, minp)
            for q in ("primary", "control", "ratio"):
                lo, hi = F._ci(t[f"{q}_boot"])
                prow.append({"seed": sd, "ck": ck, "quantity": q, "est": t[q], "lo": lo, "hi": hi})
    Dfz.heads = orig
    pd.DataFrame(prow).to_csv(out / "frozen_per_seed_tracking.csv", index=False)
    F.write_json(out / "info.json", {"frozen_root": str(FROZEN_ROOT), "frozen_seeds": fseeds, "ft_root": str(ad),
                                     "boot_seed": bseed, "platform": ctx.profile})
    F.log(f"COMPARE {family}: {out}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", required=True)
    ap.add_argument("--family", action="append", default=[])
    a = ap.parse_args(argv)
    ctx = F.FTContext(F.read_yaml(F.CONFIG))
    for s in [x.strip().upper() for x in a.stages.split(",") if x.strip()]:
        if s == "FROZENREF":
            if ctx.profile != "pegasus":
                raise SystemExit("FROZENREF runs on the Slurm cluster (the main heads and dev_band embeddings in place)")
            frozenref(ctx, frozen_root(ctx.profile))
        elif s == "COMPARE":
            for fam in a.family:
                compare(ctx, fam)
        else:
            raise SystemExit(f"unknown stage {s}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
