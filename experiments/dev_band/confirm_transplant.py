#!/usr/bin/env python
"""Transplant test; settings fixed in the configuration.

Question: do the `full` heads read species information in the >10 kHz band (H) more than the `bm10` heads that
never saw it? Primary measure per encoder: species-mean tracking of the FNJV-donor transplant, total effect, BCE,
best_micro, for the contrast full - bm10 (paired: same recipient, same donor). Precondition: the planted-cue heads
(plant_m20 - bm10, planted-prepared donors, planted group) must show tracking (95% lower bound > 0).

Recipients: official AnuraSet TRAIN-subset recordings that are neither A-dev nor A-rep and carry none of the 15
target species (window labels of the official metadata and the pamwsl label CSV). The
AnuraSet test split: keys only, to assert no overlap. Signals, heads and the bag logit are those of run_band.py.

Stages (--encoder birdnet | perch2n): PLAN, EMB (run_band.stage_emb), SCORE, ANALYZE; COMBINE (both encoders,
Holm) needs no --encoder.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import band_ops as B  # noqa: E402
import run_band as R  # noqa: E402

CONFIG = HERE / "confirm_config.yaml"
ENCODERS = ("birdnet", "perch2n")


class CCtx(R.Ctx):
    """run_band context whose 'validation' table is the held-out recipient set."""

    def tables(self):
        import devu_work as work
        from pamwsl.audio import nfc
        from pamwsl.data import load_anuraset_table, split_anuraset

        train, _val, test_keys = work.load_tables(self.paths, self.sset, check_audio=True)
        s = self.sset
        anura = load_anuraset_table(s.species, self.paths[s.anuraset_labels_key], self.paths[s.eval_audio_root_key],
                                    check_audio=False)
        pool, val, _ = split_anuraset(anura, s.validation.test_size, s.validation.split_seed, s.validation.protocol)
        used = set(pool["key"].astype(str))                     # A-dev + A-rep
        with_target = set(anura["key"].astype(str))             # any file of the label CSV with a target event
        meta = pd.read_csv(self.paths["anuraset_snippet_metadata"])
        tcols = [c for c in self.species if c in meta.columns]
        rows = []
        for fname, g in meta.groupby("fname"):
            subs = set(g["subset"].astype(str).str.strip().str.lower())
            key = nfc(Path(str(fname)).stem)
            if subs != {"train"} or key in used or key in with_target or key in test_keys:
                continue
            if tcols and int(g[tcols].to_numpy().sum()) > 0:      # a target species in any window label
                continue
            site = str(g["site"].iloc[0])
            wav = Path(self.paths[s.eval_audio_root_key]) / site / f"{key}.wav"
            rows.append({"key": key, "audio_path": str(wav), "collection": site})
        rec = pd.DataFrame(rows).sort_values("key").reset_index(drop=True)
        work.assert_not_test(rec["key"], test_keys)
        if set(rec["key"]) & set(val["key"].astype(str)):
            raise RuntimeError("recipient set overlaps A-dev")
        missing = [p for p in rec["audio_path"] if not Path(p).exists()]
        if missing:
            raise RuntimeError(f"{len(missing)} recipient wav files missing, e.g. {missing[:3]}")
        return train.reset_index(drop=True), rec


def variants(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = [{"name": "clean_shap_31", "recip": "clean", "op": "keep", "mask": 31}]        # original (all bands kept)
    for src in ("fnjv", "fnjvplant"):
        for r in range(int(cfg["fnjv_rounds"])):
            for op in ("tp", "tp_pr"):
                out.append({"name": f"clean_{op}_{src}_r{r}", "recip": "clean", "op": op, "band": "H", "donor": src,
                            "round": r})
    return out


# --------------------------------------------------------------------------------------------------------------

def stage_plan(ctx: CCtx) -> None:
    train, rec = ctx.tables()
    seed = str(ctx.cfg["donor_seed"])
    sp_list = sorted(train["label_code"].astype(str).unique())
    rows = []
    for key in rec["key"].astype(str):
        for r in range(int(ctx.cfg["fnjv_rounds"])):
            rng = np.random.default_rng(B.seed_of(seed, "fnjv", key, str(r)))
            s = sp_list[int(rng.integers(len(sp_list)))]
            cand = train[train["label_code"].astype(str) == s].reset_index(drop=True)
            d = cand.iloc[int(rng.integers(len(cand)))]
            rows.append({"key": key, "src": "fnjv", "round": r, "donor_key": str(d["key"]),
                         "donor_path": str(d["audio_path"]), "donor_species": s})
    don = pd.DataFrame(rows)
    don.to_csv(ctx.root / "donors.csv", index=False)
    rec.to_csv(ctx.root / "recipients.csv", index=False)
    plan = {"variants": variants(ctx.cfg), "keys": list(rec["key"].astype(str)), "fnjv_species": sp_list,
            "sr": ctx.sr, "encoder": ctx.encoder, "sites": rec["collection"].value_counts().to_dict()}
    (ctx.root / "plan.json").write_text(json.dumps(plan, indent=1), encoding="utf-8")
    ctx.log(f"PLAN: {len(plan['variants'])} variants x {len(rec)} recipients {plan['sites']}; donors {len(don)}")


def stage_score(ctx: CCtx) -> None:
    import pamwsl.birdnet as bn

    plan = json.loads((ctx.root / "plan.json").read_text())
    keys = plan["keys"]
    heads = R.head_list(ctx)
    H, C = len(heads), len(ctx.species)
    Wall = np.concatenate([h["W"] for h in heads], 0)
    ball = np.concatenate([h["b"] for h in heads], 0)
    meta = [{k: v for k, v in h.items() if k not in ("W", "b")} for h in heads]
    R.guard_stale_scores(ctx.root / "scores", meta, ctx.log)            # the audit
    (ctx.root / "scores" / "heads.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    for v in plan["variants"]:
        out = ctx.root / "scores" / f"{v['name']}.npy"
        if out.exists():
            continue
        S = np.empty((len(keys), H, C), np.float32)
        for i, k in enumerate(keys):
            e, _, _ = bn.load_npz(ctx.root / "emb" / v["name"] / f"{k}.npz")
            S[i] = R.bag_logits(e, Wall, ball, H, C)
        np.save(out.with_suffix(".tmp.npy"), S)
        os.replace(out.with_suffix(".tmp.npy"), out)
    ctx.log(f"SCORE: {len(plan['variants'])} variants x {len(keys)} recipients x {H} heads")


# --------------------------------------------------------------------------------------------------------------
# ANALYZE
# --------------------------------------------------------------------------------------------------------------

class Data:
    def __init__(self, ctx: CCtx, root: Path = None, boot=None) -> None:
        """root/boot override = parity run on the A-dev outputs (recipients may carry species s,
        so pairs need 'recipient without s' exactly as in analysis.tracking)."""
        self.ctx = ctx
        root = Path(root) if root is not None else ctx.root
        self.root = root
        self.plan = json.loads((root / "plan.json").read_text())
        self.keys = self.plan["keys"]
        self.n = len(self.keys)
        self.heads = json.loads((root / "scores" / "heads.json").read_text())
        self.sp = list(ctx.species)
        self.planted = np.array([s in ctx.planted for s in self.sp])
        self.don = pd.read_csv(root / "donors.csv", keep_default_na=False)
        self._raw: Dict[str, np.ndarray] = {}
        bseed, Bn = boot if boot is not None else (int(ctx.cfg["boot_seed"]), int(ctx.cfg["bootstrap"]))
        rng = np.random.default_rng(bseed)
        bidx = rng.integers(0, self.n, size=(Bn, self.n))
        self.bw = np.stack([np.bincount(r, minlength=self.n) for r in bidx]).astype(np.float64)       # [B, n]
        S = len(ctx.cfg["seeds"])
        sidx = rng.integers(0, S, size=(Bn, S))                      # seed resamples (secondary, two-level)
        self.sw = np.stack([np.bincount(r, minlength=S) for r in sidx]).astype(np.float64) / S       # [B, S]
        # fixed species sets from the A-dev run (fixed)
        adev = Path(ctx.cfg["species_from"]) / ctx.encoder / "analysis"
        tr = pd.read_csv(adev / "posthoc" / "tracking_minus_bm10.csv")
        q = tr[(tr.stat == "tracking_species_mean") & (tr.src == "fnjv") & (tr.effect == "total")
               & (tr.arm == "full-minus-bm10") & (tr.loss == "bce") & (tr.ck == "best_micro")]
        self.sp_mean = str(q.iloc[0]["species"]).split()
        de = pd.read_csv(adev / "deletion.csv")
        kept = set(de[(de["kept"] == True) & de["species"].isin(self.sp)]["species"])   # noqa: E712
        self.planted_kept = [s for s in self.sp if s in kept and s in ctx.planted]
        self.absent = np.ones((self.n, len(self.sp)))
        if root != ctx.root:
            t = np.load(ctx.u_run / "eval" / "val_truth.npz")
            ix = {str(k): i for i, k in enumerate(t["keys"])}
            self.absent = (~t["Y_bag"].astype(bool)[[ix[k] for k in self.keys]]).astype(float)

    def raw(self, var: str) -> np.ndarray:
        if var not in self._raw:
            self._raw[var] = np.load(self.root / "scores" / f"{var}.npy")
        return self._raw[var]

    def z(self, var: str, arm: str, loss: str, ck: str) -> np.ndarray:
        """[n, seeds, C]; arm 'X-minus-bm10' = z_X - z_bm10 (same seed index)."""
        if arm.endswith("-minus-bm10"):
            return self.z(var, arm[: -len("-minus-bm10")], loss, ck) - self.z(var, "bm10", loss, ck)
        j = [i for i, h in enumerate(self.heads) if h["arm"] == arm and h["loss"] == loss and h["ck"] == ck]
        return self.raw(var)[:, j, :].astype(np.float64)

    def rounds(self) -> int:
        """FNJV donor rounds of the data (donors.csv rows), never a constant. They must be
        0..R-1 with exactly one donor per (recipient, round)."""
        return fnjv_rounds_of(self.don, self.keys)

    def donor_species(self, R_: int = None) -> np.ndarray:
        """[n, R] FNJV donor species. R = the rounds of the data; a given R_ must equal it (the array
        is sized by the rounds of the data, not by a fixed 2)."""
        R_data = self.rounds()
        if R_ is not None and int(R_) != R_data:
            raise RuntimeError(f"donor rounds requested {R_} != {R_data} FNJV rounds in donors.csv ({self.root})")
        kidx = {k: i for i, k in enumerate(self.keys)}
        dsp = np.empty((self.n, R_data), dtype=object)
        for r in self.don[self.don["src"] == "fnjv"].itertuples():
            dsp[kidx[str(r.key)], int(r.round)] = str(r.donor_species)
        return dsp


def fnjv_rounds_of(don: pd.DataFrame, keys) -> int:
    """Number of FNJV donor rounds in a donors.csv table; checks rounds 0..R-1 and one donor per (key, round)."""
    d = don[don["src"].astype(str) == "fnjv"]
    rs = sorted({int(x) for x in d["round"]})
    if not rs or rs != list(range(len(rs))):
        raise RuntimeError(f"FNJV donor rounds {rs} are not 0..R-1")
    pairs = list(zip(d["key"].astype(str), d["round"].astype(int)))
    ks = {str(k) for k in keys}
    if len(pairs) != len(set(pairs)) or set(k for k, _ in pairs) != ks or len(pairs) != len(ks) * len(rs):
        raise RuntimeError(f"{len(pairs)} FNJV donor rows for {len(ks)} recipients x {len(rs)} rounds "
                           f"(need exactly one donor per recipient and round)")
    return len(rs)


def effects(D: Data, src: str, effect: str, arm: str, loss: str, ck: str, R_: int) -> np.ndarray:
    """[n, R, seeds, C]"""
    out = []
    for r in range(R_):
        a = D.z(f"clean_tp_{src}_r{r}", arm, loss, ck)
        b = D.z("clean_shap_31" if effect == "total" else f"clean_tp_pr_{src}_r{r}", arm, loss, ck)
        out.append(a - b)
    return np.stack(out, 1)


def track(D: Data, E: np.ndarray, m1: np.ndarray, c: int, two_level: bool = False):
    """Tracking of species c: mean effect over pairs with m1 - mean over pairs without. Returns (pt, boot)."""
    a = D.absent[:, c][:, None]
    m1, m0 = m1 * a, (1.0 - m1) * a
    e = E[..., c].mean(2)                                            # [n, R]
    n1, d1, n0, d0 = (e * m1).sum(1), m1.sum(1), (e * m0).sum(1), m0.sum(1)
    pt = n1.sum() / d1.sum() - n0.sum() / d0.sum()
    if not two_level:
        bt = (D.bw @ n1) / (D.bw @ d1) - (D.bw @ n0) / (D.bw @ d0)
        return pt, bt
    es = E[..., c]                                                   # [n, R, S]
    N1 = np.einsum("nrs,nr->ns", es, m1)                             # per recording and seed
    N0 = np.einsum("nrs,nr->ns", es, m0)
    num1 = np.einsum("bn,ns,bs->b", D.bw, N1, D.sw)
    num0 = np.einsum("bn,ns,bs->b", D.bw, N0, D.sw)
    bt = num1 / (D.bw @ d1) - num0 / (D.bw @ d0)
    return pt, bt


def ci(b: np.ndarray, lo=2.5, hi=97.5):
    return tuple(float(x) for x in np.nanpercentile(b, [lo, hi]))


def pval(b: np.ndarray) -> float:
    return float(min(1.0, 2.0 * min(np.mean(b <= 0), np.mean(b >= 0))))


def stage_analyze(ctx: CCtx) -> None:
    D = Data(ctx)
    cfg = ctx.cfg
    R_ = D.rounds()                                                # rounds of the data (8), not a constant
    if R_ != int(cfg["fnjv_rounds"]):
        raise RuntimeError(f"donors.csv holds {R_} FNJV rounds, config fnjv_rounds {cfg['fnjv_rounds']}")
    dsp = D.donor_species(R_)
    minp = int(cfg["min_donor_pairs"])
    rows, keep_boot = [], {}
    arms = ["full", "bm10", "plant_m20", "full-minus-bm10", "plant_m20-minus-bm10"]
    for src in ("fnjv", "fnjvplant"):
        for arm in arms:
            for loss in cfg["losses"]:
                for ck in cfg["checkpoints"]:
                    for effect in ("total", "content"):
                        E = effects(D, src, effect, arm, loss, ck, R_)
                        base = {"src": src, "effect": effect, "arm": arm, "loss": loss, "ck": ck}
                        Ts, Tb, used = [], [], []
                        for c, s in enumerate(D.sp):
                            m1 = np.array([[1.0 if dsp[i, r] == s else 0.0 for r in range(R_)] for i in range(D.n)])
                            npairs = int(m1.sum())
                            pt, bt = track(D, E, m1, c)
                            lo, hi = ci(bt)
                            rows.append({**base, "stat": "tracking_species", "species": s, "n_pairs_donor_s": npairs,
                                         "est": pt, "lo": lo, "hi": hi})
                            if s in D.sp_mean and npairs >= minp:
                                Ts.append(pt), Tb.append(bt), used.append(s)
                        bt = np.mean(Tb, 0)
                        lo, hi = ci(bt)
                        rows.append({**base, "stat": "tracking_species_mean", "species": " ".join(used),
                                     "est": float(np.mean(Ts)), "lo": lo, "hi": hi, "p": pval(bt)})
                        grp = np.array([[1.0 if dsp[i, r] in ctx.planted else 0.0 for r in range(R_)]
                                        for i in range(D.n)])
                        G = [track(D, E, grp, D.sp.index(s)) for s in D.planted_kept]
                        gb = np.mean([g[1] for g in G], 0)
                        lo, hi = ci(gb)
                        rows.append({**base, "stat": "tracking_planted_group", "species": " ".join(D.planted_kept),
                                     "est": float(np.mean([g[0] for g in G])), "lo": lo, "hi": hi, "p": pval(gb)})
                        if (loss, ck, effect) == ("bce", "best_micro", "total"):
                            if (src, arm) == ("fnjv", "full-minus-bm10"):
                                keep_boot["primary"] = (float(np.mean(Ts)), bt, used, E, dsp)
                            if (src, arm) == ("fnjvplant", "plant_m20-minus-bm10"):
                                keep_boot["control"] = (float(np.mean([g[0] for g in G])), gb)
    out = ctx.root / "analysis"
    pd.DataFrame(rows).to_csv(out / "confirm_tracking.csv", index=False)
    # primary, control, ratio, two-level bootstrap
    pt, bt, used, E, _ = keep_boot["primary"]
    cpt, cbt = keep_boot["control"]
    two = [track(D, E, np.array([[1.0 if dsp[i, r] == s else 0.0 for r in range(R_)] for i in range(D.n)]),
                 D.sp.index(s), two_level=True)[1] for s in used]
    lo90, hi90 = ci(bt, 5, 95)
    ratio_b = bt / cbt
    res = {"encoder": ctx.encoder, "n_recipients": D.n, "species_used": used, "planted_kept": D.planted_kept,
           "primary": {"est": pt, "ci95": ci(bt), "p_boot": pval(bt), "ci90": [lo90, hi90],
                       "ci95_two_level_recordings_x_seeds": ci(np.mean(two, 0))},
           "control": {"est": cpt, "ci95": ci(cbt), "pass": bool(ci(cbt)[0] > 0)},
           "ratio": {"est": pt / cpt, "ci95": ci(ratio_b), "bound": float(cfg["ratio_bound"]),
                     "below_bound": bool(ci(ratio_b)[1] < float(cfg["ratio_bound"]))},
           "bootstrap": int(cfg["bootstrap"]), "boot_seed": int(cfg["boot_seed"])}
    (out / "confirm_primary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    ctx.log(f"ANALYZE: {json.dumps(res)}")


def stage_parity(ctx: CCtx) -> None:
    """Our tracking code on the A-dev outputs must reproduce posthoc/tracking_minus_bm10.csv."""
    root = Path(ctx.cfg["species_from"]) / ctx.encoder
    D = Data(ctx, root=root, boot=(20261118, 1000))
    # The reference posthoc/tracking_minus_bm10.csv is computed by analysis.tracking with fnjv_rounds of
    # the A-dev config.yaml (8), so the parity uses the rounds of the A-dev data, which must equal that config value.
    R_ = D.rounds()
    import yaml

    R_cfg = int(yaml.safe_load(open(HERE / "config.yaml", encoding="utf-8"))["fnjv_rounds"])
    if R_ != R_cfg:
        raise RuntimeError(f"A-dev donors.csv holds {R_} FNJV rounds, dev_band config.yaml fnjv_rounds {R_cfg}")
    ctx.log(f"PARITY on the A-dev outputs with {R_} FNJV donor rounds")
    dsp = D.donor_species(R_)
    ref = pd.read_csv(root / "analysis" / "posthoc" / "tracking_minus_bm10.csv")
    worst, rows = 0.0, []
    for src, arm, stat in (("fnjv", "full-minus-bm10", "tracking_species_mean"),
                           ("fnjvplant", "plant_m20-minus-bm10", "tracking_planted_group")):
        for loss in ctx.cfg["losses"]:
            E = effects(D, src, "total", arm, loss, "best_micro", R_)
            if stat == "tracking_species_mean":
                q = ref[(ref.src == src) & (ref.effect == "total") & (ref.arm == arm) & (ref.loss == loss)
                        & (ref.ck == "best_micro") & (ref.stat == stat)].iloc[0]
                used = str(q["species"]).split()
                T = [track(D, E, np.array([[1.0 if dsp[i, r] == s else 0.0 for r in range(R_)]
                                           for i in range(D.n)]), D.sp.index(s)) for s in used]
            else:
                q = ref[(ref.src == src) & (ref.effect == "total") & (ref.arm == arm) & (ref.loss == loss)
                        & (ref.ck == "best_micro") & (ref.stat == stat)].iloc[0]
                grp = np.array([[1.0 if dsp[i, r] in ctx.planted else 0.0 for r in range(R_)] for i in range(D.n)])
                T = [track(D, E, grp, D.sp.index(s)) for s in D.planted_kept]
            pt, (lo, hi) = float(np.mean([t[0] for t in T])), ci(np.mean([t[1] for t in T], 0))
            m1s = ([np.array([[1.0 if dsp[i, r] == s else 0.0 for r in range(R_)] for i in range(D.n)]) for s in used]
                   if stat == "tracking_species_mean" else [grp] * len(D.planted_kept))
            sps = used if stat == "tracking_species_mean" else D.planted_kept
            two = ci(np.mean([track(D, E, m, D.sp.index(s), two_level=True)[1] for m, s in zip(m1s, sps)], 0))
            rows.append({"src": src, "arm": arm, "loss": loss, "stat": stat, "est": pt, "ci95_recordings": [lo, hi],
                         "ci95_recordings_x_seeds": list(two)})
            d = max(abs(pt - q.est), abs(lo - q.lo), abs(hi - q.hi))
            worst = max(worst, d)
            ctx.log(f"PARITY {src} {arm} {loss}: ours {pt:.5f} [{lo:.5f}, {hi:.5f}] vs A-dev {q.est:.5f} "
                    f"[{q.lo:.5f}, {q.hi:.5f}]")
    (ctx.root / "analysis" / "parity_vs_adev.json").write_text(json.dumps(
        {"max_abs_diff": worst, "fnjv_rounds": R_, "adev_two_level_bootstrap": rows}, indent=1),
        encoding="utf-8")
    if worst > 1e-6:
        raise RuntimeError(f"tracking code differs from the A-dev analysis: max |diff| {worst}")


def stage_combine(runs_root: Path) -> None:
    res = {e: json.loads((runs_root / e / "analysis" / "confirm_primary.json").read_text()) for e in ENCODERS}
    order = sorted(ENCODERS, key=lambda e: res[e]["primary"]["p_boot"])
    reject, alpha, k = {}, 0.05, len(order)
    stop = False
    for i, e in enumerate(order):                                  # Holm step-down
        ok = (not stop) and res[e]["primary"]["p_boot"] <= alpha / (k - i)
        reject[e] = ok
        stop = stop or not ok
    out = {}
    for e in ENCODERS:
        r = res[e]
        out[e] = {"holm_reject": reject[e], "ratio_below_bound": r["ratio"]["below_bound"], **r}
    (runs_root / "confirm_result.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


STAGES = ["PLAN", "EMB", "SCORE", "ANALYZE"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder", choices=list(ENCODERS))
    ap.add_argument("--stages", required=True)
    ap.add_argument("--shard", type=int, default=None)
    ap.add_argument("--nshards", type=int, default=1)
    a = ap.parse_args(argv)
    stages = [x.strip().upper() for x in a.stages.split(",") if x.strip()]
    if stages == ["COMBINE"]:
        from pamwsl.paths import load_paths
        import yaml

        cfg = yaml.safe_load(open(CONFIG, encoding="utf-8"))
        stage_combine(Path(load_paths(None)["runs_root"]) / cfg["experiment"])
        return 0
    if a.shard is None:
        a.shard = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
    ctx = CCtx(argparse.Namespace(encoder=a.encoder, config=str(CONFIG)))
    for s in stages:
        t0 = time.perf_counter()
        ctx.log(f"=== CONFIRM {s} ({ctx.encoder}) ===")
        try:
            if s == "PLAN":
                stage_plan(ctx)
            elif s == "EMB":
                R.stage_emb(ctx, a.shard, a.nshards)
            elif s == "SCORE":
                stage_score(ctx)
            elif s == "ANALYZE":
                stage_analyze(ctx)
            elif s == "PARITY":
                stage_parity(ctx)
            else:
                raise SystemExit(f"unknown stage {s}")
        except Exception:
            ctx.log(f"{s} FAILED:\n{traceback.format_exc()}")
            return 1
        ctx.log(f"=== CONFIRM {s} finished in {time.perf_counter() - t0:.0f}s ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
