"""Tables of experiment U1 from stored head outputs (no training, validation split only).

(a) paired differences of threshold-free metrics between arms at the SAME loss, seeds averaged inside
    each bootstrap resample of validation recordings;
(b) cue-injection test: change of the heads' outputs when the planted band is added to every
    validation recording.
All definitions are repeated in the markdown written by `write_markdown`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


def nanmean_cols(a: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """nan-aware mean over the masked last-axis columns; nan when the mask is empty or all are nan."""
    if not mask.any():
        return np.full(a.shape[:-1], np.nan)
    sub = a[..., mask]
    cnt = np.sum(~np.isnan(sub), axis=-1)
    tot = np.nansum(sub, axis=-1)
    return np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)


def species_groups(Y_bag: np.ndarray, species: Sequence[str], planted: Sequence[str], min_pos: int
                   ) -> Dict[str, np.ndarray]:
    npos = Y_bag.sum(0)
    keep = npos >= int(min_pos)
    pl = np.array([s in set(planted) for s in species])
    return {"cmAP5": keep, "cmAP5_planted": keep & pl, "cmAP5_nonplanted": keep & ~pl, "macroAP_all": npos >= 1}


def interval(x: np.ndarray, lo: float, hi: float) -> Tuple[float, float]:
    x = x[~np.isnan(x)]
    if x.size == 0:
        return float("nan"), float("nan")
    a, b = np.percentile(x, [lo, hi])
    return float(a), float(b)


def seed_interval(d_seed: np.ndarray) -> Tuple[float, float]:
    """95 % t interval of the mean paired difference over training seeds (validation set fixed)."""
    from scipy.stats import t

    n = len(d_seed)
    if n < 2:
        return float("nan"), float("nan")
    half = float(t.ppf(0.975, n - 1) * np.std(d_seed, ddof=1) / np.sqrt(n))
    return float(np.mean(d_seed) - half), float(np.mean(d_seed) + half)


# --------------------------------------------------------------------------------------
# (a) arms and paired differences
# --------------------------------------------------------------------------------------

METRICS = [("bag", "ap_bag"), ("segment", "ap_seg"), ("bag_auroc", "auc_bag")]


def table_a(units: pd.DataFrame, evals: Mapping[str, Mapping[str, np.ndarray]], Y_bag: np.ndarray,
            species: Sequence[str], planted: Sequence[str], cfg: Mapping[str, Any], checkpoints: Sequence[str]
            ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """units: columns arm, loss, seed, label. evals[label]: arrays written by devu_work.eval_unit.
    Returns (arm rows, pair rows, per-species pair rows)."""
    ev = cfg["eval"]
    groups = species_groups(Y_bag, species, planted, int(ev["min_pos"]))
    arm_rows, pair_rows, sp_rows = [], [], []
    for ck in checkpoints:
        for loss, g in units.groupby("loss", sort=False):
            arms = list(dict.fromkeys(g["arm"]))
            by = {(r.arm, int(r.seed)): r.label for r in g.itertuples()}
            for level, name in METRICS:
                point = {k: evals[lab][f"{ck}__{name}"] for k, lab in by.items()}          # [K]
                boot = {k: evals[lab][f"{ck}__boot_{name}"] for k, lab in by.items()}      # [B, K]
                for arm in arms:
                    seeds = sorted(s for (a, s) in by if a == arm)
                    for gname, mask in groups.items():
                        vals = np.array([float(nanmean_cols(point[(arm, s)], mask)) for s in seeds])
                        arm_rows.append({"checkpoint": ck, "loss": loss, "level": level, "arm": arm, "group": gname,
                                         "n_species": int(mask.sum()), "n_seeds": len(seeds),
                                         "mean": float(np.mean(vals)), "sd_seeds": float(np.std(vals))})
                for ref in ev["references"]:
                    if ref not in arms:
                        continue
                    for arm in arms:
                        if arm == ref:
                            continue
                        seeds = sorted(set(s for (a, s) in by if a == arm) & set(s for (a, s) in by if a == ref))
                        if not seeds:
                            continue
                        for gname, mask in groups.items():
                            d_seed = np.array([float(nanmean_cols(point[(arm, s)], mask)
                                                     - nanmean_cols(point[(ref, s)], mask)) for s in seeds])
                            bd = np.mean([nanmean_cols(boot[(arm, s)], mask) - nanmean_cols(boot[(ref, s)], mask)
                                          for s in seeds], axis=0)
                            ci95, ci90 = interval(bd, 2.5, 97.5), interval(bd, 5, 95)
                            bv = bd[~np.isnan(bd)]
                            # two-sided bootstrap p (for the A-rep Holm family): 2 x the smaller tail
                            p2 = (float(min(1.0, 2 * (1 + min(int((bv <= 0).sum()), int((bv >= 0).sum()))) / (bv.size + 1)))
                                  if bv.size else np.nan)
                            d = float(np.mean(d_seed))
                            t_lo, t_hi = seed_interval(d_seed)
                            pair_rows.append({"checkpoint": ck, "loss": loss, "level": level, "pair": f"{arm} - {ref}",
                                              "arm": arm, "ref": ref, "group": gname, "n_species": int(mask.sum()),
                                              "n_seeds": len(seeds), "diff": d, "ci95_lo": ci95[0], "ci95_hi": ci95[1],
                                              "ci90_lo": ci90[0], "ci90_hi": ci90[1],
                                              "seeds_pos": int((d_seed > 0).sum()),
                                              "sd_seeds": float(np.std(d_seed, ddof=1)) if len(seeds) > 1 else np.nan,
                                              "seed_t95_lo": t_lo, "seed_t95_hi": t_hi,
                                              "p_boot_two_sided": p2})
                        if level == "bag":
                            d_sp = np.mean([point[(arm, s)] - point[(ref, s)] for s in seeds], axis=0)
                            b_sp = np.mean([boot[(arm, s)] - boot[(ref, s)] for s in seeds], axis=0)
                            for k, sp in enumerate(species):
                                lo, hi = interval(b_sp[:, k], 2.5, 97.5)
                                sp_rows.append({"checkpoint": ck, "loss": loss, "pair": f"{arm} - {ref}", "species": sp,
                                                "planted": sp in set(planted), "n_pos": int(Y_bag[:, k].sum()),
                                                "ap_ref": float(np.mean([point[(ref, s)][k] for s in seeds])),
                                                "d_ap": float(d_sp[k]), "ci95_lo": lo, "ci95_hi": hi})
    return pd.DataFrame(arm_rows), pd.DataFrame(pair_rows), pd.DataFrame(sp_rows)


# --------------------------------------------------------------------------------------
# threshold metrics at 0.5 (clean validation audio)
# --------------------------------------------------------------------------------------

def table_f1(units: pd.DataFrame, outputs: Mapping[str, Mapping[str, np.ndarray]], Y_bag: np.ndarray,
             species: Sequence[str], planted: Sequence[str], cfg: Mapping[str, Any], checkpoints: Sequence[str]
             ) -> pd.DataFrame:
    groups = species_groups(Y_bag, species, planted, int(cfg["eval"]["min_pos"]))
    pl = np.array([s in set(planted) for s in species])
    thr = float(cfg["eval"]["threshold"])
    Y = Y_bag.astype(bool)
    rows = []
    for ck in checkpoints:
        for (loss, arm), g in units.groupby(["loss", "arm"], sort=False):
            per_seed = []
            for lab in g["label"]:
                P = sigmoid(outputs[lab][f"{ck}__clean__bag"]) >= thr
                tp, fp, fn = (P & Y).sum(0), (P & ~Y).sum(0), (~P & Y).sum(0)
                den = 2 * tp + fp + fn
                f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)
                rec = np.where(Y.sum(0) > 0, tp / np.maximum(Y.sum(0), 1), np.nan)
                keep = groups["cmAP5"]
                per_seed.append({
                    "micro_f1": 2 * tp.sum() / max(1, 2 * tp.sum() + fp.sum() + fn.sum()),
                    "macro_f1_5": float(f1[keep].mean()) if keep.any() else np.nan,
                    "recall_planted5": float(nanmean_cols(rec, groups["cmAP5_planted"])),
                    "recall_nonplanted5": float(nanmean_cols(rec, groups["cmAP5_nonplanted"])),
                    "fpr_planted": fp[pl].sum() / max(1, (~Y[:, pl]).sum()),
                    "fpr_nonplanted": fp[~pl].sum() / max(1, (~Y[:, ~pl]).sum())})
            df = pd.DataFrame(per_seed)
            row = {"checkpoint": ck, "loss": loss, "arm": arm, "n_seeds": len(df)}
            for c in df.columns:
                row[c] = float(df[c].mean())
                row[c + "_sd"] = float(df[c].std(ddof=0))
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# (b) cue injection
# --------------------------------------------------------------------------------------

def calibrated_thresholds(p_clean: np.ndarray, Y: np.ndarray, fpr_ref: np.ndarray) -> np.ndarray:
    """Per species: threshold t such that `p > t` flags at most round(fpr_ref * n_neg) negative recordings
    on clean validation audio (t = the (m+1)-th largest negative probability)."""
    K = Y.shape[1]
    t = np.zeros(K)
    for k in range(K):
        neg = np.sort(p_clean[~Y[:, k], k])[::-1]
        m = int(round(float(fpr_ref[k]) * neg.size))
        t[k] = -np.inf if m >= neg.size else neg[m]
    return t


def injection_unit(z: Mapping[str, np.ndarray], zref: Mapping[str, np.ndarray], ck: str, inj: str, Y: np.ndarray,
                   pl: np.ndarray, keep: np.ndarray, thr: float) -> Dict[str, np.ndarray]:
    """Per-recording sufficient statistics of one head for one injection level.
    z: outputs of the head; zref: outputs of the bm10 head with the same loss and seed."""
    lc, li = z[f"{ck}__clean__bag"].astype(np.float64), z[f"{ck}__{inj}__bag"].astype(np.float64)
    pc, pi = sigmoid(lc), sigmoid(li)
    out: Dict[str, np.ndarray] = {}
    fpr_ref = np.array([(sigmoid(zref[f"{ck}__clean__bag"][~Y[:, k], k]) >= thr).mean() if (~Y[:, k]).any() else 0.0
                        for k in range(Y.shape[1])])
    t_cal = calibrated_thresholds(pc, Y, fpr_ref)
    for gname, m in (("pl", pl), ("np", ~pl)):
        out[f"dlogit_{gname}"] = (li - lc)[:, m].mean(1)
        out[f"dprob_{gname}"] = (pi - pc)[:, m].mean(1)
        neg = ~Y[:, m]
        out[f"nneg_{gname}"] = neg.sum(1).astype(np.float64)
        out[f"fp05_clean_{gname}"] = ((pc[:, m] >= thr) & neg).sum(1).astype(np.float64)
        out[f"fp05_inj_{gname}"] = ((pi[:, m] >= thr) & neg).sum(1).astype(np.float64)
        out[f"fpcal_clean_{gname}"] = ((pc[:, m] > t_cal[m]) & neg).sum(1).astype(np.float64)
        out[f"fpcal_inj_{gname}"] = ((pi[:, m] > t_cal[m]) & neg).sum(1).astype(np.float64)
        mk = m & keep
        pos = Y[:, mk]
        out[f"npos_{gname}"] = pos.sum(1).astype(np.float64)
        out[f"tp05_clean_{gname}"] = ((pc[:, mk] >= thr) & pos).sum(1).astype(np.float64)
        out[f"tp05_inj_{gname}"] = ((pi[:, mk] >= thr) & pos).sum(1).astype(np.float64)
    return out


def _ratio_stats(stats: List[Dict[str, np.ndarray]], C: np.ndarray, num_a: str, num_b: Optional[str], den: Optional[str]
                 ) -> Tuple[float, float, float]:
    """mean over seeds of (sum num_a - sum num_b) / sum den (den None: mean per recording), with a 95 %
    bootstrap interval; C [B, N] holds how often each recording occurs in each resample."""
    n = C.shape[1]

    def one(w: Optional[np.ndarray]) -> np.ndarray:
        vals = []
        for s in stats:
            a = s[num_a] - (s[num_b] if num_b else 0.0)
            if w is None:
                top, bot = a.sum(), (s[den].sum() if den else float(n))
            else:
                top, bot = w @ a, (w @ s[den] if den else w.sum(1))
            vals.append(top / np.where(bot > 0, bot, np.nan))
        return np.mean(vals, axis=0)

    lo, hi = interval(np.asarray(one(C), dtype=np.float64), 2.5, 97.5)
    return float(one(None)), lo, hi


def table_b(units: pd.DataFrame, outputs: Mapping[str, Mapping[str, np.ndarray]], Y_bag: np.ndarray,
            species: Sequence[str], planted: Sequence[str], cfg: Mapping[str, Any], checkpoints: Sequence[str],
            injections: Mapping[str, float], boot_idx: np.ndarray, ref_arm: str = "bm10") -> pd.DataFrame:
    Y = Y_bag.astype(bool)
    N = Y.shape[0]
    pl = np.array([s in set(planted) for s in species])
    keep = Y.sum(0) >= int(cfg["eval"]["min_pos"])
    thr = float(cfg["eval"]["threshold"])
    C = np.stack([np.bincount(ix, minlength=N) for ix in boot_idx]).astype(np.float64)
    rows = []
    for ck in checkpoints:
        for loss, g in units.groupby("loss", sort=False):
            ref = {int(r.seed): r.label for r in g[g["arm"] == ref_arm].itertuples()}
            for arm, ga in g.groupby("arm", sort=False):
                for inj, level in injections.items():
                    stats = [injection_unit(outputs[r.label], outputs[ref[int(r.seed)]], ck, inj, Y, pl, keep, thr)
                             for r in ga.itertuples() if int(r.seed) in ref]
                    if not stats:
                        continue
                    row: Dict[str, Any] = {"checkpoint": ck, "loss": loss, "head_arm": arm, "injection_db": level,
                                           "n_seeds": len(stats)}
                    for gname in ("pl", "np"):
                        for q, (a, b, d) in {"dlogit": (f"dlogit_{gname}", None, None),
                                             "dprob": (f"dprob_{gname}", None, None),
                                             "dfpr05": (f"fp05_inj_{gname}", f"fp05_clean_{gname}", f"nneg_{gname}"),
                                             "dfprcal": (f"fpcal_inj_{gname}", f"fpcal_clean_{gname}", f"nneg_{gname}"),
                                             "dtpr05": (f"tp05_inj_{gname}", f"tp05_clean_{gname}", f"npos_{gname}"),
                                             "fpr05_clean": (f"fp05_clean_{gname}", None, f"nneg_{gname}"),
                                             "fprcal_clean": (f"fpcal_clean_{gname}", None, f"nneg_{gname}"),
                                             }.items():
                            v, lo, hi = _ratio_stats(stats, C, a, b, d)
                            row[f"{q}_{gname}"], row[f"{q}_{gname}_lo"], row[f"{q}_{gname}_hi"] = v, lo, hi
                    # contrast planted - non-planted of the mean logit change
                    con = [dict(s, dlogit_con=s["dlogit_pl"] - s["dlogit_np"]) for s in stats]
                    v, lo, hi = _ratio_stats(con, C, "dlogit_con", None, None)
                    row["dlogit_contrast"], row["dlogit_contrast_lo"], row["dlogit_contrast_hi"] = v, lo, hi
                    rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Markdown
# --------------------------------------------------------------------------------------

def f(x: float, nd: int = 3, sign: bool = False) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def ci(v: float, lo: float, hi: float, nd: int = 3) -> str:
    return f"{f(v, nd, True)} [{f(lo, nd, True)}, {f(hi, nd, True)}]"


# Front-end facts that change how an encoder's tables are read (checked against the model files used for the runs).
ENCODER_NOTES = {
    "biolingual": "BioLingual (CLAP feature extractor, `preprocessor_config.json` of the model copy used: "
                  "frequency_min 50 Hz, frequency_max 14,000 Hz, 64 mel bands at 48 kHz) sees nothing above 14 kHz. "
                  "Consequences: only the 11.5-14 kHz part of the planted 11.5-14.5 kHz band reaches the encoder, "
                  "and the `lp14` arm removes almost nothing the encoder sees, so `lp14` acts like a second null "
                  "control here, not as a dose point.",
}


def encoder_notes(encoder: str, info: Mapping[str, Any]) -> List[str]:
    out: List[str] = []
    if info.get("plant_band_above_nyquist"):
        sr = int(info.get("encoder_sample_rate", 0))
        lo, hi = info.get("plant_band_hz", [11500, 14500])
        out.append(f"No planted control for this encoder: its input is {sr / 1000:g} kHz, so its Nyquist frequency "
                   f"({sr / 2000:g} kHz) lies below the planted {lo / 1000:g}-{hi / 1000:g} kHz band. A planted band "
                   "cannot reach the encoder, so the plant arms and the cue-injection test (b) were left out by "
                   "design (`plant_band_above_nyquist` in pre.json), not because they failed. For the same reason "
                   "every filter arm (`bm10`, `lp12`, `lp14`, `null`, `bl22`) removes only content the encoder "
                   "never sees: up to resampling differences all arms present the same audio, which makes this "
                   "encoder a structural negative control for the natural-band comparison.")
    if encoder in ENCODER_NOTES:
        out.append(ENCODER_NOTES[encoder])
    return out


def write_markdown(path: Path, encoder: str, info: Mapping[str, Any], arm_df: pd.DataFrame, pair_df: pd.DataFrame,
                   f1_df: pd.DataFrame, b_df: pd.DataFrame, disp_df: Optional[pd.DataFrame],
                   probe_df: Optional[pd.DataFrame], level_df: Optional[pd.DataFrame], cfg: Mapping[str, Any]) -> None:
    ev = cfg["eval"]
    L: List[str] = [f"## Encoder: {encoder}", "",
                    f"Validation recordings: {info['n_val']} (AnuraSet validation split of pamwsl, raw one-minute files; "
                    f"the test split was never opened). FNJV training recordings: {info['n_train']} "
                    f"({info['n_train_planted']} of planted species). Species with >= {ev['min_pos']} positive "
                    f"validation recordings: {', '.join(info['keep_species'])} (planted among them: "
                    f"{', '.join(info['keep_planted']) or 'none'}). Heads: {info['n_units']} "
                    f"(arms x losses x seeds {info['seeds']}).", ""]
    notes = encoder_notes(encoder, info)
    if notes:
        L += ["**Notes on this encoder's front end**", ""] + [f"- {n}" for n in notes] + [""]
    for ck in info["checkpoints"]:
        tag = "primary: best_micro (best validation bag micro-F1)" if ck == "best_micro" else "sensitivity: last epoch"
        L += [f"### (a) Unmodified validation audio, checkpoint `{ck}` ({tag})", ""]
        for loss in info["losses"]:
            L += [f"**Loss {loss}: every arm (mean over seeds; sd over seeds in brackets)**", "",
                  "| Arm | bag cmAP5 | planted | non-planted | macro AP (all) | bag AUROC5 | segment cmAP5 | "
                  "micro-F1@0.5 | recall@0.5 planted | recall@0.5 non-planted | FPR@0.5 planted | FPR@0.5 non-planted |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
            a = arm_df[(arm_df.checkpoint == ck) & (arm_df.loss == loss)]
            fr = f1_df[(f1_df.checkpoint == ck) & (f1_df.loss == loss)].set_index("arm")
            for arm in list(dict.fromkeys(a["arm"])):
                def g(level: str, group: str) -> str:
                    r = a[(a.arm == arm) & (a.level == level) & (a.group == group)]
                    return f"{f(r['mean'].iloc[0])} ({f(r['sd_seeds'].iloc[0])})" if len(r) else "n/a"
                x = fr.loc[arm]
                L.append(f"| {arm} | {g('bag', 'cmAP5')} | {g('bag', 'cmAP5_planted')} | {g('bag', 'cmAP5_nonplanted')} | "
                         f"{g('bag', 'macroAP_all')} | {g('bag_auroc', 'cmAP5')} | {g('segment', 'cmAP5')} | "
                         f"{f(x.micro_f1)} | {f(x.recall_planted5)} | {f(x.recall_nonplanted5)} | "
                         f"{f(x.fpr_planted, 4)} | {f(x.fpr_nonplanted, 4)} |")
            L.append("")
            for ref in ev["references"]:
                p = pair_df[(pair_df.checkpoint == ck) & (pair_df.loss == loss) & (pair_df.ref == ref)]
                if p.empty:
                    continue
                L += [f"**Loss {loss}: paired differences vs `{ref}` (mean over seeds [95 % bootstrap interval])**", "",
                      "| Pair | bag cmAP5 | seed-only 95 % interval | seeds > 0 | "
                      "bag cmAP5 planted | bag cmAP5 non-planted | macro AP (all) | bag AUROC5 | segment cmAP5 | "
                      "segment planted | segment non-planted |", "|---|---|---|---|---|---|---|---|---|---|---|"]
                for pair in list(dict.fromkeys(p["pair"])):
                    def h(level: str, group: str) -> str:
                        r = p[(p.pair == pair) & (p.level == level) & (p.group == group)]
                        return ci(r["diff"].iloc[0], r["ci95_lo"].iloc[0], r["ci95_hi"].iloc[0]) if len(r) else "n/a"
                    r0 = p[(p.pair == pair) & (p.level == "bag") & (p.group == "cmAP5")].iloc[0]
                    L.append(f"| {pair} | {h('bag', 'cmAP5')} | [{f(r0.seed_t95_lo, 3, True)}, {f(r0.seed_t95_hi, 3, True)}] | "
                             f"{r0.seeds_pos}/{r0.n_seeds} | "
                             f"{h('bag', 'cmAP5_planted')} | {h('bag', 'cmAP5_nonplanted')} | {h('bag', 'macroAP_all')} | "
                             f"{h('bag_auroc', 'cmAP5')} | {h('segment', 'cmAP5')} | {h('segment', 'cmAP5_planted')} | "
                             f"{h('segment', 'cmAP5_nonplanted')} |")
                L.append("")
    L += ["Definitions (a). AP per species = average precision of the head's score over validation recordings (bag: "
          "bag logit against the union of the recording's strong labels; segment: instance logit of every 3 s window "
          "against 'any event of the species overlaps the window'). cmAP5 = mean AP over the species with >= "
          f"{ev['min_pos']} positive validation recordings (the same species set at bag and segment level); 'planted' / "
          "'non-planted' restrict that set; macro AP (all) = mean over all species with >= 1 positive; AUROC5 likewise. "
          "A difference is computed per seed between two heads with the same loss and seed and averaged over seeds; "
          f"the interval is the 2.5-97.5 percentile range over {ev['bootstrap']} resamples of validation recordings "
          "(the same resamples for every arm; for segments all windows of a drawn recording), seeds averaged inside "
          "each resample; a species without positives in a resample is left out of that resample's mean. 'seeds > 0' "
          "counts seeds with a positive difference. The bootstrap interval covers the sampling of validation "
          "recordings, not the training-seed variation. 'seed-only 95 % "
          "interval' = t interval of the mean paired difference over the training seeds on the fixed validation set; a "
          "difference is robust only if both intervals exclude 0. Intervals condition on the fixed FNJV training sample. Recall / FPR at 0.5: recall "
          "= macro over the kept species of the group; FPR = flagged negative (recording, species) outputs / all "
          "negative outputs of the group (all species of the group).", ""]

    for ck in ([] if b_df is None or b_df.empty else info["checkpoints"]):
        L += [f"### (b) Cue injection on validation audio, checkpoint `{ck}`", ""]
        for loss in info["losses"]:
            b = b_df[(b_df.checkpoint == ck) & (b_df.loss == loss)]
            # markdown: plant heads at their own level, cue-naive heads at every level (all rows are in the CSV)
            own = {a: float(s["level_db"]) for a, s in cfg["arms"].items() if s.get("kind") == "plant"}
            b = b[[own.get(a, lv) == lv for a, lv in zip(b["head_arm"], b["injection_db"])]]
            b = b[b["head_arm"].isin(list(own) + ["bm10", "full", "null"])].sort_values(
                ["injection_db", "head_arm"], kind="stable")
            if b.empty:
                continue
            L += [f"**Loss {loss}** (change = validation audio with the planted band at level L minus the same audio "
                  "unmodified; mean over seeds [95 % bootstrap interval])", "",
                  "| Head trained on | L (dB) | d logit planted outputs | d logit non-planted outputs | contrast (pl - np) | "
                  "d prob planted | d prob non-planted | d FPR@0.5 planted | d FPR@0.5 non-planted | "
                  "d FPR@cal planted | d FPR@cal non-planted | d TPR@0.5 planted | d TPR@0.5 non-planted |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for r in b.itertuples():
                L.append(f"| {r.head_arm} | {r.injection_db:g} | {ci(r.dlogit_pl, r.dlogit_pl_lo, r.dlogit_pl_hi, 2)} | "
                         f"{ci(r.dlogit_np, r.dlogit_np_lo, r.dlogit_np_hi, 2)} | "
                         f"{ci(r.dlogit_contrast, r.dlogit_contrast_lo, r.dlogit_contrast_hi, 2)} | "
                         f"{ci(r.dprob_pl, r.dprob_pl_lo, r.dprob_pl_hi)} | {ci(r.dprob_np, r.dprob_np_lo, r.dprob_np_hi)} | "
                         f"{ci(r.dfpr05_pl, r.dfpr05_pl_lo, r.dfpr05_pl_hi)} | {ci(r.dfpr05_np, r.dfpr05_np_lo, r.dfpr05_np_hi)} | "
                         f"{ci(r.dfprcal_pl, r.dfprcal_pl_lo, r.dfprcal_pl_hi)} | {ci(r.dfprcal_np, r.dfprcal_np_lo, r.dfprcal_np_hi)} | "
                         f"{ci(r.dtpr05_pl, r.dtpr05_pl_lo, r.dtpr05_pl_hi)} | {ci(r.dtpr05_np, r.dtpr05_np_lo, r.dtpr05_np_hi)} |")
            L.append("")
    L += ["Definitions (b). For every head and level L the validation recordings are embedded twice: unmodified and "
          "with band-limited Gaussian noise (planted band) added to EVERY recording at L dB relative to that "
          "recording's 1-10 kHz RMS. d logit = mean over recordings and over the outputs of the group (planted species "
          "outputs / non-planted species outputs, all species of the group) of bag logit(injected) - bag logit(clean); "
          "d prob the same for sigmoid(bag logit). Bag logits are clipped to +-13.8 by the model (probability clamp "
          "1e-6). FPR = flagged negative (recording, species) outputs / all negative outputs of the group; '@0.5' uses "
          "probability >= 0.5; '@cal' uses, per species, the threshold at which THIS head flags on clean validation "
          "audio as many negative recordings as the bm10 head with the same loss and seed flags at 0.5 (thresholds are "
          "fixed on the full validation set, not re-estimated inside the bootstrap). TPR = detected positive outputs / "
          f"positive outputs, species with >= {ev['min_pos']} positives. Interval: bootstrap over validation recordings, "
          "seeds averaged inside. A head that learnt 'planted band => planted species' shows a positive d logit on "
          "planted outputs and a negative one on non-planted outputs; rows for `bm10`, `full`, `null` heads show the "
          "response of heads that never saw the planted cue. Shown: each plant head at its own level and the three "
          "cue-naive heads at every level; all head x level combinations are in b_injection.csv.", ""]

    if level_df is not None and not level_df.empty:
        L += ["### Signal-level check of the arms (dB re the 1-10 kHz power of the same file; median [10th, 90th "
              "percentile] over recordings)", "",
              "| Audio | n | planted band 11.5-14.5 kHz | 11-16 kHz | 10-11 kHz |", "|---|---|---|---|---|"]
        for r in level_df.itertuples():
            L.append(f"| {r.cache} | {r.n} | {r.plantband} | {r.b11_16k} | {r.b10_11k} |")
        L += ["", "Band power by Welch (Hann, 4096 samples, 50 % overlap) on the signal handed to the encoder, at "
              f"the encoder's input rate ({int(info.get('encoder_sample_rate', 0)) / 1000:g} kHz; bands are capped at "
              "its Nyquist frequency, and a band wholly above it is written 'above Nyquist'). `full_measure_*` = "
              "unprocessed audio (FNJV by species group, and validation recordings).", ""]

    if disp_df is not None and not disp_df.empty:
        L += ["### (c) Manipulation check: embedding displacement per recording", "",
              "| Comparison | recordings | row-count mismatches | cosine distance mean | median | 95th pct | "
              "L2 mean | relative L2 mean | ratio to `null` (cosine mean) |", "|---|---|---|---|---|---|---|---|---|"]
        for r in disp_df.itertuples():
            L.append(f"| {r.comparison} | {r.n} | {r.row_mismatch} | {r.cos_mean:.5f} | {r.cos_median:.5f} | "
                     f"{r.cos_p95:.5f} | {r.l2_mean:.4f} | {r.rel_l2_mean:.4f} | {f(r.ratio_to_null, 1)} |")
        L += ["", "Definitions (c). For each recording: windows are paired by index (the first min(rows) windows when "
              "the two caches differ in row count; such recordings are counted), cosine distance = 1 - cos(e_a, e_b) "
              "and L2 = ||e_a - e_b|| averaged over its windows; relative L2 = L2 / mean ||e_a||. The table gives the "
              "mean, median and 95th percentile over recordings. `full vs null` must be near zero for the arm "
              "comparison to be valid; 'ratio to null' divides the cosine mean by that of `full vs null`.", ""]

    if probe_df is not None and not probe_df.empty:
        L += ["### (d) Encoded check: cross-validated linear probes", "",
              "| Probe | recordings | windows | AUROC (sd over folds) | balanced accuracy (sd) |", "|---|---|---|---|---|"]
        for r in probe_df.itertuples():
            L.append(f"| {r.probe} | {r.n_recordings} | {r.n_windows} | {r.auroc_mean:.3f} ({r.auroc_sd:.3f}) | "
                     f"{r.bal_acc_mean:.3f} ({r.bal_acc_sd:.3f}) |")
        ch = cfg["checks"]
        L += ["", f"Definitions (d). Logistic regression (C = {ch['probe_C']}) on standardised window embeddings, at most "
              f"{ch['probe_max_windows_per_recording']} windows per recording version (fixed random draw), "
              f"{ch['probe_folds']}-fold GroupKFold by recording, so both versions of a recording are always in the same "
              "fold. `A_vs_B` probes label the version of the SAME recordings (cue-only contrasts): `fnjv_full_vs_*` on "
              "all FNJV training recordings; `cue_fnjv_L` = planted-species FNJV recordings with the planted band at L "
              "vs their bm10 version; `cue_val_L` = validation recordings with vs without the planted band. "
              "`planted_vs_not_L` is the probe as literally specified (FNJV recordings of the plant arm, label = "
              "planted species); it is confounded with species identity, so `planted_vs_not_bm10` (same labels, no "
              "planted band) is its baseline. Chance = 0.5.", ""]
    Path(path).write_text("\n".join(L), encoding="utf-8")
