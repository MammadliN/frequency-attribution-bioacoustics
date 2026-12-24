#!/usr/bin/env python
"""Agreement of masking and removal for donors inside and outside the training files (scores of masking_folds.py).

REDUCE  per input, classifier, output and score rule (K1, K2, K4): importance of band H from the 500 masks and from the two
        mask halves (first partition of split_half.py), effect of removing H, effect of adding H to the clean recording
STATS   the 369 donor outputs of the paper. For a donor of fold f, the classifier that omits f has trained on no file of its
        recordist group ("withheld") and the four others have trained on the file ("seen"). Correlations are computed for
        one classifier at a time; the four seen values are averaged, so both conditions rest on single classifiers with ten
        seeds. With equal training counts ("count") only classifiers whose training list holds the donor file are seen:
        twelve sets take one of them per output, each equally often; outputs without one are left out.
        "fold, common" = the fold classifiers on the outputs of the count comparison.
Statistics for full, bm10 and full - bm10: r (masking, removal), rw (r without species means), halves (mask half 1, half
2), gap = halves - r, mean and median absolute difference, means and SDs. Intervals: 2,000 draws of recipients (rec), and of
recipients together with donor files (file) or recordist groups (group), as in within_species.py.

usage: masking_folds_analyze.py --model birdnet|perch2n [--stage ALL|REDUCE|STATS] [--workers n]"""
from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "common")]
import masking as T  # noqa: E402
import tp_common as X  # noqa: E402
from masking_folds import O  # noqa: E402
from masking_noclip import FLOOR  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RULES, B, SETS = ("K1", "K2", "K4"), 2000, 12
_p = np.sort(np.random.default_rng(20261222).permutation(250)[:125])       # antithetic pairs stay together
HALF1 = np.r_[_p, _p + 250]
HALF2 = np.setdiff1d(np.arange(500), HALF1)
BAND_H = np.arange(20, 32)


def inputs(enc: str):
    """(recipients, index of the recipient per input, donor round per input) in the order of masking.py's arrays."""
    q = np.load(X.OUT / "masking_heldout" / f"qarrays_{enc}_recording.npz")
    keys = q["keys"].astype(str)
    rec = list(dict.fromkeys(keys))
    return rec, np.array([rec.index(k) for k in keys]), q["rounds"].astype(int)


def reduce_one(t):
    enc, i, key, r, M = t
    z = np.load(O / enc / "scores" / f"{key}__r{r}.npz")
    M = M.astype(float)
    P = [(np.linalg.pinv(np.column_stack([np.ones(len(h)), M[h]]))[1:][BAND_H].sum(0), h)
         for h in (np.arange(500), HALF1, HALF2)]
    out = np.empty((3, 5, 3300), np.float32)
    for a, rule in enumerate(RULES):
        Y = z["K4" if rule == "K4" else "K2"].astype(np.float64)
        Y = np.clip(Y, FLOOR, -FLOOR) if rule == "K1" else Y
        out[a] = [*(w @ Y[3:][h] for w, h in P), Y[0] - Y[1], Y[0] - Y[2]]
    return i, out, float(z["stored_max_abs_diff"])


def reduce_(enc: str, workers: int) -> None:
    rec, ri, rd = inputs(enc)
    M = np.load(X.OUT / "context_size" / f"Z_{enc}.npz")["M"]
    R, diff = np.empty((500, 3, 5, 3300), np.float32), np.empty(500)
    with Pool(workers) as pool:
        for i, o, d in pool.imap_unordered(reduce_one, [(enc, i, rec[ri[i]], int(rd[i]), M[ri[i]]) for i in range(500)], 4):
            R[i], diff[i] = o, d
    assert np.isfinite(R).all()
    X.atomic_npz(O / f"reduced_{enc}.npz", R=R.reshape(500, 3, 5, 220, 15), stored_max_abs_diff=diff)
    print(enc, "largest difference to the stored scores", diff.max())


def pear(w, x, y, d=None):
    """Weighted Pearson correlation per row of w; d = species index: after removing the weighted species means."""
    xy, xx, yy = w @ (x * y), w @ (x * x), w @ (y * y)
    with np.errstate(all="ignore"):
        for g in ([np.ones(len(x), bool)] if d is None else [d == c for c in np.unique(d)]):
            n, a, b = w[:, g].sum(1), w[:, g] @ x[g], w[:, g] @ y[g]
            xy = xy - np.where(n > 0, a * b / n, 0)
            xx = xx - np.where(n > 0, a * a / n, 0)
            yy = yy - np.where(n > 0, b * b / n, 0)
        return xy / np.sqrt(xx * yy)


def wmedian(w, x):
    o = np.argsort(x)
    c = np.cumsum(w[:, o], 1)
    return x[o][(c >= c[:, -1:] / 2).argmax(1)]


def wsd(w, x):
    s = w.sum(1)
    return np.sqrt(np.maximum(w @ x ** 2 / s - (w @ x / s) ** 2, 0))


def summary(w, V, d):
    """Every statistic per row of w, averaged over the classifiers. V = [output, classifier, quantity]."""
    n, s = V.shape[1], w.sum(1)
    F, h1, h2, A = (V[:, :, j] for j in range(4))
    mean = lambda fn: np.mean([fn(j) for j in range(n)], 0)  # noqa: E731
    o = {"r": mean(lambda j: pear(w, F[:, j], A[:, j])), "rw": mean(lambda j: pear(w, F[:, j], A[:, j], d)),
         "halves": mean(lambda j: pear(w, h1[:, j], h2[:, j])), "mean_e": mean(lambda j: w @ (F - A)[:, j] / s),
         "med_abs_e": mean(lambda j: wmedian(w, np.abs((F - A)[:, j]))), "mean_F": mean(lambda j: w @ F[:, j] / s),
         "mean_A": mean(lambda j: w @ A[:, j] / s), "sd_F": mean(lambda j: wsd(w, F[:, j])),
         "sd_A": mean(lambda j: wsd(w, A[:, j]))}
    o["gap"] = o["halves"] - o["r"]
    return o


def stats(enc: str) -> None:
    rec, ri, rd = inputs(enc)
    z = np.load(O / f"reduced_{enc}.npz")
    R, meta = z["R"].astype(float), json.loads((O / enc / "heads.json").read_text())
    don = X.donors("heldout", T.ROUNDS).set_index(["key", "round"])
    dk = np.array([don.loc[(rec[i], r), "donor_key"] for i, r in zip(ri, rd)])
    folds = pd.read_csv(X.RUNS / "dev_rev" / enc / "pre" / "folds.csv", dtype=str, keep_default_na=False).set_index("key")
    fold, group = folds["fold"].astype(int).loc[dk].to_numpy(), folds["recordist"].loc[dk].to_numpy()
    v = np.load(X.OUT / "band_combinations" / f"values_{enc}.npz")
    io, d = v["io"], v["dsi"][v["io"]]                      # the donor outputs and their species
    N = len(io)
    assert N == 369
    fo, me = fold[io], np.arange(N)

    lists = {k: set(x) for k, x in json.loads((O / enc / "training_lists.json").read_text()).items()}
    for k, f in zip(dk[io], fo):                            # withheld and seen as read from the training lists
        assert all((k in lists[f"fold|{g}"]) == (g != f) for g in range(5)) and k not in lists[f"count|{f}"]
    seen = [[(f + j) % 5 for j in range(1, 5) if k in lists[f"count|{(f + j) % 5}"]] for k, f in zip(dk[io], fo)]
    some = np.array([len(s) > 0 for s in seen])
    slot = np.array([[s[j % len(s)] if s else 0 for j in range(SETS)] for s in seen])

    files, fi = np.unique(dk, return_inverse=True)
    groups, gi = np.unique(group, return_inverse=True)
    rng = np.random.default_rng(20261223)
    mult = lambda m: np.stack([np.bincount(rng.integers(0, m, m), minlength=m) for _ in range(B)]).astype(float)  # noqa: E731
    W0 = X.boot_weights(len(rec), B, 20261121)[:, ri]
    W = {"rec": W0, "file": W0 * mult(len(files))[:, fi], "group": W0 * mult(len(groups))[:, gi]}
    W = {k: np.vstack([np.ones(N), w[:, io]]) for k, w in W.items()}                       # first row = all outputs once
    print(enc, len(files), "donor files,", len(groups), "groups; outputs per fold", np.bincount(fo),
          "; seen classifiers with equal counts per output", np.bincount([len(s) for s in seen], minlength=5))

    def donor_output(rule, name, arm, f):
        ix = [i for i, h in enumerate(meta) if (h["set"], h["arm"], h["fold"]) == (name, arm, f)]
        assert len(ix) == 10
        return R[io, rule][:, :, ix].mean(2)[me, :, d]      # seed mean; [output, quantity]

    rows, units = [], []
    for a, rule in enumerate(RULES):
        C = {}
        for arm in ("full", "bm10"):
            C["all files", arm] = donor_output(a, "base", arm, -1)[:, None]
            for name in ("fold", "count"):
                G = np.stack([donor_output(a, name, arm, f) for f in range(5)], 1)
                C[f"{name}|withheld", arm] = G[me, fo][:, None]
                pick = np.stack([(fo + j) % 5 for j in range(1, 5)], 1) if name == "fold" else slot
                C[f"{name}|seen", arm] = G[me[:, None], pick]
            for c in ("seen", "withheld"):
                C[f"fold, common|{c}", arm] = C[f"fold|{c}", arm]
        res = {}
        for c in ("all files", "fold|seen", "fold|withheld", "fold, common|seen", "fold, common|withheld", "count|seen",
                  "count|withheld"):
            use = some if c.startswith(("fold,", "count")) else np.ones(N, bool)
            for arm, V in (("full", C[c, "full"]), ("bm10", C[c, "bm10"]), ("full-bm10", C[c, "full"] - C[c, "bm10"])):
                V = V[use]
                res[c, arm] = {k: summary(w[:, use], V, d[use]) for k, w in W.items()}
                if arm == "full-bm10":
                    m, n = V.shape[:2]
                    at = lambda x: np.asarray(x)[io][use].repeat(n)  # noqa: E731
                    units.append(pd.DataFrame(dict(
                        encoder=enc, rule=rule, classifiers=c, unit=np.flatnonzero(use).repeat(n),
                        classifier=np.tile(np.arange(n), m), recipient=at(np.array(rec)[ri]), round=at(rd), donor=at(dk),
                        group=at(group), species=np.array(X.anura15())[d[use]].repeat(n),
                        **{q: V[:, :, j].ravel() for j, q in enumerate(("F", "half1", "half2", "A", "I"))})))
        for s in ("fold", "fold, common", "count"):
            for arm in ("full", "bm10", "full-bm10"):
                x, y = res[f"{s}|withheld", arm], res[f"{s}|seen", arm]
                res[f"{s}|withheld-seen", arm] = {k: {m: x[k][m] - y[k][m] for m in x[k]} for k in W}
        for (c, arm), o in res.items():
            for m in o["rec"]:
                e = dict(encoder=enc, rule=rule, classifiers=c, arm=arm, stat=m, est=float(o["rec"][m][0]))
                for k in W:
                    b = o[k][m][1:]
                    e[f"{k}_lo"], e[f"{k}_hi"] = X.ci(b)
                    e[f"{k}_n"] = int(np.isfinite(b).sum())
                rows.append(e)
    t = pd.DataFrame(rows)
    t.to_csv(O / f"stats_{enc}.csv", index=False)
    pd.concat(units).to_csv(O / f"units_{enc}.csv.gz", index=False)
    pd.set_option("display.width", 250)
    print(t[(t.arm == "full-bm10") & t.stat.isin(["r", "halves", "gap"])].drop(columns=["encoder", "arm"]).round(3)
          .to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(T.FROZEN))
    ap.add_argument("--stage", default="ALL", choices=["ALL", "REDUCE", "STATS"])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.stage in ("ALL", "REDUCE"):
        reduce_(a.model, a.workers)
    if a.stage in ("ALL", "STATS"):
        stats(a.model)
