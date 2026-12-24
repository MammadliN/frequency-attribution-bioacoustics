"""Bag- and segment-level metrics.

* threshold 0.5 on sigmoid(bag logit) (bag) or sigmoid(instance logit) (segment), `>=`;
* micro P/R/F1: binary scores over the flattened [N x C] matrices;
* macro P/R/F1: sklearn average='macro' over ALL C columns, zero_division=0, so a class with no
  positives always contributes F1 = 0 (e.g. SCIFUS in the validation set);
* per class: P/R/F1 plus support (positives) and number of predicted positives;
* the error rate 1 - F1 is not reported.
"""

from __future__ import annotations

from typing import Any, Dict, Sequence

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

from .bags import Bag


def multilabel_scores(y_true: np.ndarray, y_pred: np.ndarray, species: Sequence[str]) -> Dict[str, Any]:
    yt = np.asarray(y_true, dtype=np.int32)
    yp = np.asarray(y_pred, dtype=np.int32)
    if yt.shape != yp.shape or yt.ndim != 2 or yt.shape[1] != len(species):
        raise ValueError(f"shape mismatch y_true {yt.shape} y_pred {yp.shape} species {len(species)}")
    flat_t, flat_p = yt.reshape(-1), yp.reshape(-1)
    out: Dict[str, Any] = {
        "n_rows": int(yt.shape[0]),
        "micro_f1": float(f1_score(flat_t, flat_p, zero_division=0)),
        "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
        "micro_precision": float(precision_score(flat_t, flat_p, zero_division=0)),
        "macro_precision": float(precision_score(yt, yp, average="macro", zero_division=0)),
        "micro_recall": float(recall_score(flat_t, flat_p, zero_division=0)),
        "macro_recall": float(recall_score(yt, yp, average="macro", zero_division=0)),
    }
    per_class = {}
    for c, name in enumerate(species):
        t, p = yt[:, c], yp[:, c]
        per_class[name] = {
            "f1": float(f1_score(t, p, zero_division=0)),
            "precision": float(precision_score(t, p, zero_division=0)),
            "recall": float(recall_score(t, p, zero_division=0)),
            "support": int(t.sum()),
            "n_pred": int(p.sum()),
        }
    out["per_class"] = per_class
    return out


def bag_level(bag_probs: np.ndarray, bags: Sequence[Bag], species: Sequence[str],
              threshold: float = 0.5, kind: str = "eval") -> Dict[str, Any]:
    # soft weak targets (label rules) count as positive from 0.5
    y_true = (np.stack([(b.eval_target if kind == "eval" else b.weak_target).numpy() for b in bags]) >= 0.5).astype(np.int32)
    y_pred = (bag_probs >= float(threshold)).astype(np.int32)
    out = multilabel_scores(y_true, y_pred, species)
    out.update(present_scores(y_true, bag_probs, out["per_class"], species))
    return out


def present_scores(y_true: np.ndarray, probs: np.ndarray, per_class: Dict[str, Any],
                   species: Sequence[str]) -> Dict[str, Any]:
    """Additional keys: macro-F1 and macro AP over the classes WITH
    positives in y_true only (n stated), AP tie-aware (sklearn average_precision_score)."""
    from sklearn.metrics import average_precision_score

    present = [i for i in range(len(species)) if int(y_true[:, i].sum()) > 0]
    f1p = [per_class[species[i]]["f1"] for i in present]
    aps = [float(average_precision_score(y_true[:, i], probs[:, i])) for i in present]
    return {"n_present": len(present), "macro_f1_present": float(np.mean(f1p)) if f1p else float("nan"),
            "macro_ap_present": float(np.mean(aps)) if aps else float("nan")}

