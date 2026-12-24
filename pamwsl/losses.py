"""Bag-level losses on bag logits [C].

bce          : nn.BCEWithLogitsLoss() (mean over classes)
weighted_bce : BCEWithLogitsLoss(pos_weight); pos_weight = clip(neg / max(pos, 1), 1, 20) per
               class, from the WEAK targets of the training bags
focal        : mean(alpha_t * (1 - p_t)^gamma * BCE), alpha 0.25, gamma 2
asl          : xs_neg = min(1 - p + clip, 1); L = y*log(max(p, 1e-8)) + (1-y)*log(max(xs_neg, 1e-8));
               both terms weighted by (1 - p_t)^(gamma_pos*y + gamma_neg*(1-y)), with
               p_t = p*y + xs_neg*(1-y); loss = mean(-L); gamma_pos 0, gamma_neg 4, clip 0.05
An unknown loss name raises.
"""

from __future__ import annotations

from typing import Callable, Mapping, Optional

import numpy as np
import torch
from torch import nn

LOSS_NAMES = ("bce", "weighted_bce", "focal", "asl")

DEFAULT_PARAMS = {
    "weighted_bce": {"pos_weight_clip_max": 20.0},
    "focal": {"alpha": 0.25, "gamma": 2.0},
    "asl": {"gamma_pos": 0.0, "gamma_neg": 4.0, "clip": 0.05},
}

LossFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def pos_weight_from_targets(weak_targets: np.ndarray, clip_max: float = 20.0) -> torch.Tensor:
    """Positive-class weights computed from the training targets, on a [N, C] float32 weak-target matrix."""
    y = np.asarray(weak_targets, dtype=np.float32)
    if y.size == 0:
        return torch.ones(y.shape[1] if y.ndim == 2 else 0, dtype=torch.float32)
    pos = y.sum(axis=0)
    neg = float(y.shape[0]) - pos
    pos = np.maximum(pos, 1.0)
    raw = np.clip(neg / pos, 1.0, float(clip_max))
    return torch.tensor(raw, dtype=torch.float32)


def focal_loss(alpha: float = 0.25, gamma: float = 2.0) -> LossFn:
    def fn(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
        probs = torch.sigmoid(logits)
        pt = probs * target + (1.0 - probs) * (1.0 - target)
        alpha_factor = alpha * target + (1.0 - alpha) * (1.0 - target)
        modulating = (1.0 - pt) ** gamma
        return (alpha_factor * modulating * bce).mean()

    return fn


def asl_loss(gamma_pos: float = 0.0, gamma_neg: float = 4.0, clip: float = 0.05) -> LossFn:
    def fn(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        xs_pos = torch.sigmoid(logits)
        xs_neg = 1.0 - xs_pos
        if clip > 0:
            xs_neg = torch.clamp(xs_neg + clip, max=1.0)
        eps = 1e-8
        los_pos = target * torch.log(torch.clamp(xs_pos, min=eps))
        los_neg = (1.0 - target) * torch.log(torch.clamp(xs_neg, min=eps))
        if gamma_pos > 0 or gamma_neg > 0:
            pt = xs_pos * target + xs_neg * (1.0 - target)
            one_sided_gamma = gamma_pos * target + gamma_neg * (1.0 - target)
            one_sided_w = torch.pow(1.0 - pt, one_sided_gamma)
            los_pos = los_pos * one_sided_w
            los_neg = los_neg * one_sided_w
        return (-(los_pos + los_neg)).mean()

    return fn


def build_loss(name: str, train_weak_targets: Optional[np.ndarray] = None,
               params: Optional[Mapping[str, Mapping[str, float]]] = None) -> LossFn:
    name = str(name).strip().lower()
    merged = {k: dict(v) for k, v in DEFAULT_PARAMS.items()}
    for k, v in (params or {}).items():
        merged.setdefault(k, {}).update(dict(v))
    if name == "bce":
        criterion = nn.BCEWithLogitsLoss()
        return lambda logits, target: criterion(logits, target)
    if name == "weighted_bce":
        if train_weak_targets is None:
            raise ValueError("weighted_bce needs the training weak-target matrix")
        pw = pos_weight_from_targets(train_weak_targets, merged["weighted_bce"]["pos_weight_clip_max"])
        criterion = nn.BCEWithLogitsLoss(pos_weight=pw)
        return lambda logits, target: criterion(logits, target)
    if name == "focal":
        p = merged["focal"]
        return focal_loss(alpha=float(p["alpha"]), gamma=float(p["gamma"]))
    if name == "asl":
        p = merged["asl"]
        return asl_loss(gamma_pos=float(p["gamma_pos"]), gamma_neg=float(p["gamma_neg"]), clip=float(p["clip"]))
    raise ValueError(f"Unknown loss '{name}' (choose from {LOSS_NAMES})")
