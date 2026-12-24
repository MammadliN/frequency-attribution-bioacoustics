"""Training loop.

* model, Adam(lr=3e-4, default betas, no weight decay), then the loss (weighted_bce needs the
  training weak targets);
* every epoch: Python `random.shuffle` of the (persistent) bag list, then one optimizer step
  per bag (batch size 1);
* after every epoch: validation bag metrics (strong-derived targets, threshold 0.5);
* best_micro checkpoint when val bag micro-F1 improves STRICTLY (`>`), i.e. the earliest epoch
  wins ties; best_macro likewise on macro-F1;
* an epoch counts as an improvement if micro OR macro improved; stop when
  epoch >= min_epochs (30) and epochs_without_improvement >= patience (20); at most 50 epochs.
Seeding happens right before model construction (nothing consumes the torch RNG in between).
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Sequence

import numpy as np
import torch
from torch.optim import Adam

from .bags import Bag, target_matrix
from .losses import build_loss
from .metrics import bag_level
from .model import LinearMIL


@dataclass
class TrainConfig:
    epochs: int = 50
    lr: float = 3e-4
    pooling: str = "lin"
    threshold: float = 0.5
    early_stopping: bool = True
    es_min_epochs: int = 30
    es_patience: int = 20
    eval_train_each_epoch: bool = False   # diagnostics only; does not affect training
    save_best_macro: bool = True
    save_last: bool = True
    loss_params: Dict[str, Dict[str, float]] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "TrainConfig":
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(d) - known
        if unknown:
            raise KeyError(f"Unknown TrainConfig keys: {sorted(unknown)}")
        return cls(**dict(d))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Seeds:
    python: int
    numpy: int
    torch: int

    @classmethod
    def same(cls, seed: int) -> "Seeds":
        return cls(int(seed), int(seed), int(seed))

    def to_dict(self) -> Dict[str, int]:
        return asdict(self)


def seed_everything(seeds: Seeds) -> None:
    random.seed(seeds.python)
    np.random.seed(seeds.numpy)
    torch.manual_seed(seeds.torch)


@dataclass
class TrainResult:
    best_micro_epoch: int
    best_micro_val: Dict[str, float]
    best_macro_epoch: int
    best_macro_val: Dict[str, float]
    stop_epoch: int
    early_stopped: bool
    history: List[Dict[str, float]]
    checkpoints: Dict[str, str]
    seconds: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@torch.no_grad()
def _val_pass(model: LinearMIL, bags: Sequence[Bag], criterion) -> tuple:
    model.eval()
    probs, losses = [], []
    for bag in bags:
        bag_logits, _ = model(bag.embeddings)
        losses.append(float(criterion(bag_logits, bag.eval_target).item()))
        probs.append(torch.sigmoid(bag_logits).cpu().numpy())
    return np.asarray(probs, dtype=np.float32), (float(np.mean(losses)) if losses else 0.0)


def train_model(train_bags: Sequence[Bag], val_bags: Sequence[Bag], species: Sequence[str],
                loss_name: str, cfg: TrainConfig, seeds: Seeds, out_dir: Path,
                log: Callable[[str], None] = print) -> TrainResult:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not train_bags or not val_bags:
        raise ValueError("train_model needs non-empty training and validation bags")
    in_dim = int(train_bags[0].embeddings.shape[1])
    for b in list(train_bags) + list(val_bags):
        if int(b.embeddings.shape[1]) != in_dim:
            raise ValueError(f"Inconsistent embedding dim for bag {b.key}")

    seed_everything(seeds)
    model = LinearMIL(in_dim=in_dim, n_classes=len(species), pooling=cfg.pooling)
    optimizer = Adam(model.parameters(), lr=cfg.lr)
    criterion = build_loss(loss_name, target_matrix(train_bags, "weak"), cfg.loss_params)

    order: List[Bag] = list(train_bags)  # shuffled in place every epoch (cumulative)
    ckpt = {"best_micro": str(out_dir / "best_micro.pt")}
    if cfg.save_best_macro:
        ckpt["best_macro"] = str(out_dir / "best_macro.pt")
    if cfg.save_last:
        ckpt["last"] = str(out_dir / "last.pt")

    best_micro, best_macro = -1.0, -1.0
    best_micro_epoch = best_macro_epoch = 0
    best_micro_val: Dict[str, float] = {}
    best_macro_val: Dict[str, float] = {}
    no_improve = 0
    history: List[Dict[str, float]] = []
    early_stopped = False
    t_start = time.perf_counter()
    epoch = 0
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.perf_counter()
        random.shuffle(order)
        model.train()
        total = 0.0
        for bag in order:
            optimizer.zero_grad()
            bag_logits, _ = model(bag.embeddings)
            loss = criterion(bag_logits, bag.weak_target)
            loss.backward()
            optimizer.step()
            total += float(loss.item())
        if not math.isfinite(total):
            raise FloatingPointError(f"non-finite training loss at epoch {epoch}")

        val_probs, val_loss = _val_pass(model, val_bags, criterion)
        val = bag_level(val_probs, val_bags, species, cfg.threshold)
        row = {
            "epoch": epoch,
            "train_loss_mean": total / len(order),
            "val_loss": val_loss,
            "val_micro_f1": val["micro_f1"], "val_macro_f1": val["macro_f1"],
            "val_micro_precision": val["micro_precision"], "val_micro_recall": val["micro_recall"],
            "val_macro_precision": val["macro_precision"], "val_macro_recall": val["macro_recall"],
        }
        if cfg.eval_train_each_epoch:
            tr_probs, tr_loss = _val_pass(model, order, criterion)
            tr = bag_level(tr_probs, order, species, cfg.threshold, kind="weak")
            row.update({"train_eval_loss": tr_loss, "train_micro_f1": tr["micro_f1"], "train_macro_f1": tr["macro_f1"]})

        improved = False
        if val["micro_f1"] > best_micro:
            best_micro, best_micro_epoch = val["micro_f1"], epoch
            best_micro_val = {k: v for k, v in val.items() if k != "per_class"}
            torch.save(model.state_dict(), ckpt["best_micro"])
            improved = True
        if val["macro_f1"] > best_macro:
            best_macro, best_macro_epoch = val["macro_f1"], epoch
            best_macro_val = {k: v for k, v in val.items() if k != "per_class"}
            if cfg.save_best_macro:
                torch.save(model.state_dict(), ckpt["best_macro"])
            improved = True
        no_improve = 0 if improved else no_improve + 1
        row["seconds"] = time.perf_counter() - t0
        history.append(row)
        log(f"epoch {epoch:3d} train_loss={row['train_loss_mean']:.4f} val_loss={val_loss:.4f} "
            f"val_micro={val['micro_f1']:.4f} val_macro={val['macro_f1']:.4f}"
            f"{' *' if improved else ''} ({row['seconds']:.1f}s)")
        if cfg.early_stopping and epoch >= cfg.es_min_epochs and no_improve >= cfg.es_patience:
            early_stopped = True
            log(f"early stopping at epoch {epoch}")
            break

    if cfg.save_last:
        torch.save(model.state_dict(), ckpt["last"])
    return TrainResult(
        best_micro_epoch=best_micro_epoch, best_micro_val=best_micro_val,
        best_macro_epoch=best_macro_epoch, best_macro_val=best_macro_val,
        stop_epoch=epoch, early_stopped=early_stopped, history=history,
        checkpoints=ckpt, seconds=time.perf_counter() - t_start,
    )
