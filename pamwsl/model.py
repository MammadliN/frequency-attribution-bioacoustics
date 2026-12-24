"""Linear MIL head.

instance logits = Linear(D, C)(embeddings); p = sigmoid(logits)
lin pooling     : bag_p = sum(p^2) / (sum(p) + 1e-8) per class
bag logit       : logit(clamp(bag_p, 1e-6, 1 - 1e-6))
The attribute is called `linear` so state_dict keys match the reference checkpoints.
"""

from __future__ import annotations

from typing import Tuple

import torch
from torch import nn

POOLINGS = ("lin", "max", "avg", "exp")


def pool_instances(inst_probs: torch.Tensor, pooling: str = "lin") -> torch.Tensor:
    if pooling == "max":
        return torch.max(inst_probs, dim=0).values
    if pooling == "avg":
        return torch.mean(inst_probs, dim=0)
    if pooling == "exp":
        numerator = torch.sum(inst_probs * torch.exp(inst_probs), dim=0)
        denominator = torch.sum(torch.exp(inst_probs), dim=0) + 1e-8
        return numerator / denominator
    if pooling == "lin":
        numerator = torch.sum(inst_probs * inst_probs, dim=0)
        denominator = torch.sum(inst_probs, dim=0) + 1e-8
        return numerator / denominator
    raise ValueError(f"Unknown pooling '{pooling}' (choose from {POOLINGS})")


class LinearMIL(nn.Module):
    def __init__(self, in_dim: int = 1024, n_classes: int = 5, pooling: str = "lin") -> None:
        super().__init__()
        if pooling not in POOLINGS:
            raise ValueError(f"Unknown pooling '{pooling}'")
        self.linear = nn.Linear(in_dim, n_classes)
        self.pooling = pooling

    def instance_logits(self, embeddings: torch.Tensor) -> torch.Tensor:
        return self.linear(embeddings)  # [n_instances, n_classes]

    def forward(self, embeddings: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        inst_logits = self.instance_logits(embeddings)
        inst_probs = torch.sigmoid(inst_logits)
        bag_probs = pool_instances(inst_probs, self.pooling)
        bag_logits = torch.logit(torch.clamp(bag_probs, min=1e-6, max=1 - 1e-6))
        return bag_logits, inst_logits


def load_model(path, in_dim: int, n_classes: int, pooling: str = "lin") -> LinearMIL:
    model = LinearMIL(in_dim=in_dim, n_classes=n_classes, pooling=pooling)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model
