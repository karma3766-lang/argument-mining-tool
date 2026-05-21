"""Loss functions for handling severe class imbalance.

Two options exposed:

  • Weighted cross-entropy (default) — uses class weights from data_prep.py.
    Cheap, well-understood, and the safe default for a baseline.

  • Focal loss — down-weights easy majority-class examples and focuses
    learning on the (very few) hard minority examples. Useful when the
    majority class is "too easy" and the model collapses onto it.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class WeightedCrossEntropy(nn.Module):
    def __init__(self, class_weights: torch.Tensor):
        super().__init__()
        self.register_buffer("weight", class_weights)

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits, labels, weight=self.weight)


class FocalLoss(nn.Module):
    """
    Multi-class focal loss (Lin et al., 2017), with optional per-class alpha.
        FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    """

    def __init__(self, class_weights: torch.Tensor | None = None, gamma: float = 2.0):
        super().__init__()
        self.gamma = gamma
        if class_weights is not None:
            self.register_buffer("alpha", class_weights)
        else:
            self.alpha = None

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        probs     = log_probs.exp()
        log_pt    = log_probs.gather(1, labels.unsqueeze(1)).squeeze(1)
        pt        = probs.gather(1, labels.unsqueeze(1)).squeeze(1)

        loss = -((1 - pt) ** self.gamma) * log_pt
        if self.alpha is not None:
            loss = loss * self.alpha[labels]
        return loss.mean()


def build_loss(kind: str, class_weights: torch.Tensor, gamma: float = 2.0) -> nn.Module:
    if kind == "weighted_ce":
        return WeightedCrossEntropy(class_weights)
    if kind == "focal":
        return FocalLoss(class_weights, gamma=gamma)
    if kind == "ce":
        return nn.CrossEntropyLoss()
    raise ValueError(f"Unknown loss kind: {kind!r}. Choose from: weighted_ce, focal, ce.")
