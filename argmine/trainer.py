"""HF Trainer subclass that uses a pluggable loss module (for imbalance handling)."""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import Trainer


class ImbalancedTrainer(Trainer):
    """
    Trainer that swaps the default cross-entropy for any nn.Module that takes
    (logits, labels) → scalar loss. Used to plug in WeightedCrossEntropy /
    FocalLoss without re-implementing the training loop.
    """

    def __init__(self, *args, loss_fn: nn.Module, **kwargs):
        super().__init__(*args, **kwargs)
        self.loss_fn = loss_fn

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs: bool = False,
        **_,
    ):
        labels  = inputs.pop("labels")
        outputs = model(**inputs)
        logits  = outputs.logits

        # Make sure the loss module lives on the same device as the logits.
        if hasattr(self.loss_fn, "weight") and self.loss_fn.weight.device != logits.device:
            self.loss_fn.to(logits.device)
        if hasattr(self.loss_fn, "alpha") and self.loss_fn.alpha is not None \
                and self.loss_fn.alpha.device != logits.device:
            self.loss_fn.to(logits.device)

        loss = self.loss_fn(logits, labels)
        return (loss, outputs) if return_outputs else loss
