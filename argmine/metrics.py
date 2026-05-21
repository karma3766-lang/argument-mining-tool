"""Metric computation for the 3-class sentence classifier."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from .config import LABEL_NAMES, NUM_LABELS


def compute_metrics(eval_pred) -> dict:
    """
    HF Trainer-compatible metric function.

    Returned keys used during training:
      • accuracy
      • macro_f1                  (model-selection metric — class-balanced)
      • f1_other / f1_claim / f1_evidence
      • precision_evidence / recall_evidence  (the minority class we care about most)
    """
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds,
        labels=list(range(NUM_LABELS)),
        average=None,
        zero_division=0,
    )
    macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)
    accuracy = float((preds == labels).mean())

    out: dict[str, float] = {
        "accuracy": accuracy,
        "macro_f1": float(macro_f1),
    }
    for i, name in LABEL_NAMES.items():
        out[f"precision_{name.lower()}"] = float(precision[i])
        out[f"recall_{name.lower()}"]    = float(recall[i])
        out[f"f1_{name.lower()}"]        = float(f1[i])
    return out


def full_classification_report(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Detailed report used after training is done."""
    target_names = [LABEL_NAMES[i] for i in range(NUM_LABELS)]
    report = classification_report(
        y_true, y_pred,
        labels=list(range(NUM_LABELS)),
        target_names=target_names,
        digits=4,
        zero_division=0,
        output_dict=True,
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_LABELS)))
    return {
        "report": report,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_labels": target_names,
    }


def format_confusion_matrix(cm: list[list[int]]) -> str:
    """Pretty-print a confusion matrix as a string."""
    names = [LABEL_NAMES[i] for i in range(NUM_LABELS)]
    width = max(len(n) for n in names) + 2
    header = " " * (width + 2) + "  ".join(f"{n:>{width}}" for n in names) + "   (predicted)"
    lines = [header]
    for i, row in enumerate(cm):
        lines.append(
            f"{names[i]:>{width}}  " + "  ".join(f"{v:>{width}}" for v in row)
        )
    lines.append("(true)")
    return "\n".join(lines)
