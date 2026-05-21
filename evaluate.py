#!/usr/bin/env python3
"""
evaluate.py — evaluate a trained sentence-level argument-mining classifier.

Reports:
  • macro F1 + accuracy
  • per-class precision / recall / F1
  • confusion matrix
  • per-class probability-threshold sweep for the minority Evidence class
    (extra-credit threshold tuning)

Usage:
  python evaluate.py                            # eval default run on test split
  python evaluate.py --split dev
  python evaluate.py --checkpoint models/sentence_clf_distilbert/best
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
)

from argmine.config import (
    DEFAULT_RUN,
    LABEL_NAMES,
    MODELS_DIR,
    NUM_LABELS,
    REPORTS_DIR,
)
from argmine.data import load_splits, tokenize_splits
from argmine.metrics import (
    compute_metrics,
    format_confusion_matrix,
    full_classification_report,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger("evaluate")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default=str(MODELS_DIR / DEFAULT_RUN / "best"))
    p.add_argument("--split", default="test", choices=["train", "dev", "test"])
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--run-name", default=DEFAULT_RUN, help="Sub-folder under reports/.")
    p.add_argument(
        "--tune-evidence-threshold",
        action="store_true",
        help="Sweep softmax thresholds for the Evidence class and report best F1.",
    )
    return p.parse_args()


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def predict_logits(model, dataloader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_logits, all_labels = [], []
    for batch in dataloader:
        labels = batch.pop("labels")
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch)
        all_logits.append(out.logits.cpu().numpy())
        all_labels.append(labels.numpy())
    return np.concatenate(all_logits), np.concatenate(all_labels)


def sweep_evidence_threshold(probs: np.ndarray, y_true: np.ndarray) -> dict:
    """
    Threshold tuning for the Evidence class only.

    Default decision rule: argmax over softmax → predicted class.
    Alternative rule: if P(Evidence) ≥ τ, predict Evidence; else argmax of remaining.
    Sweep τ and report the value that maximises Evidence F1 (without hurting macro
    F1 too much).
    """
    from sklearn.metrics import f1_score
    evidence_id = 2
    results = []
    for thr in np.linspace(0.05, 0.95, 19):
        preds = np.where(probs[:, evidence_id] >= thr, evidence_id, np.argmax(probs[:, [0, 1]], axis=1))
        ev_f1 = f1_score(y_true, preds, labels=[evidence_id], average="macro", zero_division=0)
        macro = f1_score(y_true, preds, average="macro", zero_division=0)
        results.append({"threshold": float(thr), "evidence_f1": float(ev_f1), "macro_f1": float(macro)})
    best = max(results, key=lambda r: r["evidence_f1"])
    return {"sweep": results, "best": best}


def main() -> None:
    args = parse_args()
    ckpt = Path(args.checkpoint)
    if not ckpt.exists():
        raise SystemExit(f"Checkpoint not found: {ckpt}\nTrain a model first with: python train.py")

    device = pick_device()
    log.info("Device: %s", device)
    log.info("Loading checkpoint: %s", ckpt)

    tokenizer = AutoTokenizer.from_pretrained(str(ckpt))
    model     = AutoModelForSequenceClassification.from_pretrained(str(ckpt)).to(device)

    raw = load_splits()
    tokenized = tokenize_splits(raw, tokenizer)
    split_ds  = tokenized[args.split]
    log.info("Evaluating on split=%s (%d rows)", args.split, len(split_ds))

    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    loader   = DataLoader(split_ds, batch_size=args.batch_size, collate_fn=collator)

    logits, y_true = predict_logits(model, loader, device)
    y_pred = np.argmax(logits, axis=-1)

    # standard metrics
    summary = compute_metrics((logits, y_true))
    detail  = full_classification_report(y_true, y_pred)

    log.info("Summary metrics (%s):", args.split)
    for k, v in summary.items():
        log.info("  %-22s %.4f", k, v)

    log.info("Confusion matrix:\n%s", format_confusion_matrix(detail["confusion_matrix"]))

    payload: dict = {
        "checkpoint": str(ckpt),
        "split": args.split,
        "summary": summary,
        "per_class_report": detail["report"],
        "confusion_matrix": detail["confusion_matrix"],
        "confusion_matrix_labels": detail["confusion_matrix_labels"],
    }

    # extra credit: threshold tuning
    if args.tune_evidence_threshold:
        probs = torch.softmax(torch.from_numpy(logits), dim=-1).numpy()
        thr_results = sweep_evidence_threshold(probs, y_true)
        log.info("Evidence-threshold sweep best: %s", thr_results["best"])
        payload["evidence_threshold_sweep"] = thr_results

    reports_dir = REPORTS_DIR / args.run_name
    reports_dir.mkdir(parents=True, exist_ok=True)
    out_path = reports_dir / f"eval_{args.split}.json"
    with open(out_path, "w") as fh:
        json.dump(payload, fh, indent=2)
    log.info("Saved metrics → %s", out_path)


if __name__ == "__main__":
    main()
