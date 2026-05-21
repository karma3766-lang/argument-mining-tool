#!/usr/bin/env python3
"""
train.py — fine-tune a sentence-level argument-mining classifier.

Default behaviour:
  python train.py
    → fine-tunes distilbert-base-uncased with weighted cross-entropy
      using class weights computed by data_prep.py, selects the best
      checkpoint on the dev set by macro F1, and writes everything under
      models/<run-name>/.

CLI flags let you swap models (--model), losses (--loss weighted_ce|focal|ce),
or training hyperparameters.

Imbalance strategy (default = weighted_ce):
  Evidence has only ~17 train examples. We compensate by re-weighting the
  per-class loss inversely proportional to class frequency. We do NOT
  optimise for accuracy; the model-selection metric is **macro F1** so the
  three classes contribute equally, regardless of size.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    TrainingArguments,
    set_seed,
)

from argmine.config import (
    DEFAULT_MODEL,
    DEFAULT_RUN,
    LABEL_NAMES,
    MODELS_DIR,
    NAME_TO_ID,
    NUM_LABELS,
    RANDOM_SEED,
    REPORTS_DIR,
)
from argmine.data import load_class_weights, load_splits, tokenize_splits
from argmine.losses import build_loss
from argmine.metrics import compute_metrics, format_confusion_matrix, full_classification_report
from argmine.trainer import ImbalancedTrainer

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger("train")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=DEFAULT_MODEL, help="HF model id or local path.")
    p.add_argument("--run-name", default=DEFAULT_RUN, help="Sub-folder under models/.")
    p.add_argument("--loss", default="weighted_ce", choices=["weighted_ce", "focal", "ce"])
    p.add_argument("--gamma", type=float, default=2.0, help="Focal-loss gamma (ignored unless --loss focal).")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--max-length", type=int, default=128)
    p.add_argument("--seed", type=int, default=RANDOM_SEED)
    return p.parse_args()


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    output_dir  = MODELS_DIR / args.run_name
    reports_dir = REPORTS_DIR / args.run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    log.info("Run output dir: %s", output_dir)
    log.info("Device: %s", pick_device())

    # ── tokenizer & data ───────────────────────────────────────────────────────
    log.info("Loading tokenizer: %s", args.model)
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    raw_splits = load_splits()
    log.info("Split sizes: %s", {k: len(v) for k, v in raw_splits.items()})

    tokenized = tokenize_splits(raw_splits, tokenizer, max_length=args.max_length)

    # ── model ──────────────────────────────────────────────────────────────────
    log.info("Loading model: %s", args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=NUM_LABELS,
        id2label={i: LABEL_NAMES[i] for i in range(NUM_LABELS)},
        label2id=NAME_TO_ID,
    )

    # ── loss ───────────────────────────────────────────────────────────────────
    class_weights = load_class_weights()
    log.info("Class weights: %s", {LABEL_NAMES[i]: round(w.item(), 3) for i, w in enumerate(class_weights)})
    loss_fn = build_loss(args.loss, class_weights, gamma=args.gamma)
    log.info("Loss: %s", args.loss + (f" (gamma={args.gamma})" if args.loss == "focal" else ""))

    # ── training arguments ─────────────────────────────────────────────────────
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        run_name=args.run_name,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_steps=50,
        seed=args.seed,
        report_to=["none"],
        dataloader_num_workers=0,
    )

    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    trainer = ImbalancedTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["dev"],
        processing_class=tokenizer,
        data_collator=collator,
        compute_metrics=compute_metrics,
        loss_fn=loss_fn,
    )

    # ── train ──────────────────────────────────────────────────────────────────
    log.info("Starting training …")
    train_result = trainer.train()
    log.info("Training complete.")
    log.info("Train metrics: %s", train_result.metrics)

    # ── evaluate on dev (best ckpt) ────────────────────────────────────────────
    log.info("Evaluating best checkpoint on dev …")
    dev_metrics = trainer.evaluate(eval_dataset=tokenized["dev"])

    # Detailed report (per-class + confusion matrix) on dev
    dev_preds = trainer.predict(tokenized["dev"])
    y_true = dev_preds.label_ids
    y_pred = np.argmax(dev_preds.predictions, axis=-1)
    detail = full_classification_report(y_true, y_pred)

    # ── save model + artefacts ─────────────────────────────────────────────────
    best_dir = output_dir / "best"
    trainer.save_model(str(best_dir))
    tokenizer.save_pretrained(str(best_dir))
    log.info("Saved best model → %s", best_dir)

    metrics_payload = {
        "config": vars(args),
        "dev_metrics": {k: float(v) if isinstance(v, (int, float, np.floating)) else v
                        for k, v in dev_metrics.items()},
        "dev_per_class_report": detail["report"],
        "dev_confusion_matrix": detail["confusion_matrix"],
        "dev_confusion_matrix_labels": detail["confusion_matrix_labels"],
        "class_weights": {LABEL_NAMES[i]: float(class_weights[i]) for i in range(NUM_LABELS)},
    }
    with open(reports_dir / "train_report.json", "w") as fh:
        json.dump(metrics_payload, fh, indent=2)
    log.info("Saved training report → %s", reports_dir / "train_report.json")

    log.info("Dev confusion matrix:\n%s", format_confusion_matrix(detail["confusion_matrix"]))
    log.info("Dev macro F1: %.4f", dev_metrics["eval_macro_f1"])


if __name__ == "__main__":
    main()
