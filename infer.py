#!/usr/bin/env python3
"""
infer.py — sentence-level inference for the trained argument-mining classifier.

Programmatic use:

    from infer import ArgumentClassifier
    clf = ArgumentClassifier("models/sentence_clf_distilbert/best")
    clf.classify("Smoking causes lung cancer.")
    # → {"label": 2, "label_name": "Evidence", "probs": {...}, "confidence": 0.83}

CLI use:

    # one-shot
    python infer.py "Smoking causes lung cancer."

    # paragraph / document — splits into sentences with spaCy first
    python infer.py --document "Long text with many sentences..."

    # batch from file (one sentence per line)
    python infer.py --file sentences.txt

    # interactive REPL
    python infer.py --repl
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from argmine.config import DEFAULT_RUN, LABEL_NAMES, MAX_LENGTH, MODELS_DIR

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger("infer")


def _pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class ArgumentClassifier:
    """Thin wrapper that hides tokenizer + model + batching."""

    def __init__(
        self,
        checkpoint: str | Path = MODELS_DIR / DEFAULT_RUN / "best",
        device: torch.device | str | None = None,
        max_length: int = MAX_LENGTH,
        evidence_threshold: float | None = None,
    ):
        ckpt = Path(checkpoint)
        if not ckpt.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt}")

        self.device = torch.device(device) if device else _pick_device()
        self.max_length = max_length
        self.evidence_threshold = evidence_threshold

        self.tokenizer = AutoTokenizer.from_pretrained(str(ckpt))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(ckpt)).to(self.device)
        self.model.eval()

    # ── core ───────────────────────────────────────────────────────────────────
    @torch.no_grad()
    def classify_batch(self, sentences: Iterable[str], batch_size: int = 32) -> list[dict]:
        sents = [s.strip() for s in sentences if s and s.strip()]
        if not sents:
            return []

        results: list[dict] = []
        for i in range(0, len(sents), batch_size):
            chunk = sents[i : i + batch_size]
            enc = self.tokenizer(
                chunk,
                truncation=True,
                padding=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            logits = self.model(**enc).logits
            probs  = torch.softmax(logits, dim=-1).cpu().numpy()

            for sent, p in zip(chunk, probs):
                results.append(self._decode(sent, p))
        return results

    def classify(self, sentence: str) -> dict:
        return self.classify_batch([sentence])[0]

    def classify_document(self, text: str, sentencizer=None) -> list[dict]:
        """Split a paragraph/document into sentences and classify each."""
        if sentencizer is None:
            sentencizer = _load_sentencizer()
        sents = [s.text.strip() for s in sentencizer(text).sents if s.text.strip()]
        return self.classify_batch(sents)

    # ── helpers ────────────────────────────────────────────────────────────────
    def _decode(self, sentence: str, probs: np.ndarray) -> dict:
        if self.evidence_threshold is not None and probs[2] >= self.evidence_threshold:
            label = 2
        else:
            label = int(np.argmax(probs))
        return {
            "sentence":   sentence,
            "label":      label,
            "label_name": LABEL_NAMES[label],
            "confidence": float(probs[label]),
            "probs":      {LABEL_NAMES[i]: float(probs[i]) for i in range(len(LABEL_NAMES))},
        }


# ── sentencizer (lazy spaCy load) ─────────────────────────────────────────────
def _load_sentencizer():
    import spacy
    return spacy.load("en_core_web_sm", disable=["tagger", "ner", "attribute_ruler", "lemmatizer"])


# ── CLI ───────────────────────────────────────────────────────────────────────
def _format_result(r: dict) -> str:
    tag = r["label_name"].upper()
    return f"[{tag:>8}  {r['confidence']:.2f}]  {r['sentence']}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sentence", nargs="?", help="A single sentence to classify.")
    p.add_argument("--document", help="A whole paragraph to split & classify.")
    p.add_argument("--file", help="Path to a text file with one sentence per line.")
    p.add_argument("--repl", action="store_true", help="Interactive prompt.")
    p.add_argument("--checkpoint", default=str(MODELS_DIR / DEFAULT_RUN / "best"))
    p.add_argument("--evidence-threshold", type=float, default=None,
                   help="If set, predict Evidence whenever P(Evidence) ≥ threshold.")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON instead of plain text.")
    args = p.parse_args()

    if not any([args.sentence, args.document, args.file, args.repl]):
        p.error("Provide a sentence, --document, --file, or --repl.")

    clf = ArgumentClassifier(args.checkpoint, evidence_threshold=args.evidence_threshold)
    log.info("Loaded checkpoint: %s (device=%s)", args.checkpoint, clf.device)

    if args.repl:
        log.info("Type a sentence (blank line to quit).")
        try:
            while True:
                line = input("> ").strip()
                if not line:
                    break
                r = clf.classify(line)
                print(json.dumps(r, indent=2) if args.json else _format_result(r))
        except (EOFError, KeyboardInterrupt):
            pass
        return

    if args.file:
        with open(args.file) as fh:
            sents = [ln.strip() for ln in fh if ln.strip()]
        results = clf.classify_batch(sents)
    elif args.document:
        results = clf.classify_document(args.document)
    else:
        results = clf.classify_batch([args.sentence])

    if args.json:
        print(json.dumps(results, indent=2))
    else:
        for r in results:
            print(_format_result(r))


if __name__ == "__main__":
    main()
