"""Dataset loading and tokenization for the sentence-level classifier."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import torch
from datasets import Dataset, DatasetDict

from .config import DATA_DIR, MAX_LENGTH, NUM_LABELS


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_splits(data_dir: Path = DATA_DIR) -> DatasetDict:
    """Load train/dev/test JSONL splits into a HF DatasetDict."""
    splits = {}
    for name in ("train", "dev", "test"):
        rows = _read_jsonl(data_dir / f"{name}.jsonl")
        splits[name] = Dataset.from_list(rows)
    return DatasetDict(splits)


def tokenize_splits(
    splits: DatasetDict,
    tokenizer,
    max_length: int = MAX_LENGTH,
) -> DatasetDict:
    """Apply tokenizer to every split. Keeps only the columns the Trainer expects."""

    def _tok(batch):
        out = tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
            padding=False,            # let the data collator pad per batch
        )
        out["labels"] = batch["label"]
        return out

    tokenized = splits.map(
        _tok,
        batched=True,
        remove_columns=["text", "label", "source", "topic"],
        desc="Tokenizing",
    )
    tokenized.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    return tokenized


def load_class_weights(path: Path = DATA_DIR / "class_weights.json") -> torch.Tensor:
    """Load class weights produced by data_prep.py, ordered by label id."""
    with open(path) as fh:
        payload = json.load(fh)
    raw = payload["class_weights"]
    return torch.tensor([float(raw[str(i)]) for i in range(NUM_LABELS)], dtype=torch.float)


def texts_to_dataset(texts: Iterable[str]) -> Dataset:
    """Build a HF Dataset from an iterable of raw sentences (for inference)."""
    return Dataset.from_list([{"text": t} for t in texts])
