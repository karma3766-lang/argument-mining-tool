#!/usr/bin/env python3
"""
data_prep.py

Merges the IBM Debater Evidence Sentences corpus with the Persuasive Essays
corpus into a unified 3-class sentence-level dataset, computes balanced class
weights, and writes stratified 70 / 15 / 15 train / dev / test JSONL splits.

Unified label schema
--------------------
  0  Other    – non-argumentative sentence
  1  Claim    – argumentative claim or major claim
  2  Evidence – supporting premise / evidence sentence

Sources
-------
  IBM Debater  →  diwank/IBMDebaterEvidenceSentences
    "1" (claim)     → 1  Claim
    "0" (not claim) → 0  Other

  Persuasive Essays  →  DriftLogic/Annotated_Persuasive_Essays
    major_claim → 1  Claim
    claim       → 1  Claim
    premise     → 2  Evidence
    (unannotated sentences from origin_text) → 0  Other

Outputs (written to data/splits/)
----------------------------------
  train.jsonl, dev.jsonl, test.jsonl
  class_weights.json
"""

import json
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
import spacy
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger(__name__)

# ── label constants ────────────────────────────────────────────────────────────

LABEL_OTHER    = 0
LABEL_CLAIM    = 1
LABEL_EVIDENCE = 2

LABEL_NAMES = {LABEL_OTHER: "Other", LABEL_CLAIM: "Claim", LABEL_EVIDENCE: "Evidence"}

ESSAY_ROLE_MAP = {
    "major_claim": LABEL_CLAIM,
    "claim":       LABEL_CLAIM,
    "premise":     LABEL_EVIDENCE,
}

OUTPUT_DIR  = Path("data/splits")
RANDOM_SEED = 42
MIN_SENT_LEN = 20   # characters; shorter sentences are skipped


# ── loaders ───────────────────────────────────────────────────────────────────

def load_ibm_debater() -> pd.DataFrame:
    """
    Loads diwank/IBMDebaterEvidenceSentences (train + test splits combined).
    Each row is a Wikipedia candidate sentence paired with a debate topic.
    """
    log.info("Loading IBM Debater Evidence Sentences …")
    raw = load_dataset("diwank/IBMDebaterEvidenceSentences")

    rows = []
    for split_data in raw.values():
        for ex in split_data:
            text = ex["candidate"].strip()
            if not text:
                continue
            rows.append({
                "text":   text,
                "label":  LABEL_CLAIM if ex["label"] == "1" else LABEL_OTHER,
                "source": "ibm_debater",
                "topic":  ex["topic"],
            })

    df = pd.DataFrame(rows).drop_duplicates(subset="text").reset_index(drop=True)
    _log_dist("IBM Debater", df)
    return df


def _is_covered_by_unit(sent_text: str, annotated_texts: set) -> bool:
    """
    Returns True if sent_text substantially overlaps with any annotated argument
    unit (either is a substring of, or contains, an annotated span).
    """
    for ann in annotated_texts:
        if sent_text in ann or ann in sent_text:
            return True
    return False


def load_persuasive_essays(nlp: spacy.language.Language) -> pd.DataFrame:
    """
    Loads DriftLogic/Annotated_Persuasive_Essays and flattens to sentence level.

    For each essay:
      • argument_units_clean provides labeled spans (major_claim / claim / premise).
      • Sentences parsed from origin_text that do not overlap with any annotated
        span are tagged as Other (0).
    """
    log.info("Loading Persuasive Essays corpus …")
    raw = load_dataset("DriftLogic/Annotated_Persuasive_Essays")

    rows = []
    for essay in raw["train"]:
        subtopic = essay["subtopic"]
        origin   = essay["origin_text"]
        units    = essay["argument_units_clean"]

        # index annotated texts for overlap checks
        annotated_texts = {u["text"].strip() for u in units if u["text"].strip()}

        # labeled argument units
        for unit in units:
            text = unit["text"].strip()
            if len(text) < MIN_SENT_LEN:
                continue
            label = ESSAY_ROLE_MAP.get(unit["role"], LABEL_OTHER)
            rows.append({
                "text":   text,
                "label":  label,
                "source": "persuasive_essays",
                "topic":  subtopic,
            })

        # unannotated sentences → Other
        doc = nlp(origin)
        for sent in doc.sents:
            text = sent.text.strip()
            if len(text) < MIN_SENT_LEN:
                continue
            if _is_covered_by_unit(text, annotated_texts):
                continue
            rows.append({
                "text":   text,
                "label":  LABEL_OTHER,
                "source": "persuasive_essays",
                "topic":  subtopic,
            })

    df = pd.DataFrame(rows).drop_duplicates(subset="text").reset_index(drop=True)
    _log_dist("Persuasive Essays", df)
    return df


# ── class weights ──────────────────────────────────────────────────────────────

def get_class_weights(labels: np.ndarray) -> dict[int, float]:
    """
    Returns a dict mapping label int → balanced sklearn class weight.
    All three classes are always included even if a class is absent.
    """
    present_classes = np.unique(labels)
    weights = compute_class_weight("balanced", classes=present_classes, y=labels)
    result = {c: 1.0 for c in LABEL_NAMES}          # default weight for absent classes
    result.update({int(c): float(w) for c, w in zip(present_classes, weights)})
    return result


# ── splits ────────────────────────────────────────────────────────────────────

def stratified_split(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Stratified 70 / 15 / 15 split by label.
    Falls back to non-stratified if any class has too few samples.
    """
    label_min = df["label"].value_counts().min()
    stratify_col = df["label"] if label_min >= 2 else None
    if stratify_col is None:
        log.warning("Stratification disabled – a class has fewer than 2 samples.")

    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        stratify=stratify_col,
        random_state=RANDOM_SEED,
    )

    temp_stratify = temp_df["label"] if stratify_col is not None else None
    dev_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_stratify,
        random_state=RANDOM_SEED,
    )

    return train_df.reset_index(drop=True), dev_df.reset_index(drop=True), test_df.reset_index(drop=True)


# ── I/O helpers ───────────────────────────────────────────────────────────────

def save_jsonl(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for rec in df.to_dict(orient="records"):
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    log.info("  Saved %6d rows → %s", len(df), path)


def _log_dist(name: str, df: pd.DataFrame) -> None:
    total = len(df)
    dist  = df["label"].value_counts().sort_index()
    parts = [
        f"{LABEL_NAMES[lbl]}={cnt} ({100*cnt/total:.1f}%)"
        for lbl, cnt in dist.items()
        if lbl in LABEL_NAMES
    ]
    log.info("  %-22s %d rows  |  %s", name + ":", total, "  ".join(parts))


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    log.info("Loading spaCy model en_core_web_sm …")
    # keep parser (sets sentence boundaries); disable everything else for speed
    nlp = spacy.load("en_core_web_sm", disable=["tagger", "ner", "attribute_ruler", "lemmatizer"])

    # ── load & merge ─────────────────────────────────────────────────────────
    ibm_df   = load_ibm_debater()
    essay_df = load_persuasive_essays(nlp)

    merged = (
        pd.concat([ibm_df, essay_df], ignore_index=True)
        .drop_duplicates(subset="text")
        .sample(frac=1, random_state=RANDOM_SEED)
        .reset_index(drop=True)
    )

    log.info("")
    log.info("Merged dataset:")
    _log_dist("Total", merged)

    # ── class weights ─────────────────────────────────────────────────────────
    class_weights = get_class_weights(merged["label"].values)
    log.info("")
    log.info("Class weights (balanced):")
    for lbl, w in class_weights.items():
        log.info("  %d (%s): %.4f", lbl, LABEL_NAMES[lbl], w)

    weights_path = OUTPUT_DIR / "class_weights.json"
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    with open(weights_path, "w") as fh:
        json.dump(
            {
                "class_weights": {str(k): v for k, v in class_weights.items()},
                "label_names":   {str(k): v for k, v in LABEL_NAMES.items()},
            },
            fh,
            indent=2,
        )
    log.info("Saved class weights → %s", weights_path)

    # ── stratified 70/15/15 split ─────────────────────────────────────────────
    train_df, dev_df, test_df = stratified_split(merged)

    log.info("")
    log.info("Split sizes  train=%d  dev=%d  test=%d", len(train_df), len(dev_df), len(test_df))
    for split_name, split_df in [("train", train_df), ("dev", dev_df), ("test", test_df)]:
        _log_dist(split_name, split_df)

    # ── write JSONL ───────────────────────────────────────────────────────────
    log.info("")
    save_jsonl(train_df, OUTPUT_DIR / "train.jsonl")
    save_jsonl(dev_df,   OUTPUT_DIR / "dev.jsonl")
    save_jsonl(test_df,  OUTPUT_DIR / "test.jsonl")

    log.info("")
    log.info("Done. All outputs in %s/", OUTPUT_DIR)


if __name__ == "__main__":
    main()
