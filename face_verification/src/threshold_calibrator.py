"""
threshold_calibrator.py — FAR / FRR / EER analysis and threshold recommendation.

Generates genuine and impostor score distributions from enrolled embeddings,
then plots them alongside ROC curve and computes optimal thresholds.

Terminology
-----------
Genuine pair  : two embeddings from the SAME person (same_person → high score)
Impostor pair : two embeddings from DIFFERENT people (diff_person → low score)

FAR (False Acceptance Rate) : P(score ≥ T | impostor)  [impostors let in]
FRR (False Rejection Rate)  : P(score < T | genuine)   [genuine users rejected]
EER (Equal Error Rate)      : operating point where FAR == FRR

For a voting system, we prioritise FAR << FRR.
We therefore set our operating threshold at FAR ≤ TARGET_FAR (e.g., 0.1%).

Requirements
------------
At least 2 enrolled identities with multiple embeddings each.
More identities → better calibration → more reliable threshold.
Ideal: 20+ identities, 10+ images each.
"""

import os
import sys
import pickle
import itertools
import random

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import gaussian_kde
from sklearn.metrics import roc_curve, auc
from typing import Dict, Any, Tuple, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.embedding_extractor import cosine_similarity
from src.utils import get_logger

logger = get_logger("ThresholdCalibrator", config.LOGS_DIR)


# ─────────────────────────────────────────────────────────────────
# Pair generation
# ─────────────────────────────────────────────────────────────────

def generate_pairs(
    db: Dict[str, Any],
    max_impostor_pairs: int = config.MAX_IMPOSTOR_PAIRS,
) -> Tuple[List[float], List[float]]:
    """
    Generate genuine and impostor cosine-similarity scores from the DB.

    Parameters
    ----------
    db : dict
        The enrollment database (from load_db()).
    max_impostor_pairs : int
        Cap on impostor pairs to keep runtime reasonable.

    Returns
    -------
    genuine_scores : list of float
    impostor_scores : list of float
    """
    genuine_scores  = []
    impostor_scores = []

    identities = list(db.keys())
    if len(identities) < 2:
        logger.error("Need at least 2 enrolled identities for calibration.")
        return [], []

    # ── Genuine pairs (same person, different captures) ──────────
    for name in identities:
        embs = db[name]["all_embeddings"]
        if len(embs) < 2:
            continue
        # All combinations of same-person embedding pairs
        for a, b in itertools.combinations(embs, 2):
            genuine_scores.append(cosine_similarity(a, b))

    # ── Impostor pairs (different people) ────────────────────────
    # Collect all embeddings with their identity label
    all_embs = []
    for name in identities:
        for emb in db[name]["all_embeddings"]:
            all_embs.append((name, emb))

    # Random impostor pairs
    random.shuffle(all_embs)
    impostor_candidates = [
        (a, b) for (na, a), (nb, b) in itertools.combinations(all_embs, 2)
        if na != nb
    ]

    if len(impostor_candidates) > max_impostor_pairs:
        impostor_candidates = random.sample(impostor_candidates, max_impostor_pairs)

    for a, b in impostor_candidates:
        impostor_scores.append(cosine_similarity(a, b))

    logger.info(f"Generated {len(genuine_scores)} genuine pairs, "
                f"{len(impostor_scores)} impostor pairs")

    return genuine_scores, impostor_scores


# ─────────────────────────────────────────────────────────────────
# Metric computation
# ─────────────────────────────────────────────────────────────────

def compute_far_frr(
    genuine_scores: List[float],
    impostor_scores: List[float],
    thresholds: np.ndarray = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute FAR and FRR at each threshold value.

    Parameters
    ----------
    thresholds : np.ndarray, optional
        Threshold sweep.  If None, use 500 evenly spaced values from
        min(impostor) to max(genuine).

    Returns
    -------
    thresholds, far_array, frr_array — all np.ndarray of same length.
    """
    g = np.array(genuine_scores)
    imp = np.array(impostor_scores)

    if thresholds is None:
        low  = min(imp.min(), g.min())
        high = max(imp.max(), g.max())
        thresholds = np.linspace(low, high, 500)

    far_arr = np.array([np.mean(imp >= t) for t in thresholds])
    frr_arr = np.array([np.mean(g   <  t) for t in thresholds])

    return thresholds, far_arr, frr_arr


def find_eer(
    thresholds: np.ndarray,
    far_arr:    np.ndarray,
    frr_arr:    np.ndarray,
) -> Tuple[float, float]:
    """
    Find the Equal Error Rate point.

    Returns
    -------
    (eer_threshold, eer_value) — both floats.
    """
    diff = np.abs(far_arr - frr_arr)
    idx  = np.argmin(diff)
    eer_threshold = float(thresholds[idx])
    eer_value     = float((far_arr[idx] + frr_arr[idx]) / 2.0)
    return eer_threshold, eer_value


def find_threshold_at_far(
    thresholds: np.ndarray,
    far_arr:    np.ndarray,
    target_far: float = config.TARGET_FAR,
) -> Tuple[float, float, float]:
    """
    Find the threshold that achieves FAR ≤ target_far.

    Returns
    -------
    (threshold, actual_far, actual_frr_at_that_threshold)
    """
    # Find the highest threshold where FAR ≤ target_far
    valid = np.where(far_arr <= target_far)[0]
    if len(valid) == 0:
        # Fallback: take the index with minimum FAR
        idx = np.argmin(far_arr)
        logger.warning(f"Cannot achieve FAR ≤ {target_far:.4f}; "
                       f"minimum FAR achievable: {far_arr[idx]:.4f}")
    else:
        idx = valid[0]   # lowest threshold index that satisfies FAR constraint

    return (
        float(thresholds[idx]),
        float(far_arr[idx]),
        float(np.mean(np.array([])))   # frr computed outside
    )


# ─────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────

def plot_calibration(
    genuine_scores: List[float],
    impostor_scores: List[float],
    recommended_threshold: float,
    eer_threshold: float,
    eer_value: float,
    output_path: str = None,
) -> None:
    """
    Generate a 2×2 calibration report figure:
      [0,0] Score distributions (KDE)
      [0,1] FAR / FRR vs threshold
      [1,0] ROC curve
      [1,1] Summary stats table
    """
    if output_path is None:
        output_path = str(config.OUTPUTS_DIR / "threshold_calibration.png")

    g   = np.array(genuine_scores)
    imp = np.array(impostor_scores)

    thresholds, far_arr, frr_arr = compute_far_frr(genuine_scores, impostor_scores)

    # ROC
    all_scores = np.concatenate([g, imp])
    all_labels = np.concatenate([np.ones(len(g)), np.zeros(len(imp))])
    fpr, tpr, roc_thresh = roc_curve(all_labels, all_scores)
    roc_auc = auc(fpr, tpr)

    fig = plt.figure(figsize=(14, 10))
    fig.suptitle("Face Verification — Threshold Calibration Report",
                 fontsize=14, fontweight="bold")
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.32)

    # ── [0,0] Score distributions ─────────────────────────────────
    ax0 = fig.add_subplot(gs[0, 0])
    score_range = np.linspace(
        min(imp.min(), g.min()) - 0.05,
        max(imp.max(), g.max()) + 0.05,
        300,
    )
    try:
        kde_g   = gaussian_kde(g)(score_range)
        kde_imp = gaussian_kde(imp)(score_range)
        ax0.fill_between(score_range, kde_g,   alpha=0.4, color="steelblue",
                         label=f"Genuine (n={len(g)})")
        ax0.fill_between(score_range, kde_imp, alpha=0.4, color="tomato",
                         label=f"Impostor (n={len(imp)})")
        ax0.plot(score_range, kde_g,   color="steelblue", lw=1.5)
        ax0.plot(score_range, kde_imp, color="tomato",    lw=1.5)
    except Exception:
        ax0.hist(g,   bins=40, alpha=0.5, color="steelblue",
                 density=True, label=f"Genuine (n={len(g)})")
        ax0.hist(imp, bins=40, alpha=0.5, color="tomato",
                 density=True, label=f"Impostor (n={len(imp)})")

    ax0.axvline(recommended_threshold, color="green", ls="--", lw=1.8,
                label=f"Rec. threshold ({recommended_threshold:.3f})")
    ax0.axvline(eer_threshold, color="orange", ls=":", lw=1.5,
                label=f"EER threshold ({eer_threshold:.3f})")
    ax0.set_xlabel("Cosine Similarity")
    ax0.set_ylabel("Density")
    ax0.set_title("Score Distributions")
    ax0.legend(fontsize=8)

    # ── [0,1] FAR / FRR vs threshold ──────────────────────────────
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.plot(thresholds, far_arr * 100, color="tomato",    lw=2, label="FAR (%)")
    ax1.plot(thresholds, frr_arr * 100, color="steelblue", lw=2, label="FRR (%)")
    ax1.axvline(recommended_threshold, color="green", ls="--", lw=1.8,
                label=f"Rec. ({recommended_threshold:.3f})")
    ax1.axvline(eer_threshold, color="orange", ls=":", lw=1.5,
                label=f"EER ({eer_threshold:.3f})")
    ax1.set_xlabel("Threshold")
    ax1.set_ylabel("Error Rate (%)")
    ax1.set_title("FAR / FRR vs Threshold")
    ax1.legend(fontsize=8)
    ax1.set_ylim(-1, 101)

    # ── [1,0] ROC curve ───────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.plot(fpr * 100, tpr * 100, color="steelblue", lw=2,
             label=f"ROC (AUC = {roc_auc:.4f})")
    ax2.plot([0, 100], [0, 100], color="gray", ls="--", lw=1)
    ax2.set_xlabel("FAR / FPR (%)")
    ax2.set_ylabel("TAR / TPR (%)")
    ax2.set_title("ROC Curve")
    ax2.legend(fontsize=9)
    ax2.set_xlim(-1, 101)
    ax2.set_ylim(-1, 101)

    # ── [1,1] Summary table ───────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.axis("off")

    # FAR and FRR at recommended threshold
    rec_far_idx = np.argmin(np.abs(thresholds - recommended_threshold))
    rec_far = far_arr[rec_far_idx] * 100
    rec_frr = frr_arr[rec_far_idx] * 100

    table_data = [
        ["Metric", "Value"],
        ["Genuine pairs",  str(len(g))],
        ["Impostor pairs", str(len(imp))],
        ["Genuine mean",   f"{g.mean():.4f}"],
        ["Genuine std",    f"{g.std():.4f}"],
        ["Impostor mean",  f"{imp.mean():.4f}"],
        ["Impostor std",   f"{imp.std():.4f}"],
        ["EER",            f"{eer_value*100:.2f}%"],
        ["EER threshold",  f"{eer_threshold:.4f}"],
        ["Rec. threshold", f"{recommended_threshold:.4f}"],
        [f"FAR @ rec.",    f"{rec_far:.2f}%"],
        [f"FRR @ rec.",    f"{rec_frr:.2f}%"],
        ["ROC AUC",        f"{roc_auc:.4f}"],
    ]

    tbl = ax3.table(
        cellText=table_data,
        loc="center",
        cellLoc="left",
    )
    tbl.auto_set_font_size(True)
    tbl.scale(1.0, 1.4)
    ax3.set_title("Summary Statistics")

    plt.savefig(output_path, dpi=120, bbox_inches="tight")
    print(f"\nCalibration report saved → {output_path}")
    plt.show()


# ─────────────────────────────────────────────────────────────────
# Main calibration function
# ─────────────────────────────────────────────────────────────────

def calibrate(
    db: Dict[str, Any] = None,
    plot: bool = True,
    target_far: float = config.TARGET_FAR,
) -> Dict[str, float]:
    """
    Run full calibration and return recommended thresholds.

    Parameters
    ----------
    db : dict, optional
        Embedding database.  If None, loads from disk.
    plot : bool
        If True, generate and display calibration plots.
    target_far : float
        Target FAR for the voting threshold (e.g., 0.001 = 0.1%).

    Returns
    -------
    dict with keys:
        eer_threshold     : threshold at EER operating point
        eer_value         : EER percentage
        voting_threshold  : threshold achieving target FAR
        actual_far        : FAR at voting_threshold
        actual_frr        : FRR at voting_threshold
        roc_auc           : area under ROC curve
    """
    from src.enrollment import load_db as _load_db
    if db is None:
        db = _load_db()

    if len(db) < 2:
        raise ValueError(
            "Need ≥ 2 enrolled identities for calibration.  "
            "Enroll more people using script 01 + 02."
        )

    genuine_scores, impostor_scores = generate_pairs(db)

    if not genuine_scores or not impostor_scores:
        raise ValueError("Could not generate enough pairs.  "
                         "Ensure each person has ≥ 2 images.")

    g   = np.array(genuine_scores)
    imp = np.array(impostor_scores)

    thresholds, far_arr, frr_arr = compute_far_frr(genuine_scores, impostor_scores)

    # EER
    eer_threshold, eer_value = find_eer(thresholds, far_arr, frr_arr)

    # Voting threshold (FAR ≤ target_far)
    voting_threshold, actual_far, _ = find_threshold_at_far(
        thresholds, far_arr, target_far
    )
    rec_idx = np.argmin(np.abs(thresholds - voting_threshold))
    actual_frr = float(frr_arr[rec_idx])

    # ROC AUC
    all_scores = np.concatenate([g, imp])
    all_labels = np.concatenate([np.ones(len(g)), np.zeros(len(imp))])
    fpr_r, tpr_r, _ = roc_curve(all_labels, all_scores)
    roc_auc = float(auc(fpr_r, tpr_r))

    # ── Print report ──────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  THRESHOLD CALIBRATION REPORT")
    print("=" * 60)
    print(f"  Genuine pairs  : {len(genuine_scores)}")
    print(f"  Impostor pairs : {len(impostor_scores)}")
    print(f"  Genuine  μ ± σ : {g.mean():.4f} ± {g.std():.4f}")
    print(f"  Impostor μ ± σ : {imp.mean():.4f} ± {imp.std():.4f}")
    print(f"  ROC AUC        : {roc_auc:.4f}")
    print(f"")
    print(f"  EER threshold  : {eer_threshold:.4f}  (EER = {eer_value*100:.2f}%)")
    print(f"")
    print(f"  ── VOTING SYSTEM RECOMMENDATION ──")
    print(f"  Target FAR     : {target_far*100:.2f}%")
    print(f"  ACCEPT ≥       : {voting_threshold:.4f}")
    print(f"  Actual FAR     : {actual_far*100:.3f}%")
    print(f"  Actual FRR     : {actual_frr*100:.2f}%")
    print(f"")
    print(f"  Suggested BORDERLINE zone: [{voting_threshold - 0.10:.4f}, {voting_threshold:.4f})")
    print(f"")
    print(f"  ── Update config.py ──")
    print(f"  THRESHOLD_ACCEPT     = {voting_threshold:.4f}")
    print(f"  THRESHOLD_BORDERLINE = {voting_threshold - 0.10:.4f}")
    print("=" * 60)

    if plot:
        plot_calibration(
            genuine_scores, impostor_scores,
            voting_threshold, eer_threshold, eer_value,
        )

    return {
        "eer_threshold":    eer_threshold,
        "eer_value":        eer_value,
        "voting_threshold": voting_threshold,
        "actual_far":       actual_far,
        "actual_frr":       actual_frr,
        "roc_auc":          roc_auc,
    }
