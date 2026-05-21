"""
Script 03 — Threshold Calibration
════════════════════════════════════════════════════════════════════
PURPOSE : Analyse genuine and impostor score distributions to find
          optimal cosine-similarity thresholds.  Produces:
          1. Console report with EER, FAR, FRR, AUC
          2. Calibration plot (PNG) saved to outputs/
          3. Suggested values to paste into config.py

REQUIRES : ≥ 2 enrolled identities (each with multiple embeddings)
           Calibration quality improves significantly with ≥ 5 identities.

USAGE
  python scripts/03_calibrate_threshold.py
  python scripts/03_calibrate_threshold.py --no-plot   (skip matplotlib window)
  python scripts/03_calibrate_threshold.py --far 0.005 (target 0.5% FAR)

HOW TO INTERPRET THE OUTPUT
  EER threshold  — threshold where FAR = FRR.  Balanced operating point.
  Voting threshold — threshold achieving FAR ≤ target_far (default 0.1%).
                     Higher threshold → fewer impostors let in → more genuine
                     users may need manual review.  Correct choice for voting.

WHAT TO DO AFTER
  Copy the printed THRESHOLD_ACCEPT and THRESHOLD_BORDERLINE values
  into config.py, then run script 04 for live verification.
════════════════════════════════════════════════════════════════════
"""

import sys
import os
import argparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import config
from src.enrollment import load_db, list_enrolled
from src.threshold_calibrator import calibrate


def parse_args():
    parser = argparse.ArgumentParser(
        description="Calibrate verification thresholds",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--no-plot", action="store_true",
        help="Skip matplotlib window (still saves PNG)"
    )
    parser.add_argument(
        "--far", type=float, default=config.TARGET_FAR,
        help=f"Target FAR for voting threshold (default: {config.TARGET_FAR})"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    enrolled = list_enrolled()
    print(f"\nEnrolled identities ({len(enrolled)}): {enrolled}")

    if len(enrolled) < 2:
        print("\nERROR: Need at least 2 enrolled identities for calibration.")
        print("Run scripts 01 and 02 for more people first.")
        return

    db = load_db()

    # Count total embeddings available
    total_embs = sum(len(db[k]["all_embeddings"]) for k in db)
    print(f"Total embeddings available: {total_embs}")

    if total_embs < 10:
        print("\nWARNING: Very few embeddings.  Calibration will be unreliable.")
        print("Capture more images (script 01) for better results.")

    try:
        results = calibrate(
            db=db,
            plot=not args.no_plot,
            target_far=args.far,
        )

        # Save calibration results to file
        import json
        out_file = config.OUTPUTS_DIR / "calibration_results.json"
        with open(out_file, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nCalibration results saved → {out_file}")

        print("\n── NEXT STEPS ──────────────────────────────────────────────")
        print("1. Open config.py and update:")
        print(f"   THRESHOLD_ACCEPT     = {results['voting_threshold']:.4f}")
        print(f"   THRESHOLD_BORDERLINE = {results['voting_threshold'] - 0.10:.4f}")
        print("2. Run live verification:")
        print("   python scripts/04_verify_realtime.py --voter-id <name>")

    except ValueError as e:
        print(f"\nCalibration failed: {e}")


if __name__ == "__main__":
    main()
