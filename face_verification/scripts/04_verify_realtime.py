"""
Script 04 — Real-Time Face Verification
════════════════════════════════════════════════════════════════════
PURPOSE : Perform a live 1:1 face verification session using the webcam.

          The voter presents their ID (name/voter_id).
          The system ONLY compares their live face against that ONE
          pre-enrolled embedding — this is verification, not search.

FLOW
  Phase 1  LIVENESS CHECK
    • Prompt voter to blink (eye blink counter via MediaPipe)
    • Texture heuristic runs passively
    • Must complete within LIVENESS_TIMEOUT_SEC seconds

  Phase 2  EMBEDDING COMPARISON
    • Best quality frame (sharpest, best-lit, most frontal) is selected
    • InceptionResnetV1 extracts 512-D embedding
    • Cosine similarity vs enrolled embedding
    • Three-zone threshold decision: ACCEPT / MANUAL_REVIEW / REJECT

USAGE
  python scripts/04_verify_realtime.py --voter-id alice
  python scripts/04_verify_realtime.py --voter-id alice --camera 1
  python scripts/04_verify_realtime.py --voter-id alice --attempts 3

CONTROLS (during verification window)
  q → abort session

OUTPUT
  Console: decision, score, latency
  Screen : result overlay (3-second display)
  Log    : written to logs/Verification.log
════════════════════════════════════════════════════════════════════
"""

import sys
import os
import argparse
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import config
from src.verification import FaceVerifier, Decision
from src.enrollment import list_enrolled


def parse_args():
    parser = argparse.ArgumentParser(
        description="Real-time 1:1 face verification",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--voter-id", "-v", required=True,
        help="Voter ID / name to verify against (must be enrolled)"
    )
    parser.add_argument(
        "--camera", type=int, default=config.CAMERA_INDEX,
        help=f"Camera device index (default: {config.CAMERA_INDEX})"
    )
    parser.add_argument(
        "--attempts", type=int, default=config.MAX_VERIFY_ATTEMPTS,
        help=f"Max attempts before final rejection (default: {config.MAX_VERIFY_ATTEMPTS})"
    )
    parser.add_argument(
        "--no-window", action="store_true",
        help="Run headless (no OpenCV window) — useful for server / RPi"
    )
    parser.add_argument(
        "--timeout", type=float, default=config.VERIFICATION_TIMEOUT,
        help=f"Session timeout in seconds (default: {config.VERIFICATION_TIMEOUT})"
    )
    return parser.parse_args()


def print_result_banner(result, attempt: int, max_attempts: int) -> None:
    """Print a clear terminal banner for the verification result."""
    d = result.decision
    score_str = (f"{result.cosine_similarity:.4f}"
                 if result.cosine_similarity > -900 else "N/A")

    COLOUR_CODES = {
        Decision.ACCEPT:        "\033[92m",    # bright green
        Decision.MANUAL_REVIEW: "\033[93m",    # yellow
        Decision.REJECT:        "\033[91m",    # bright red
        Decision.LIVENESS_FAIL: "\033[91m",
        Decision.QUALITY_FAIL:  "\033[90m",    # grey
        Decision.TIMEOUT:       "\033[90m",
        Decision.NOT_ENROLLED:  "\033[95m",    # magenta
        Decision.SPOOF:         "\033[91m",
    }
    RESET = "\033[0m"
    cc = COLOUR_CODES.get(d, "")

    width = 58
    print("\n" + "═" * width)
    print(f"  {cc}DECISION: {d.value}{RESET}")
    print(f"  Voter ID   : {result.voter_id}")
    print(f"  Score      : {score_str}  "
          f"(accept ≥ {config.THRESHOLD_ACCEPT:.4f})")
    print(f"  Liveness   : {'PASSED' if result.liveness_passed else 'FAILED'}")
    print(f"  Latency    : {result.latency_ms:.0f} ms")
    print(f"  Frames     : {result.frame_count}")
    print(f"  Attempt    : {attempt}/{max_attempts}")
    if result.quality_flags:
        print(f"  Flags      : {', '.join(result.quality_flags)}")
    print("═" * width)

    if d == Decision.ACCEPT:
        print(f"\n  {cc}✓ ACCESS GRANTED — {result.voter_id} may proceed{RESET}\n")
    elif d == Decision.MANUAL_REVIEW:
        print(f"\n  \033[93m⚠ MANUAL REVIEW REQUIRED — poll worker must verify{RESET}\n")
    elif d == Decision.LIVENESS_FAIL:
        print(f"\n  \033[91m✗ LIVENESS CHECK FAILED — possible spoofing attempt{RESET}\n")
    elif d == Decision.NOT_ENROLLED:
        print(f"\n  \033[95m✗ IDENTITY NOT ENROLLED — run scripts 01+02 first{RESET}\n")
    else:
        print(f"\n  \033[91m✗ ACCESS DENIED{RESET}\n")


def main():
    args = parse_args()
    voter_id = args.voter_id.strip().lower()

    # Pre-flight: check enrolled
    enrolled = list_enrolled()
    if voter_id not in enrolled:
        print(f"\nERROR: '{voter_id}' is not enrolled.")
        print(f"Enrolled: {enrolled or ['(none)']}")
        print(f"\nRun:")
        print(f"  python scripts/01_capture_dataset.py --name {voter_id}")
        print(f"  python scripts/02_generate_embeddings.py --name {voter_id}")
        return

    print(f"\n{'─'*58}")
    print(f"  FACE VERIFICATION SESSION")
    print(f"  Voter ID  : {voter_id}")
    print(f"  Thresholds: ACCEPT≥{config.THRESHOLD_ACCEPT:.4f}  "
          f"REVIEW≥{config.THRESHOLD_BORDERLINE:.4f}")
    print(f"  Liveness  : {config.REQUIRED_BLINKS} blink(s) required")
    print(f"  Timeout   : {args.timeout:.0f}s")
    print(f"{'─'*58}")
    print(f"\n  Instructions:")
    print(f"  1. Look directly at the camera")
    print(f"  2. Blink naturally {config.REQUIRED_BLINKS}x when prompted")
    print(f"  3. Keep your face in the frame")
    print(f"\n  Press 'q' in the video window to abort\n")

    verifier = FaceVerifier()
    final_decision = None

    for attempt in range(1, args.attempts + 1):
        if attempt > 1:
            print(f"\nAttempt {attempt}/{args.attempts}…")
            time.sleep(1.0)

        result = verifier.verify_interactive(
            voter_id=voter_id,
            camera_index=args.camera,
            timeout_sec=args.timeout,
            show_window=not args.no_window,
        )

        print_result_banner(result, attempt, args.attempts)
        final_decision = result.decision

        # Stop retrying on definitive outcomes
        if result.decision in (
            Decision.ACCEPT,
            Decision.MANUAL_REVIEW,
            Decision.NOT_ENROLLED,
            Decision.SPOOF,
        ):
            break

        # Give the voter a moment to reposition before retry
        if attempt < args.attempts:
            print(f"  Retrying in 2 seconds… (adjust lighting/position)")
            time.sleep(2.0)

    # ── Final summary ──────────────────────────────────────────────
    print(f"\n  FINAL OUTCOME: {final_decision.value if final_decision else 'N/A'}")
    print(f"  Timestamp   : {time.strftime('%Y-%m-%d %H:%M:%S')}\n")


if __name__ == "__main__":
    main()
