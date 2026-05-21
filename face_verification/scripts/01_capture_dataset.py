"""
Script 01 — Capture Dataset
════════════════════════════════════════════════════════════════════
PURPOSE : Open the webcam and capture 30 quality-approved face images
          for a single person.  Repeat for each person you want to enroll.

USAGE
  python scripts/01_capture_dataset.py --name alice
  python scripts/01_capture_dataset.py --name alice --count 40
  python scripts/01_capture_dataset.py --name alice --camera 1

OUTPUT
  data/raw/<name>/*.jpg   — raw captured images

TIPS FOR GOOD ENROLLMENT QUALITY
  • Sit ~50–80 cm from the camera
  • Ensure even lighting; avoid strong backlighting
  • Vary your head angle slightly between captures (±10–15°)
  • Don't smile in all shots — neutral expression captures more detail
  • Capture with and without glasses if applicable
  • Avoid heavy shadows across the face
════════════════════════════════════════════════════════════════════
"""

import sys
import os
import argparse

# Make sure the project root is on the path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import config
from src.enrollment import capture_images_for_person, list_enrolled


def parse_args():
    parser = argparse.ArgumentParser(
        description="Capture face images for enrollment",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--name", "-n", required=True,
        help="Voter ID or name (e.g. 'alice', 'voter_001')"
    )
    parser.add_argument(
        "--count", "-c", type=int, default=config.CAPTURE_COUNT,
        help=f"Number of images to capture (default: {config.CAPTURE_COUNT})"
    )
    parser.add_argument(
        "--camera", type=int, default=config.CAMERA_INDEX,
        help=f"Camera device index (default: {config.CAMERA_INDEX})"
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Allow overwriting existing images for this name"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    name = args.name.strip().lower()

    # Warn if images already exist
    raw_dir = config.RAW_DIR / name
    if raw_dir.exists() and any(raw_dir.glob("*.jpg")):
        existing = len(list(raw_dir.glob("*.jpg")))
        if not args.overwrite:
            print(f"\nWARNING: {existing} images already exist for '{name}'.")
            print("New images will be added to the existing set.")
            print("Use --overwrite to clear and restart.")
            ans = input("Continue? [y/N]: ").strip().lower()
            if ans != "y":
                print("Aborted.")
                return

    print(f"\nCurrently enrolled: {list_enrolled() or ['(none)']}")
    print(f"\nStarting capture for: {name}")
    print("Controls:")
    print("  q     → Abort capture")
    print("  Space → (auto-capture; no manual trigger needed)")
    print("\nThe system will auto-capture when face quality is good.")

    paths = capture_images_for_person(
        name=name,
        count=args.count,
        camera_index=args.camera,
        delay_sec=config.CAPTURE_DELAY_SEC,
    )

    if len(paths) >= 5:
        print(f"\n✓ Captured {len(paths)} images for '{name}'")
        print(f"  Saved to: {config.RAW_DIR / name}")
        print(f"\nNext step:")
        print(f"  python scripts/02_generate_embeddings.py --name {name}")
    else:
        print(f"\n✗ Only {len(paths)} images captured. Need at least 5.")
        print("  Please re-run script 01 with better lighting/positioning.")


if __name__ == "__main__":
    main()
