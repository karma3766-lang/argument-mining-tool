"""
Script 02 — Generate Embeddings
════════════════════════════════════════════════════════════════════
PURPOSE : Load captured images, extract 512-D face embeddings using
          InceptionResnetV1 (VGGFace2 pretrained), and persist them
          to data/embeddings/embeddings.pkl.

          Optionally enroll ALL people found in data/raw/ at once.

USAGE
  # Enroll a single person (uses images from data/raw/<name>/)
  python scripts/02_generate_embeddings.py --name alice

  # Enroll everyone found in data/raw/
  python scripts/02_generate_embeddings.py --all

  # List currently enrolled people
  python scripts/02_generate_embeddings.py --list

  # Re-enroll (overwrite existing)
  python scripts/02_generate_embeddings.py --name alice --overwrite

OUTPUT
  data/embeddings/embeddings.pkl  — updated embedding database

WHAT IS STORED PER PERSON
  mean_embedding  : (512,) numpy array — average of all per-image embeddings
                    Used during live verification (1:1 comparison).
  all_embeddings  : list of (512,) arrays — one per captured image
                    Used during threshold calibration (script 03).
════════════════════════════════════════════════════════════════════
"""

import sys
import os
import argparse
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import config
from src.enrollment import (
    enroll_person,
    generate_embeddings_for_person,
    load_db,
    save_db,
    list_enrolled,
)
from src.utils import get_logger

logger = get_logger("Script02")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate and store face embeddings",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--name", "-n",
        help="Person name / voter ID to embed"
    )
    group.add_argument(
        "--all", "-a", action="store_true",
        help="Enroll all subdirectories in data/raw/"
    )
    group.add_argument(
        "--list", "-l", action="store_true",
        help="List currently enrolled identities and exit"
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Overwrite existing enrollment record"
    )
    parser.add_argument(
        "--no-augment", action="store_true",
        help="Disable data augmentation during embedding extraction"
    )
    return parser.parse_args()


def embed_one(name: str, overwrite: bool, augment: bool) -> bool:
    """Generate embeddings for a single person from existing raw images."""
    db  = load_db()
    key = name.lower()

    if key in db and not overwrite:
        print(f"  '{name}' already enrolled (use --overwrite to re-embed)")
        return False

    record = generate_embeddings_for_person(name, augment=augment)
    if record is None:
        print(f"  ✗ Failed to generate embeddings for '{name}'")
        return False

    db[key] = record
    save_db(db)
    print(f"  ✓ '{name}' enrolled — "
          f"{record['image_count']} embeddings, "
          f"mean_embedding shape: {record['mean_embedding'].shape}")
    return True


def main():
    args = parse_args()
    augment = not args.no_augment

    if args.list:
        enrolled = list_enrolled()
        db = load_db()
        print(f"\nEnrolled identities ({len(enrolled)}):")
        for name in enrolled:
            rec = db[name]
            print(f"  • {name:20s}  images={rec['image_count']:4d}  "
                  f"date={rec['enrollment_date'][:10]}")
        if not enrolled:
            print("  (none yet — run script 01 first)")
        return

    if args.all:
        # Find all subdirectories in data/raw/
        raw_dirs = [d for d in config.RAW_DIR.iterdir() if d.is_dir()]
        if not raw_dirs:
            print(f"\nNo subdirectories found in {config.RAW_DIR}")
            print("Run script 01 first to capture images.")
            return

        print(f"\nEnrolling {len(raw_dirs)} identit{'y' if len(raw_dirs)==1 else 'ies'}:")
        success, fail = 0, 0
        for d in sorted(raw_dirs):
            name = d.name
            print(f"\n[{name}]")
            ok = embed_one(name, args.overwrite, augment)
            if ok:
                success += 1
            else:
                fail += 1

        print(f"\nDone: {success} enrolled, {fail} skipped/failed")

    elif args.name:
        name = args.name.strip().lower()
        raw_dir = config.RAW_DIR / name
        if not raw_dir.exists():
            print(f"\nNo images found at {raw_dir}")
            print(f"Run script 01 first:  python scripts/01_capture_dataset.py --name {name}")
            return

        imgs = list(raw_dir.glob("*.jpg")) + list(raw_dir.glob("*.png"))
        print(f"\nFound {len(imgs)} images for '{name}'")

        ok = embed_one(name, args.overwrite, augment)
        if ok:
            print(f"\nNext step (optional):")
            print(f"  python scripts/03_calibrate_threshold.py")
            print(f"  (needs ≥ 2 enrolled identities for meaningful calibration)")

    else:
        print("Specify --name <name>, --all, or --list")
        print("Run with --help for usage.")


if __name__ == "__main__":
    main()
