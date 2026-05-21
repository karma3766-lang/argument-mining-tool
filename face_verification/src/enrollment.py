"""
enrollment.py — Voter enrollment: capture images and generate/store embeddings.

Enrollment stores TWO things per identity:
1. mean_embedding  — representative vector used during live verification
2. all_embeddings  — list of per-image vectors used for threshold calibration

Embedding storage format (pickle):
{
    "alice": {
        "mean_embedding"  : np.ndarray (512,),
        "all_embeddings"  : [np.ndarray (512,), ...],   # one per captured image
        "enrollment_date" : str ISO 8601,
        "image_count"     : int,
        "image_dir"       : str,   # path to raw images (relative)
    },
    "bob": { ... },
}

NOTE: Raw images are kept only for re-enrollment / audit purposes.
      In a production system, discard them after embedding generation
      and store only the AES-256-GCM encrypted embeddings.
"""

import os
import cv2
import time
import pickle
import datetime
import numpy as np
import torch
from pathlib import Path
from typing import List, Optional, Dict, Any

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.face_detector import FaceDetector
from src.embedding_extractor import EmbeddingExtractor, aggregate_embeddings
from src.utils import (
    get_logger, draw_box, draw_text, draw_status_bar,
    check_quality, quality_score, blur_score
)

logger = get_logger("Enrollment", config.LOGS_DIR)


# ─────────────────────────────────────────────────────────────────
# Database helpers
# ─────────────────────────────────────────────────────────────────

def load_db() -> Dict[str, Any]:
    """Load the embedding database from disk.  Returns empty dict if missing."""
    path = config.EMBEDDINGS_FILE
    if path.exists():
        with open(path, "rb") as f:
            db = pickle.load(f)
        logger.info(f"Loaded embedding DB: {len(db)} identit{'y' if len(db)==1 else 'ies'}")
        return db
    return {}


def save_db(db: Dict[str, Any]) -> None:
    """Persist the embedding database to disk."""
    path = config.EMBEDDINGS_FILE
    with open(path, "wb") as f:
        pickle.dump(db, f, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info(f"Saved embedding DB → {path}  ({len(db)} identities)")


def list_enrolled() -> List[str]:
    """Return a sorted list of currently enrolled identity names."""
    db = load_db()
    return sorted(db.keys())


def is_enrolled(name: str) -> bool:
    db = load_db()
    return name.lower() in db


def delete_enrollment(name: str) -> bool:
    """Remove an enrollment.  Returns True if found and deleted."""
    db = load_db()
    key = name.lower()
    if key not in db:
        return False
    del db[key]
    save_db(db)
    logger.info(f"Deleted enrollment: {name}")
    return True


# ─────────────────────────────────────────────────────────────────
# Augmentation helpers  (applied during embedding generation)
# ─────────────────────────────────────────────────────────────────

def _augment_image(img_bgr: np.ndarray) -> List[np.ndarray]:
    """
    Return a list of augmented variants of a captured face image.

    Augmentations used:
    - Original
    - Horizontal flip (simulates mirror / slight angle)
    - Small brightness shift (+20)
    - Small brightness shift (-20)

    NOT used: heavy rotations, crops, or blurs — those would degrade
    embedding quality more than they help with robustness.
    """
    variants = [img_bgr]

    # Horizontal flip
    variants.append(cv2.flip(img_bgr, 1))

    # Brightness +20
    bright_up = np.clip(img_bgr.astype(np.int16) + 20, 0, 255).astype(np.uint8)
    variants.append(bright_up)

    # Brightness -20
    bright_dn = np.clip(img_bgr.astype(np.int16) - 20, 0, 255).astype(np.uint8)
    variants.append(bright_dn)

    return variants


# ─────────────────────────────────────────────────────────────────
# Core enrollment functions
# ─────────────────────────────────────────────────────────────────

def capture_images_for_person(
    name: str,
    count: int = config.CAPTURE_COUNT,
    camera_index: int = config.CAMERA_INDEX,
    delay_sec: float = config.CAPTURE_DELAY_SEC,
    output_dir: Optional[Path] = None,
) -> List[Path]:
    """
    Open the webcam and capture `count` quality-approved face images.

    Shows a live preview window with:
    - Face bounding box
    - Quality gate status
    - Capture progress counter

    Returns list of saved image paths.
    """
    if output_dir is None:
        output_dir = config.RAW_DIR / name.lower()
    output_dir.mkdir(parents=True, exist_ok=True)

    detector  = FaceDetector()
    cap       = cv2.VideoCapture(camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  config.CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, config.CAMERA_FPS)

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {camera_index}")

    saved_paths = []
    last_capture = 0.0
    frame_idx    = 0

    print(f"\n{'='*60}")
    print(f"  ENROLLMENT: {name}")
    print(f"  Target: {count} images | Look at the camera naturally")
    print(f"  Vary your angle slightly between shots")
    print(f"  Press 'q' to abort")
    print(f"{'='*60}\n")

    while len(saved_paths) < count:
        ret, frame = cap.read()
        if not ret:
            continue

        frame_idx += 1
        display = frame.copy()

        detection = detector.detect_best(frame)

        if detection is None:
            draw_text(display, "No face detected — look at camera",
                      (10, 40), color="yellow")
        else:
            x1, y1, x2, y2 = detection.box
            quality_ok, reasons = check_quality(
                frame, detection.box,
                blur_thresh=config.BLUR_THRESHOLD,
                brightness_min=config.BRIGHTNESS_MIN,
                brightness_max=config.BRIGHTNESS_MAX,
                min_face_px=config.MIN_FACE_SIZE_PX,
            )
            q_score = quality_score(frame, detection.box)

            # Box colour: green if ready, yellow if quality issues
            box_color = "green" if quality_ok else "yellow"
            label     = f"Prob:{detection.prob:.2f} Q:{q_score:.2f}"
            draw_box(display, detection.box, color=box_color, label=label)

            if not quality_ok:
                draw_text(display, f"Fix: {', '.join(reasons)}", (10, 40),
                          color="yellow")
            else:
                now = time.time()
                if now - last_capture >= delay_sec:
                    # Save image
                    ts = int(now * 1000)
                    img_path = output_dir / f"{ts}.jpg"
                    cv2.imwrite(str(img_path), frame)
                    saved_paths.append(img_path)
                    last_capture = now
                    logger.debug(f"Captured {img_path.name}")

        # Status overlay
        progress = len(saved_paths)
        status_lines = [
            (f"Enrolling: {name}", "white"),
            (f"Captured: {progress}/{count}", "cyan" if progress < count else "green"),
            (f"Press 'q' to abort", "white"),
        ]
        draw_status_bar(display, status_lines)

        # Progress bar
        bar_val = len(saved_paths) / count
        h, w = display.shape[:2]
        draw_progress_bar_simple(display, bar_val, (10, h - 20, w - 20, 12))

        cv2.imshow(f"Enrolling: {name}", display)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\nEnrollment aborted by user.")
            break

    cap.release()
    cv2.destroyAllWindows()

    print(f"\nCapture complete: {len(saved_paths)}/{count} images saved to {output_dir}")
    return saved_paths


def generate_embeddings_for_person(
    name: str,
    image_paths: Optional[List[Path]] = None,
    augment: bool = config.AUGMENT_ENROLLMENT,
) -> Optional[Dict[str, Any]]:
    """
    Generate and return an enrollment record for one person.

    Loads images from disk (or uses provided paths), extracts embeddings,
    and returns the record to be stored in the DB.

    Parameters
    ----------
    name : str
        Identity name / voter ID.
    image_paths : list of Path, optional
        If None, loads all .jpg files from data/raw/<name>/
    augment : bool
        If True, augment each image before extraction for more robust embeddings.

    Returns
    -------
    dict with keys: mean_embedding, all_embeddings, enrollment_date, image_count, image_dir
    None if fewer than 3 valid embeddings could be extracted.
    """
    detector  = FaceDetector()
    extractor = EmbeddingExtractor()

    if image_paths is None:
        img_dir = config.RAW_DIR / name.lower()
        image_paths = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))

    if not image_paths:
        logger.error(f"No images found for {name}")
        return None

    print(f"\nGenerating embeddings for '{name}' from {len(image_paths)} images…")

    all_embeddings = []

    for i, path in enumerate(image_paths):
        img_bgr = cv2.imread(str(path))
        if img_bgr is None:
            logger.warning(f"Cannot read {path}")
            continue

        variants = _augment_image(img_bgr) if augment else [img_bgr]

        for variant in variants:
            tensor = detector.get_normalized_tensor(variant)
            if tensor is None:
                continue   # MTCNN found no face in this variant

            emb = extractor.embed(tensor)
            if emb is not None:
                all_embeddings.append(emb)

        if (i + 1) % 5 == 0:
            print(f"  Processed {i+1}/{len(image_paths)} images, "
                  f"{len(all_embeddings)} valid embeddings so far…")

    if len(all_embeddings) < 3:
        logger.error(f"Only {len(all_embeddings)} embeddings extracted for {name}. "
                     "Need at least 3.  Re-capture images with better lighting/angle.")
        return None

    mean_emb = aggregate_embeddings(all_embeddings)

    record = {
        "mean_embedding":  mean_emb,
        "all_embeddings":  all_embeddings,
        "enrollment_date": datetime.datetime.utcnow().isoformat(),
        "image_count":     len(all_embeddings),
        "image_dir":       str(config.RAW_DIR / name.lower()),
    }

    print(f"  Done: {len(all_embeddings)} embeddings → 1 mean embedding (512-D)")
    return record


def enroll_person(
    name: str,
    capture: bool = True,
    overwrite: bool = False,
) -> bool:
    """
    Full enrollment pipeline: capture (optional) + embed + save.

    Parameters
    ----------
    name : str
        Voter ID or name. Used as the key in the database.
    capture : bool
        If True, open webcam to capture new images.
        If False, use existing images in data/raw/<name>/
    overwrite : bool
        If True, replace existing enrollment.

    Returns
    -------
    True on success, False on failure.
    """
    key = name.lower()
    db  = load_db()

    if key in db and not overwrite:
        print(f"'{name}' is already enrolled. Use overwrite=True to re-enroll.")
        return False

    if capture:
        paths = capture_images_for_person(name)
        if len(paths) < 5:
            print(f"Too few images captured ({len(paths)}). Enrollment aborted.")
            return False
    else:
        paths = None   # generate_embeddings will scan the raw directory

    record = generate_embeddings_for_person(name, image_paths=paths)
    if record is None:
        return False

    db[key] = record
    save_db(db)
    print(f"\n✓ '{name}' enrolled successfully ({record['image_count']} embeddings)")
    return True


# ─────────────────────────────────────────────────────────────────
# Small helper (avoids circular import with utils.draw_progress_bar)
# ─────────────────────────────────────────────────────────────────

def draw_progress_bar_simple(
    frame: np.ndarray,
    value: float,
    rect: tuple,  # (x, y, w, h)
) -> None:
    x, y, w, h = rect
    cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 255), 1)
    filled = int(w * max(0, min(1, value)))
    if filled > 0:
        cv2.rectangle(frame, (x, y), (x + filled, y + h), (0, 220, 0), -1)
