"""
utils.py — Shared helper functions for the face verification pipeline.

Covers:
- Colour-space conversion (BGR ↔ RGB)
- Image quality metrics (blur, brightness)
- Composite quality score
- OpenCV drawing helpers for real-time UI overlays
- Logging setup
"""

import logging
import time
import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, Optional


# ─────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────

def get_logger(name: str, log_dir: Optional[Path] = None, level=logging.INFO) -> logging.Logger:
    """Return a logger that writes to console and optionally to a file."""
    logger = logging.getLogger(name)
    logger.setLevel(level)

    if logger.handlers:          # Avoid duplicate handlers on re-import
        return logger

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                            datefmt="%H:%M:%S")

    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    if log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_dir / f"{name}.log")
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger


# ─────────────────────────────────────────────────────────────────
# Colour-space conversions
# ─────────────────────────────────────────────────────────────────

def bgr_to_rgb(frame: np.ndarray) -> np.ndarray:
    """OpenCV BGR → RGB (in-place safe copy)."""
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def rgb_to_bgr(frame: np.ndarray) -> np.ndarray:
    """RGB → BGR."""
    return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)


# ─────────────────────────────────────────────────────────────────
# Quality metrics
# ─────────────────────────────────────────────────────────────────

def blur_score(image: np.ndarray) -> float:
    """
    Laplacian variance — higher means sharper.
    Values below ~80 indicate noticeable blur.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def brightness_score(image: np.ndarray) -> float:
    """Mean pixel brightness in [0, 255]."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return float(np.mean(gray))


def face_size_score(bbox: Tuple[int, int, int, int]) -> int:
    """Minimum side length of the face bounding box in pixels."""
    x1, y1, x2, y2 = bbox
    return min(abs(x2 - x1), abs(y2 - y1))


def quality_score(
    image: np.ndarray,
    bbox: Optional[Tuple[int, int, int, int]] = None,
    blur_weight: float = 0.5,
    brightness_weight: float = 0.3,
    size_weight: float = 0.2,
) -> float:
    """
    Composite quality score in [0, 1].

    Combines blur sharpness, brightness normalisation, and face size.
    Use this to pick the best frame from a rolling window.
    """
    # Blur score: normalise to [0, 1]; cap at 500 Laplacian variance
    bscore = min(blur_score(image), 500.0) / 500.0

    # Brightness score: penalise if too dark or too bright
    bright = brightness_score(image)
    brt_score = 1.0 - abs(bright - 128.0) / 128.0   # peaks at brightness=128

    # Face size score: normalise; ideal ≥ 200 px
    if bbox is not None:
        size = face_size_score(bbox)
        size_norm = min(size, 200) / 200.0
    else:
        size_norm = 0.5  # neutral if no bbox supplied

    return (blur_weight * bscore +
            brightness_weight * brt_score +
            size_weight * size_norm)


def check_quality(
    image: np.ndarray,
    bbox: Optional[Tuple[int, int, int, int]] = None,
    blur_thresh: float = 80.0,
    brightness_min: float = 40.0,
    brightness_max: float = 220.0,
    min_face_px: int = 80,
) -> Tuple[bool, list]:
    """
    Hard quality gate. Returns (passed, list_of_failure_reasons).

    Use this to reject frames outright before embedding extraction.
    """
    reasons = []

    if blur_score(image) < blur_thresh:
        reasons.append("BLUR")

    bright = brightness_score(image)
    if bright < brightness_min:
        reasons.append("TOO_DARK")
    elif bright > brightness_max:
        reasons.append("TOO_BRIGHT")

    if bbox is not None and face_size_score(bbox) < min_face_px:
        reasons.append("FACE_TOO_SMALL")

    return len(reasons) == 0, reasons


# ─────────────────────────────────────────────────────────────────
# OpenCV drawing helpers
# ─────────────────────────────────────────────────────────────────

COLOUR = {
    "green":  (0, 220, 0),
    "red":    (0, 0, 220),
    "yellow": (0, 210, 255),
    "white":  (255, 255, 255),
    "black":  (0, 0, 0),
    "cyan":   (255, 200, 0),
    "orange": (0, 140, 255),
}


def draw_box(
    frame: np.ndarray,
    bbox: Tuple[int, int, int, int],
    color: str = "green",
    thickness: int = 2,
    label: Optional[str] = None,
) -> None:
    """Draw a bounding box and optional label on frame (in-place)."""
    x1, y1, x2, y2 = [int(v) for v in bbox]
    c = COLOUR.get(color, COLOUR["green"])
    cv2.rectangle(frame, (x1, y1), (x2, y2), c, thickness)

    if label:
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), _ = cv2.getTextSize(label, font, 0.55, 1)
        # Background rectangle for text readability
        cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), c, -1)
        cv2.putText(frame, label, (x1 + 2, y1 - 4), font, 0.55,
                    COLOUR["black"], 1, cv2.LINE_AA)


def draw_text(
    frame: np.ndarray,
    text: str,
    pos: Tuple[int, int],
    color: str = "white",
    scale: float = 0.6,
    thickness: int = 1,
    background: bool = True,
) -> None:
    """Draw text with optional dark background for readability (in-place)."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    c = COLOUR.get(color, COLOUR["white"])
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    x, y = pos

    if background:
        cv2.rectangle(frame, (x - 2, y - th - 4), (x + tw + 4, y + 4),
                      COLOUR["black"], -1)

    cv2.putText(frame, text, (x, y), font, scale, c, thickness, cv2.LINE_AA)


def draw_status_bar(
    frame: np.ndarray,
    lines: list,
    start_y: int = 20,
    line_height: int = 25,
) -> None:
    """Draw multiple status lines in the top-left corner."""
    for i, (text, color) in enumerate(lines):
        draw_text(frame, text, (10, start_y + i * line_height), color=color)


def draw_progress_bar(
    frame: np.ndarray,
    value: float,          # 0.0 – 1.0
    bbox: Tuple[int, int, int, int],  # (x, y, w, h) of the bar
    color: str = "green",
) -> None:
    """Draw a horizontal progress bar."""
    x, y, w, h = bbox
    cv2.rectangle(frame, (x, y), (x + w, y + h), COLOUR["white"], 1)
    filled_w = int(w * max(0.0, min(1.0, value)))
    if filled_w > 0:
        cv2.rectangle(frame, (x, y), (x + filled_w, y + h), COLOUR[color], -1)


# ─────────────────────────────────────────────────────────────────
# Timing utilities
# ─────────────────────────────────────────────────────────────────

class Timer:
    """Simple context-manager / manual timer."""

    def __init__(self):
        self._start = None

    def start(self):
        self._start = time.perf_counter()
        return self

    def elapsed(self) -> float:
        """Seconds since start()."""
        return time.perf_counter() - self._start

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        pass
