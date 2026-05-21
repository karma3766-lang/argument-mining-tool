"""
face_verification.src
─────────────────────
Modular components for the face verification pipeline.

Import order matters for avoiding circular imports:
    utils → face_detector → embedding_extractor
    liveness_detector (standalone)
    enrollment (uses all above)
    verification (uses all above)
    threshold_calibrator (standalone analysis)
"""

from .utils import (
    bgr_to_rgb,
    rgb_to_bgr,
    draw_box,
    draw_text,
    quality_score,
    blur_score,
    brightness_score,
)

from .face_detector import FaceDetector
from .embedding_extractor import EmbeddingExtractor
from .liveness_detector import LivenessDetector
from .verification import FaceVerifier, VerificationResult, Decision

__all__ = [
    "FaceDetector",
    "EmbeddingExtractor",
    "LivenessDetector",
    "FaceVerifier",
    "VerificationResult",
    "Decision",
    "bgr_to_rgb",
    "rgb_to_bgr",
    "draw_box",
    "draw_text",
    "quality_score",
    "blur_score",
    "brightness_score",
]
