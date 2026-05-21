"""
config.py — Central configuration for the face verification pipeline.

Edit these values to tune the system for your environment.
After running script 03 (threshold calibration), update
THRESHOLD_ACCEPT and THRESHOLD_BORDERLINE with calibrated values.
"""

import os
import torch
from pathlib import Path

# ─────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────
BASE_DIR        = Path(__file__).parent
DATA_DIR        = BASE_DIR / "data"
RAW_DIR         = DATA_DIR / "raw"          # data/raw/<person_name>/*.jpg
EMBEDDINGS_DIR  = DATA_DIR / "embeddings"   # data/embeddings/embeddings.pkl
MODELS_DIR      = BASE_DIR / "models"       # exported ONNX models
LOGS_DIR        = BASE_DIR / "logs"
OUTPUTS_DIR     = BASE_DIR / "outputs"      # plots, calibration results

# Auto-create all directories on import
for _d in [RAW_DIR, EMBEDDINGS_DIR, MODELS_DIR, LOGS_DIR, OUTPUTS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

EMBEDDINGS_FILE = EMBEDDINGS_DIR / "embeddings.pkl"
ONNX_EMBEDDER   = MODELS_DIR / "facenet_int8.onnx"

# ─────────────────────────────────────────────────────────────────
# Device
# ─────────────────────────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ─────────────────────────────────────────────────────────────────
# Model settings
# ─────────────────────────────────────────────────────────────────
# InceptionResnetV1 pretrained on VGGFace2 → 512-dim embeddings
EMBEDDING_DIM       = 512
IMAGE_SIZE          = 160       # MTCNN crops to 160×160

# MTCNN face detector
MTCNN_MIN_FACE_SIZE = 40        # Minimum face size (px) detected
MTCNN_THRESHOLDS    = [0.6, 0.7, 0.7]   # P, R, O-net thresholds
MTCNN_MARGIN        = 14        # Pixel margin around detected face

# ─────────────────────────────────────────────────────────────────
# Verification thresholds  ← UPDATE after running script 03
# ─────────────────────────────────────────────────────────────────
# Cosine similarity range: [-1, 1]
# Same person: typically 0.55–0.95
# Different person: typically 0.00–0.50
THRESHOLD_ACCEPT        = 0.75  # ≥ this → ACCEPT
THRESHOLD_BORDERLINE    = 0.60  # < ACCEPT and ≥ this → MANUAL_REVIEW
                                 # < BORDERLINE → REJECT

# ─────────────────────────────────────────────────────────────────
# Quality gate
# ─────────────────────────────────────────────────────────────────
BLUR_THRESHOLD          = 80.0  # Laplacian variance; below → blur reject
MIN_FACE_SIZE_PX        = 80    # Face bounding-box min dimension (px)
BRIGHTNESS_MIN          = 40    # Mean pixel brightness lower bound
BRIGHTNESS_MAX          = 220   # Mean pixel brightness upper bound
MAX_YAW_DEGREES         = 30    # Head yaw tolerance

# ─────────────────────────────────────────────────────────────────
# Liveness / anti-spoofing
# ─────────────────────────────────────────────────────────────────
EAR_BLINK_THRESHOLD     = 0.22  # Eye Aspect Ratio below → eye closed
BLINK_CONSEC_FRAMES     = 2     # Consecutive frames EAR must be low
REQUIRED_BLINKS         = 2     # Blinks needed to pass liveness
LIVENESS_TIMEOUT_SEC    = 12.0  # Seconds voter has to complete liveness

# ─────────────────────────────────────────────────────────────────
# Verification session
# ─────────────────────────────────────────────────────────────────
VERIFICATION_TIMEOUT    = 15.0  # Total seconds for one verification attempt
FRAME_SKIP              = 2     # Process every Nth frame (reduces CPU load)
MAX_VERIFY_ATTEMPTS     = 3     # Retries before final REJECT

# ─────────────────────────────────────────────────────────────────
# Enrollment (dataset capture)
# ─────────────────────────────────────────────────────────────────
CAPTURE_COUNT           = 30    # Images to capture per person
CAPTURE_DELAY_SEC       = 0.4   # Minimum seconds between captures
AUGMENT_ENROLLMENT      = True  # Apply augmentation during embedding gen

# ─────────────────────────────────────────────────────────────────
# Threshold calibration
# ─────────────────────────────────────────────────────────────────
TARGET_FAR              = 0.001 # 0.1% false acceptance rate for voting
MAX_IMPOSTOR_PAIRS      = 5000  # Cap random impostor pairs for speed

# ─────────────────────────────────────────────────────────────────
# Camera
# ─────────────────────────────────────────────────────────────────
CAMERA_INDEX            = 0     # 0 = default webcam
CAMERA_WIDTH            = 640
CAMERA_HEIGHT           = 480
CAMERA_FPS              = 30
