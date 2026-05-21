"""
face_detector.py — Face detection and alignment using MTCNN.

Uses facenet-pytorch's MTCNN which performs:
1. P-Net  — proposal network, initial candidates
2. R-Net  — refinement
3. O-Net  — output + 5 facial landmark estimation

The 5 landmarks (left eye, right eye, nose, left mouth, right mouth)
are used to align the face to a canonical 160×160 crop before
embedding extraction.  Alignment is critical — skipping it drops
verification accuracy by 5–15%.

Output contract:
    detect()     → list[Detection]
    detect_best()→ Detection | None   (largest confident face)

Detection = {
    "box"       : (x1, y1, x2, y2),
    "prob"      : float,
    "landmarks" : np.ndarray (5, 2),
    "face_img"  : np.ndarray (160, 160, 3) RGB — aligned crop
}
"""

import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch
from facenet_pytorch import MTCNN
from PIL import Image

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.utils import get_logger, bgr_to_rgb

logger = get_logger("FaceDetector")


@dataclass
class Detection:
    box:        Tuple[int, int, int, int]   # (x1, y1, x2, y2)
    prob:       float
    landmarks:  np.ndarray                  # (5, 2) pixel coordinates
    face_img:   np.ndarray                  # (160, 160, 3) RGB aligned crop


class FaceDetector:
    """
    Wraps MTCNN for robust face detection + alignment.

    Parameters
    ----------
    device : str
        "cuda" or "cpu".
    min_face_size : int
        Smallest face (px) to detect.  Smaller → slower but finds tiny faces.
    keep_all : bool
        If True, return all faces; if False, return only the largest.
    """

    def __init__(
        self,
        device: str = config.DEVICE,
        min_face_size: int = config.MTCNN_MIN_FACE_SIZE,
        keep_all: bool = True,
    ):
        self.device = device
        self.keep_all = keep_all

        # MTCNN returns aligned, cropped face tensors in [-1, 1]
        # post_process=False → raw pixel values, easier to visualise
        self._mtcnn = MTCNN(
            image_size=config.IMAGE_SIZE,
            margin=config.MTCNN_MARGIN,
            min_face_size=min_face_size,
            thresholds=config.MTCNN_THRESHOLDS,
            factor=0.709,
            post_process=True,   # normalise to [-1, 1] for embedding model
            keep_all=True,       # always keep all so we can pick the best
            device=device,
        )

        # Separate instance without post_process for getting displayable crops
        self._mtcnn_raw = MTCNN(
            image_size=config.IMAGE_SIZE,
            margin=config.MTCNN_MARGIN,
            min_face_size=min_face_size,
            thresholds=config.MTCNN_THRESHOLDS,
            factor=0.709,
            post_process=False,
            keep_all=True,
            device=device,
        )

        logger.info(f"FaceDetector initialised on {device}")

    # ─────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────

    def detect(self, frame_bgr: np.ndarray) -> List[Detection]:
        """
        Detect all faces in a BGR frame from OpenCV.

        Returns
        -------
        list of Detection dataclasses, sorted by probability descending.
        Empty list if no face found.
        """
        rgb = bgr_to_rgb(frame_bgr)
        pil_img = Image.fromarray(rgb)

        # Get bounding boxes and landmarks
        boxes, probs, landmarks = self._mtcnn.detect(pil_img, landmarks=True)

        if boxes is None or len(boxes) == 0:
            return []

        # Get raw (display) crops for visualisation and quality checks
        raw_crops = self._mtcnn_raw(pil_img)   # tensor (N, 3, H, W) or None
        if raw_crops is None:
            return []

        # Normalise to batch dimension even if single face
        if raw_crops.ndim == 3:
            raw_crops = raw_crops.unsqueeze(0)

        detections = []
        for i, (box, prob, lm) in enumerate(zip(boxes, probs, landmarks)):
            if prob is None or prob < config.MTCNN_THRESHOLDS[-1]:
                continue

            x1, y1, x2, y2 = [int(v) for v in box]

            # Convert raw tensor crop → HWC numpy RGB uint8
            crop_t = raw_crops[i]  # (3, 160, 160) float in [0, 255]
            face_np = crop_t.permute(1, 2, 0).byte().numpy()  # (160, 160, 3)

            detections.append(Detection(
                box=(x1, y1, x2, y2),
                prob=float(prob),
                landmarks=np.array(lm, dtype=np.float32),
                face_img=face_np,
            ))

        # Sort by confidence descending
        detections.sort(key=lambda d: d.prob, reverse=True)
        return detections

    def detect_best(self, frame_bgr: np.ndarray) -> Optional[Detection]:
        """
        Return the single best (highest-confidence, largest) face.

        Prefers largest face to handle cases where a bystander is in frame.
        """
        detections = self.detect(frame_bgr)
        if not detections:
            return None

        # Among high-confidence faces, pick the largest bounding box
        good = [d for d in detections if d.prob >= config.MTCNN_THRESHOLDS[-1]]
        if not good:
            return None

        best = max(good, key=lambda d: _box_area(d.box))
        return best

    def get_normalized_tensor(self, frame_bgr: np.ndarray) -> Optional[torch.Tensor]:
        """
        Return the normalized face tensor (3, 160, 160) in [-1, 1]
        ready for the embedding model.  Returns None if no face detected.
        """
        rgb = bgr_to_rgb(frame_bgr)
        pil_img = Image.fromarray(rgb)
        tensor = self._mtcnn(pil_img)   # (3, 160, 160) or None (or (N, 3, H, W))
        if tensor is None:
            return None
        # If multiple faces returned, take first (highest confidence)
        if tensor.ndim == 4:
            tensor = tensor[0]
        return tensor  # (3, 160, 160)

    def get_normalized_tensors_for_batch(
        self,
        frames_bgr: List[np.ndarray],
    ) -> List[Optional[torch.Tensor]]:
        """Process multiple frames and return their face tensors (for enrollment)."""
        results = []
        for frame in frames_bgr:
            results.append(self.get_normalized_tensor(frame))
        return results


# ─────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────

def _box_area(box: Tuple[int, int, int, int]) -> int:
    x1, y1, x2, y2 = box
    return abs(x2 - x1) * abs(y2 - y1)
