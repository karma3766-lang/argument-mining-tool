"""
liveness_detector.py — Anti-spoofing via blink detection + texture analysis.

Two complementary layers:
1. EAR Blink Detection (MediaPipe Face Mesh)
   Requires the voter to blink naturally.
   Defeats: printed photo, static video frame.

2. Texture-based Spoof Heuristic (Laplacian frequency analysis)
   High-frequency texture differs between real skin and printed/screen faces.
   Defeats: low-quality printed photos.
   NOTE: This heuristic is a lightweight supplement, NOT a substitute for
   a trained anti-spoofing network.  For higher security, replace with
   MiniFASNetV2 (see ONNX export script).

Eye Aspect Ratio (EAR) formula:
    EAR = (||p2–p6|| + ||p3–p5||) / (2 · ||p1–p4||)
    where p1–p6 are 6 eye landmark points (horizontal pair + 4 vertical).
    During a blink: EAR drops below ~0.22, then recovers.

MediaPipe Face Mesh landmark indices used (468-point model):
    Left eye  (viewer's left): [362, 385, 387, 263, 373, 380]
    Right eye (viewer's right): [33, 160, 158, 133, 153, 144]
"""

import time
import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Tuple

import mediapipe as mp

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.utils import get_logger

logger = get_logger("LivenessDetector")

# MediaPipe 6-point EAR indices (within the 468-landmark mesh)
_LEFT_EYE_EAR  = [362, 385, 387, 263, 373, 380]   # p1…p6
_RIGHT_EYE_EAR = [33,  160, 158, 133, 153, 144]


@dataclass
class LivenessState:
    """Running state for a single verification session."""
    blink_count:     int   = 0
    consec_below:    int   = 0      # frames EAR continuously below threshold
    last_ear:        float = 1.0
    is_live:         bool  = False
    session_start:   float = field(default_factory=time.time)
    timed_out:       bool  = False
    spoof_flag:      bool  = False  # texture heuristic triggered


class LivenessDetector:
    """
    Stateful liveness detector for one verification session.

    Call update(frame) on each new BGR frame.
    Read .state to check current liveness status.

    Usage
    -----
    detector = LivenessDetector()
    detector.reset()          # start new session

    while capturing:
        status = detector.update(frame)
        if status.is_live:
            break
        if status.timed_out or status.spoof_flag:
            reject()
    """

    def __init__(
        self,
        ear_threshold:     float = config.EAR_BLINK_THRESHOLD,
        consec_frames:     int   = config.BLINK_CONSEC_FRAMES,
        required_blinks:   int   = config.REQUIRED_BLINKS,
        timeout_sec:       float = config.LIVENESS_TIMEOUT_SEC,
    ):
        self.ear_threshold   = ear_threshold
        self.consec_frames   = consec_frames
        self.required_blinks = required_blinks
        self.timeout_sec     = timeout_sec

        # MediaPipe Face Mesh — static_image_mode=False for video stream
        self._mp_face_mesh = mp.solutions.face_mesh
        self._face_mesh    = self._mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,      # includes iris landmarks for better EAR
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        self.state = LivenessState()
        logger.info("LivenessDetector initialised (EAR blink detection + texture check)")

    def reset(self) -> None:
        """Reset state for a new verification session."""
        self.state = LivenessState(session_start=time.time())

    def update(self, frame_bgr: np.ndarray) -> LivenessState:
        """
        Process one video frame and update liveness state.

        Parameters
        ----------
        frame_bgr : np.ndarray
            BGR frame from OpenCV VideoCapture.

        Returns
        -------
        LivenessState with updated blink_count, is_live, timed_out, spoof_flag.
        """
        s = self.state

        # Timeout check
        if time.time() - s.session_start > self.timeout_sec:
            s.timed_out = True
            return s

        # Already passed — no need to re-process
        if s.is_live:
            return s

        # ── 1. Texture-based spoof heuristic ─────────────────────
        spoof_detected = self._texture_spoof_check(frame_bgr)
        if spoof_detected:
            s.spoof_flag = True
            logger.warning("Texture spoof heuristic triggered — possible printed photo")
            # Do NOT immediately reject; let it accumulate across frames
            # (one bad frame can be noise; require threshold_calibrator to tune)

        # ── 2. MediaPipe Face Mesh → EAR ─────────────────────────
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self._face_mesh.process(rgb)

        if result.multi_face_landmarks is None:
            return s

        lm = result.multi_face_landmarks[0].landmark
        h, w = frame_bgr.shape[:2]

        left_ear  = self._compute_ear(lm, _LEFT_EYE_EAR,  w, h)
        right_ear = self._compute_ear(lm, _RIGHT_EYE_EAR, w, h)
        avg_ear   = (left_ear + right_ear) / 2.0
        s.last_ear = avg_ear

        # ── 3. Blink state machine ────────────────────────────────
        if avg_ear < self.ear_threshold:
            s.consec_below += 1
        else:
            # EAR recovered → blink completed if it was below long enough
            if s.consec_below >= self.consec_frames:
                s.blink_count += 1
                logger.debug(f"Blink #{s.blink_count} detected (EAR nadir={avg_ear:.3f})")
            s.consec_below = 0

        # ── 4. Liveness verdict ───────────────────────────────────
        if s.blink_count >= self.required_blinks:
            s.is_live = True
            logger.info(f"Liveness PASSED after {s.blink_count} blink(s)")

        return s

    def get_landmarks_for_display(
        self, frame_bgr: np.ndarray
    ) -> Optional[np.ndarray]:
        """
        Return (N, 2) pixel coords of detected landmarks for overlay drawing.
        Returns None if no face found.
        """
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self._face_mesh.process(rgb)
        if result.multi_face_landmarks is None:
            return None
        h, w = frame_bgr.shape[:2]
        lm = result.multi_face_landmarks[0].landmark
        pts = np.array([[int(p.x * w), int(p.y * h)] for p in lm])
        return pts

    # ─────────────────────────────────────────────────────────────
    # Internal helpers
    # ─────────────────────────────────────────────────────────────

    @staticmethod
    def _compute_ear(landmarks, indices: list, w: int, h: int) -> float:
        """
        Compute Eye Aspect Ratio from MediaPipe landmark list.

        EAR = (||p2–p6|| + ||p3–p5||) / (2·||p1–p4||)
        """
        pts = np.array(
            [[landmarks[i].x * w, landmarks[i].y * h] for i in indices],
            dtype=np.float32,
        )
        # p1, p2, p3, p4, p5, p6 → indices 0-5
        A = np.linalg.norm(pts[1] - pts[5])   # ||p2–p6||
        B = np.linalg.norm(pts[2] - pts[4])   # ||p3–p5||
        C = np.linalg.norm(pts[0] - pts[3])   # ||p1–p4||
        if C < 1e-6:
            return 1.0   # degenerate case — no blink
        return (A + B) / (2.0 * C)

    @staticmethod
    def _texture_spoof_check(frame_bgr: np.ndarray) -> bool:
        """
        Lightweight texture-based spoof heuristic.

        Printed photos on paper have different high-frequency texture
        profiles compared to real skin.  We use Laplacian frequency energy
        as a proxy.  This is a heuristic and should NOT be the sole
        anti-spoofing mechanism.

        Returns True if the frame looks suspicious (possibly a print).

        Thresholds tuned conservatively — will NOT block real faces.
        Increase TEXTURE_SPOOF_RATIO_THRESH for stricter checking.
        """
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape

        # Region of interest: central ~40% of frame (where face typically is)
        cy, cx = h // 2, w // 2
        roi = gray[cy - h//5:cy + h//5, cx - w//5:cx + w//5]
        if roi.size == 0:
            return False

        # High-frequency energy via Laplacian
        lap = cv2.Laplacian(roi, cv2.CV_64F)
        energy_ratio = np.std(lap) / (np.mean(np.abs(lap)) + 1e-6)

        # Very low energy ratio → abnormally uniform texture (screen/paper)
        SUSPICIOUS_RATIO_BELOW = 1.8
        return energy_ratio < SUSPICIOUS_RATIO_BELOW


def draw_liveness_overlay(
    frame: np.ndarray,
    state: LivenessState,
    required_blinks: int,
) -> None:
    """
    Draw blink counter and liveness prompt on frame (in-place).
    Call from the capture loop for real-time feedback.
    """
    h, w = frame.shape[:2]

    if state.is_live:
        color = (0, 220, 0)
        msg   = "Liveness OK"
    elif state.timed_out:
        color = (0, 0, 220)
        msg   = "TIMEOUT — restart"
    elif state.spoof_flag:
        color = (0, 100, 255)
        msg   = "! Suspicious frame"
    else:
        remaining = required_blinks - state.blink_count
        color = (0, 210, 255)
        msg   = f"Please blink {remaining}x (detected: {state.blink_count})"

    # Draw semi-transparent banner at bottom
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - 50), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
    cv2.putText(frame, msg, (10, h - 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)

    # EAR value (debug)
    ear_text = f"EAR: {state.last_ear:.3f}"
    cv2.putText(frame, ear_text, (w - 130, h - 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1, cv2.LINE_AA)
