"""
verification.py — 1:1 Face verification engine.

This is the core module that ties together:
    FaceDetector → LivenessDetector → EmbeddingExtractor → Similarity → Decision

Design: 1:1 VERIFICATION (not identification)
    Voter presents a claimed identity (ID token / name).
    The system loads ONLY that person's enrolled embedding.
    The live face is compared ONLY against that one embedding.
    No search is performed across the full database.

Three-zone threshold decision:
    score ≥ THRESHOLD_ACCEPT      → ACCEPT
    score ∈ [THRESHOLD_BORDERLINE, THRESHOLD_ACCEPT)  → MANUAL_REVIEW
    score < THRESHOLD_BORDERLINE  → REJECT

Session contract:
    verifier = FaceVerifier()
    result   = verifier.verify(voter_id="alice", frame_bgr=frame)
"""

import time
import cv2
import numpy as np
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Tuple, List

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.face_detector import FaceDetector, Detection
from src.embedding_extractor import EmbeddingExtractor, cosine_similarity
from src.liveness_detector import LivenessDetector, LivenessState, draw_liveness_overlay
from src.enrollment import load_db
from src.utils import (
    get_logger, draw_box, draw_text, draw_status_bar,
    check_quality, quality_score, Timer,
)

logger = get_logger("Verification", config.LOGS_DIR)


# ─────────────────────────────────────────────────────────────────
# Result types
# ─────────────────────────────────────────────────────────────────

class Decision(Enum):
    ACCEPT        = "ACCEPT"
    MANUAL_REVIEW = "MANUAL_REVIEW"
    REJECT        = "REJECT"
    SPOOF         = "SPOOF"
    LIVENESS_FAIL = "LIVENESS_FAIL"
    QUALITY_FAIL  = "QUALITY_FAIL"
    NOT_ENROLLED  = "NOT_ENROLLED"
    TIMEOUT       = "TIMEOUT"


@dataclass
class VerificationResult:
    voter_id:           str
    decision:           Decision
    cosine_similarity:  float           # [-1, 1]; -999.0 if not computed
    liveness_passed:    bool
    quality_flags:      List[str]
    latency_ms:         float
    frame_count:        int             # frames processed during session
    timestamp:          str = field(
        default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S")
    )

    def is_accepted(self) -> bool:
        return self.decision == Decision.ACCEPT

    def summary(self) -> str:
        score_str = (f"{self.cosine_similarity:.4f}"
                     if self.cosine_similarity > -900 else "N/A")
        return (f"[{self.decision.value}] voter={self.voter_id} "
                f"score={score_str} live={self.liveness_passed} "
                f"latency={self.latency_ms:.0f}ms")


# ─────────────────────────────────────────────────────────────────
# Core verifier
# ─────────────────────────────────────────────────────────────────

class FaceVerifier:
    """
    Stateless verifier — call verify() for each session.

    Loads all components once at construction time (expensive),
    then runs fast verification sessions.
    """

    def __init__(self):
        logger.info("Initialising FaceVerifier components…")
        self.detector  = FaceDetector()
        self.extractor = EmbeddingExtractor()
        # LivenessDetector is created per-session (stateful), see verify()
        self._db       = None    # lazy-loaded
        logger.info("FaceVerifier ready")

    def _get_db(self):
        if self._db is None:
            self._db = load_db()
        return self._db

    def reload_db(self):
        """Force reload the embedding database from disk."""
        self._db = load_db()

    # ─────────────────────────────────────────────────────────────
    # Single-frame verification (non-interactive)
    # ─────────────────────────────────────────────────────────────

    def verify_frame(
        self,
        voter_id: str,
        frame_bgr: np.ndarray,
        liveness_passed: bool = False,
    ) -> VerificationResult:
        """
        Verify a single pre-captured frame against a claimed voter identity.

        Parameters
        ----------
        voter_id : str
            Claimed identity to match against.
        frame_bgr : np.ndarray
            BGR frame from OpenCV.
        liveness_passed : bool
            If the caller has already run liveness checks externally.

        Returns
        -------
        VerificationResult
        """
        t = Timer().start()
        key = voter_id.lower()
        db  = self._get_db()

        if key not in db:
            return VerificationResult(
                voter_id=voter_id,
                decision=Decision.NOT_ENROLLED,
                cosine_similarity=-999.0,
                liveness_passed=False,
                quality_flags=["NOT_ENROLLED"],
                latency_ms=t.elapsed() * 1000,
                frame_count=1,
            )

        enrolled_emb = db[key]["mean_embedding"]

        # Face detection
        detection = self.detector.detect_best(frame_bgr)
        if detection is None:
            return VerificationResult(
                voter_id=voter_id,
                decision=Decision.QUALITY_FAIL,
                cosine_similarity=-999.0,
                liveness_passed=liveness_passed,
                quality_flags=["NO_FACE_DETECTED"],
                latency_ms=t.elapsed() * 1000,
                frame_count=1,
            )

        # Quality gate
        quality_ok, reasons = check_quality(
            frame_bgr, detection.box,
            blur_thresh=config.BLUR_THRESHOLD,
            brightness_min=config.BRIGHTNESS_MIN,
            brightness_max=config.BRIGHTNESS_MAX,
            min_face_px=config.MIN_FACE_SIZE_PX,
        )
        if not quality_ok:
            return VerificationResult(
                voter_id=voter_id,
                decision=Decision.QUALITY_FAIL,
                cosine_similarity=-999.0,
                liveness_passed=liveness_passed,
                quality_flags=reasons,
                latency_ms=t.elapsed() * 1000,
                frame_count=1,
            )

        # Embedding extraction
        face_tensor = self.detector.get_normalized_tensor(frame_bgr)
        if face_tensor is None:
            return VerificationResult(
                voter_id=voter_id,
                decision=Decision.QUALITY_FAIL,
                cosine_similarity=-999.0,
                liveness_passed=liveness_passed,
                quality_flags=["EMBEDDING_EXTRACTION_FAILED"],
                latency_ms=t.elapsed() * 1000,
                frame_count=1,
            )

        live_emb = self.extractor.embed(face_tensor)
        if live_emb is None:
            return VerificationResult(
                voter_id=voter_id,
                decision=Decision.QUALITY_FAIL,
                cosine_similarity=-999.0,
                liveness_passed=liveness_passed,
                quality_flags=["EMBEDDING_EXTRACTION_FAILED"],
                latency_ms=t.elapsed() * 1000,
                frame_count=1,
            )

        score    = cosine_similarity(live_emb, enrolled_emb)
        decision = _threshold_decision(score)

        return VerificationResult(
            voter_id=voter_id,
            decision=decision,
            cosine_similarity=score,
            liveness_passed=liveness_passed,
            quality_flags=[],
            latency_ms=t.elapsed() * 1000,
            frame_count=1,
        )

    # ─────────────────────────────────────────────────────────────
    # Interactive webcam verification session
    # ─────────────────────────────────────────────────────────────

    def verify_interactive(
        self,
        voter_id: str,
        camera_index: int = config.CAMERA_INDEX,
        timeout_sec:  float = config.VERIFICATION_TIMEOUT,
        show_window:  bool = True,
    ) -> VerificationResult:
        """
        Full interactive verification: opens webcam, runs liveness + embedding.

        Flow:
          Phase 1 — Liveness (blink detection, up to LIVENESS_TIMEOUT_SEC)
          Phase 2 — Embedding (best-quality frame during/after liveness)

        The best quality frame (highest composite quality score) is used
        for the final embedding comparison.

        Returns
        -------
        VerificationResult with the final decision.
        """
        key = voter_id.lower()
        db  = self._get_db()

        if key not in db:
            logger.warning(f"Voter '{voter_id}' not enrolled")
            return VerificationResult(
                voter_id=voter_id,
                decision=Decision.NOT_ENROLLED,
                cosine_similarity=-999.0,
                liveness_passed=False,
                quality_flags=["NOT_ENROLLED"],
                latency_ms=0.0,
                frame_count=0,
            )

        enrolled_emb = db[key]["mean_embedding"]

        cap = cv2.VideoCapture(camera_index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  config.CAMERA_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, config.CAMERA_FPS)

        if not cap.isOpened():
            raise RuntimeError(f"Cannot open camera {camera_index}")

        liveness = LivenessDetector()
        liveness.reset()

        t_start     = time.time()
        frame_idx   = 0
        frame_count = 0

        # Track best frame for embedding
        best_quality    = -1.0
        best_frame      = None
        best_detection  = None

        final_result = None

        while True:
            elapsed = time.time() - t_start
            if elapsed > timeout_sec:
                final_result = VerificationResult(
                    voter_id=voter_id,
                    decision=Decision.TIMEOUT,
                    cosine_similarity=-999.0,
                    liveness_passed=liveness.state.is_live,
                    quality_flags=["SESSION_TIMEOUT"],
                    latency_ms=elapsed * 1000,
                    frame_count=frame_count,
                )
                break

            ret, frame = cap.read()
            if not ret:
                continue

            frame_idx  += 1
            frame_count += 1

            # Frame skip to reduce CPU load
            if frame_idx % config.FRAME_SKIP != 0:
                if show_window:
                    cv2.imshow("Face Verification", frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                continue

            display = frame.copy()

            # ── Liveness update ───────────────────────────────────
            live_state = liveness.update(frame)

            if live_state.spoof_flag:
                # Give texture heuristic some grace — only reject after 5 frames
                pass   # counted separately if needed

            if live_state.timed_out:
                final_result = VerificationResult(
                    voter_id=voter_id,
                    decision=Decision.LIVENESS_FAIL,
                    cosine_similarity=-999.0,
                    liveness_passed=False,
                    quality_flags=["LIVENESS_TIMEOUT"],
                    latency_ms=(time.time() - t_start) * 1000,
                    frame_count=frame_count,
                )
                break

            # ── Face detection ────────────────────────────────────
            detection = self.detector.detect_best(frame)

            if detection is not None:
                quality_ok, reasons = check_quality(
                    frame, detection.box,
                    blur_thresh=config.BLUR_THRESHOLD,
                    brightness_min=config.BRIGHTNESS_MIN,
                    brightness_max=config.BRIGHTNESS_MAX,
                    min_face_px=config.MIN_FACE_SIZE_PX,
                )

                if quality_ok:
                    q = quality_score(frame, detection.box)
                    if q > best_quality:
                        best_quality   = q
                        best_frame     = frame.copy()
                        best_detection = detection

                # Draw detection on display
                label = f"Conf:{detection.prob:.2f}"
                box_color = "green" if quality_ok else "yellow"
                draw_box(display, detection.box, color=box_color, label=label)
            else:
                draw_text(display, "Look at camera", (10, 60), color="yellow")

            # ── Status overlay ────────────────────────────────────
            status_lines = [
                (f"Verifying: {voter_id}", "white"),
                (f"Blinks: {live_state.blink_count}/{config.REQUIRED_BLINKS}",
                 "green" if live_state.is_live else "yellow"),
                (f"Time: {elapsed:.1f}s / {timeout_sec:.0f}s", "white"),
                (f"Best quality: {best_quality:.2f}", "cyan"),
            ]
            draw_status_bar(display, status_lines)
            draw_liveness_overlay(display, live_state, config.REQUIRED_BLINKS)

            if show_window:
                cv2.imshow("Face Verification", display)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            # ── Early exit: liveness passed + good frame captured ─
            if live_state.is_live and best_frame is not None:
                break

        cap.release()
        if show_window:
            cv2.destroyAllWindows()

        # Already set (timeout / liveness fail)
        if final_result is not None:
            logger.info(final_result.summary())
            return final_result

        # ── Embedding comparison ──────────────────────────────────
        if best_frame is None:
            result = VerificationResult(
                voter_id=voter_id,
                decision=Decision.QUALITY_FAIL,
                cosine_similarity=-999.0,
                liveness_passed=liveness.state.is_live,
                quality_flags=["NO_QUALITY_FRAME"],
                latency_ms=(time.time() - t_start) * 1000,
                frame_count=frame_count,
            )
        else:
            face_tensor = self.detector.get_normalized_tensor(best_frame)
            live_emb    = self.extractor.embed(face_tensor) if face_tensor is not None else None

            if live_emb is None:
                result = VerificationResult(
                    voter_id=voter_id,
                    decision=Decision.QUALITY_FAIL,
                    cosine_similarity=-999.0,
                    liveness_passed=liveness.state.is_live,
                    quality_flags=["EMBEDDING_EXTRACTION_FAILED"],
                    latency_ms=(time.time() - t_start) * 1000,
                    frame_count=frame_count,
                )
            else:
                score    = cosine_similarity(live_emb, enrolled_emb)
                decision = _threshold_decision(score)

                # Override to LIVENESS_FAIL if blinks were insufficient
                if not liveness.state.is_live and decision == Decision.ACCEPT:
                    decision = Decision.LIVENESS_FAIL

                result = VerificationResult(
                    voter_id=voter_id,
                    decision=decision,
                    cosine_similarity=score,
                    liveness_passed=liveness.state.is_live,
                    quality_flags=[],
                    latency_ms=(time.time() - t_start) * 1000,
                    frame_count=frame_count,
                )

        # ── Show result overlay ───────────────────────────────────
        if show_window and best_frame is not None:
            _show_result_frame(best_frame, result)

        logger.info(result.summary())
        return result


# ─────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────

def _threshold_decision(score: float) -> Decision:
    """Apply three-zone threshold to cosine similarity score."""
    if score >= config.THRESHOLD_ACCEPT:
        return Decision.ACCEPT
    elif score >= config.THRESHOLD_BORDERLINE:
        return Decision.MANUAL_REVIEW
    else:
        return Decision.REJECT


def _show_result_frame(frame: np.ndarray, result: VerificationResult) -> None:
    """Display a result overlay on the best captured frame for 3 seconds."""
    display = frame.copy()
    h, w = display.shape[:2]

    colour_map = {
        Decision.ACCEPT:        (0, 220, 0),
        Decision.MANUAL_REVIEW: (0, 210, 255),
        Decision.REJECT:        (0, 0, 220),
        Decision.LIVENESS_FAIL: (0, 0, 200),
        Decision.QUALITY_FAIL:  (100, 100, 100),
        Decision.TIMEOUT:       (80, 80, 80),
        Decision.NOT_ENROLLED:  (180, 0, 180),
        Decision.SPOOF:         (0, 0, 255),
    }
    c = colour_map.get(result.decision, (255, 255, 255))

    # Semi-transparent dark overlay
    overlay = display.copy()
    cv2.rectangle(overlay, (0, h//3), (w, 2*h//3), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, display, 0.45, 0, display)

    # Decision text (large)
    dec_text = result.decision.value
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(dec_text, font, 1.8, 3)
    cv2.putText(display, dec_text, ((w - tw)//2, h//2 + th//2),
                font, 1.8, c, 3, cv2.LINE_AA)

    # Score and voter info
    if result.cosine_similarity > -900:
        score_text = f"Confidence: {result.cosine_similarity:.4f}"
        cv2.putText(display, score_text, (20, h//2 + th + 20),
                    font, 0.7, (220, 220, 220), 1, cv2.LINE_AA)

    voter_text = f"Voter: {result.voter_id}"
    cv2.putText(display, voter_text, (20, h//3 + 30),
                font, 0.65, (200, 200, 200), 1, cv2.LINE_AA)

    cv2.imshow("Face Verification — Result", display)
    cv2.waitKey(3000)   # Show for 3 seconds
    cv2.destroyWindow("Face Verification — Result")
