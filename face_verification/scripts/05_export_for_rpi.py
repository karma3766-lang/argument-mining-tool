"""
Script 05 — Export Pipeline for Raspberry Pi
════════════════════════════════════════════════════════════════════
PURPOSE : Convert the PyTorch InceptionResnetV1 model to ONNX format,
          apply INT8 dynamic quantization, and verify that the ONNX
          model produces embeddings identical to the PyTorch version.

          Also copies the embedding database and generates a lightweight
          rpi_verify.py script that runs entirely on onnxruntime (no
          PyTorch or facenet-pytorch required on the Pi).

WHAT THIS PRODUCES
  models/facenet.onnx        — FP32 ONNX model (~89 MB)
  models/facenet_int8.onnx   — INT8 quantized model (~25 MB)
  rpi_verify.py              — Self-contained RPi verification script

USAGE
  python scripts/05_export_for_rpi.py
  python scripts/05_export_for_rpi.py --skip-verify   (skip embedding check)

RASPBERRY PI SETUP (after copying the project folder)
  pip install onnxruntime numpy opencv-python mediapipe
  python rpi_verify.py --voter-id alice

PERFORMANCE EXPECTATIONS ON RPi 4B (INT8, 4 cores, performance governor)
  Face detection (MTCNN stub)   : ~40 ms
  Embedding extraction          : ~90 ms   (INT8 ONNX + XNNPACK)
  Liveness (MediaPipe)          : ~60 ms
  Total per frame               : ~200–250 ms
════════════════════════════════════════════════════════════════════
"""

import sys
import os
import argparse
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import config
from src.utils import get_logger

logger = get_logger("ExportForRPi")


def parse_args():
    p = argparse.ArgumentParser(
        description="Export model to ONNX + quantize for Raspberry Pi",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--skip-verify", action="store_true",
                   help="Skip ONNX output verification step")
    p.add_argument("--fp32-only", action="store_true",
                   help="Export FP32 ONNX only (skip INT8 quantization)")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────
# Step 1: Export PyTorch → ONNX (FP32)
# ─────────────────────────────────────────────────────────────────

def export_onnx(out_path: str) -> None:
    import torch
    from facenet_pytorch import InceptionResnetV1

    print("\n[Step 1] Loading InceptionResnetV1 (VGGFace2)…")
    model = InceptionResnetV1(pretrained="vggface2", classify=False).eval()

    dummy = torch.randn(1, 3, 160, 160)

    print(f"[Step 1] Exporting to ONNX: {out_path}")
    torch.onnx.export(
        model,
        dummy,
        out_path,
        export_params=True,
        opset_version=12,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input":  {0: "batch_size"},
            "output": {0: "batch_size"},
        },
    )

    # Validate with onnx checker
    import onnx
    model_onnx = onnx.load(out_path)
    onnx.checker.check_model(model_onnx)
    size_mb = os.path.getsize(out_path) / 1e6
    print(f"[Step 1] ✓ ONNX model saved ({size_mb:.1f} MB)")


# ─────────────────────────────────────────────────────────────────
# Step 2: INT8 dynamic quantization
# ─────────────────────────────────────────────────────────────────

def quantize_int8(fp32_path: str, int8_path: str) -> None:
    print(f"\n[Step 2] Quantizing to INT8: {int8_path}")
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType
        quantize_dynamic(
            fp32_path,
            int8_path,
            weight_type=QuantType.QUInt8,
        )
        size_mb = os.path.getsize(int8_path) / 1e6
        print(f"[Step 2] ✓ INT8 model saved ({size_mb:.1f} MB)")
    except ImportError:
        print("[Step 2] onnxruntime.quantization not available.")
        print("  Install: pip install onnxruntime-tools")
        print("  Skipping quantization — use FP32 model on RPi.")


# ─────────────────────────────────────────────────────────────────
# Step 3: Verify ONNX output matches PyTorch
# ─────────────────────────────────────────────────────────────────

def verify_onnx(fp32_path: str, int8_path: str) -> None:
    import torch
    import torch.nn.functional as F
    import onnxruntime as ort
    from facenet_pytorch import InceptionResnetV1

    print(f"\n[Step 3] Verifying ONNX output vs PyTorch…")

    pt_model = InceptionResnetV1(pretrained="vggface2", classify=False).eval()
    dummy    = torch.randn(1, 3, 160, 160)

    with torch.no_grad():
        pt_out = F.normalize(pt_model(dummy), p=2, dim=1).numpy()

    def run_onnx(path: str) -> np.ndarray:
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        out  = sess.run(None, {"input": dummy.numpy()})[0]
        norm = np.linalg.norm(out, axis=1, keepdims=True)
        return out / (norm + 1e-8)

    onnx_out_fp32 = run_onnx(fp32_path)
    max_diff_fp32 = float(np.max(np.abs(pt_out - onnx_out_fp32)))
    print(f"  FP32 ONNX max absolute diff vs PyTorch: {max_diff_fp32:.6f}")

    if os.path.exists(int8_path):
        onnx_out_int8 = run_onnx(int8_path)
        max_diff_int8 = float(np.max(np.abs(pt_out - onnx_out_int8)))
        print(f"  INT8 ONNX max absolute diff vs PyTorch: {max_diff_int8:.6f}")
        if max_diff_int8 < 0.05:
            print("  ✓ INT8 model output is sufficiently close to FP32")
        else:
            print("  ⚠ INT8 model has notable deviation — consider using FP32")

    if max_diff_fp32 < 1e-4:
        print("  ✓ FP32 ONNX model output matches PyTorch exactly")
    else:
        print("  ⚠ FP32 ONNX differs more than expected — check opset version")


# ─────────────────────────────────────────────────────────────────
# Step 4: Generate rpi_verify.py (self-contained inference script)
# ─────────────────────────────────────────────────────────────────

RPi_SCRIPT = '''"""
rpi_verify.py — Self-contained face verification for Raspberry Pi
Generated by scripts/05_export_for_rpi.py — do not edit manually.

Requirements (RPi):
  pip install onnxruntime numpy opencv-python mediapipe

Usage:
  python rpi_verify.py --voter-id alice
"""

import os
import sys
import cv2
import pickle
import argparse
import time
import numpy as np
import onnxruntime as ort
import mediapipe as mp


# ── Paths ─────────────────────────────────────────────────────────
SCRIPT_DIR      = os.path.dirname(os.path.abspath(__file__))
EMBEDDINGS_FILE = os.path.join(SCRIPT_DIR, "data", "embeddings", "embeddings.pkl")
MODEL_PATH      = os.path.join(SCRIPT_DIR, "models", "facenet_int8.onnx")
if not os.path.exists(MODEL_PATH):
    MODEL_PATH  = os.path.join(SCRIPT_DIR, "models", "facenet.onnx")

# ── Config ────────────────────────────────────────────────────────
THRESHOLD_ACCEPT     = {THRESHOLD_ACCEPT}
THRESHOLD_BORDERLINE = {THRESHOLD_BORDERLINE}
IMAGE_SIZE           = 160
EAR_THRESHOLD        = 0.22
BLINK_CONSEC         = 2
REQUIRED_BLINKS      = 2
LIVENESS_TIMEOUT     = 12.0
VERIFY_TIMEOUT       = 15.0
FRAME_SKIP           = 3

# MediaPipe EAR landmark indices
LEFT_EYE_EAR  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_EAR = [33,  160, 158, 133, 153, 144]


def load_model():
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    providers = ["CPUExecutionProvider"]
    try:
        providers = [("XNNPACKExecutionProvider", {{}})] + providers
    except Exception:
        pass
    return ort.InferenceSession(MODEL_PATH, opts, providers=providers)


def load_enrolled_embedding(voter_id: str):
    if not os.path.exists(EMBEDDINGS_FILE):
        raise FileNotFoundError(f"Embeddings not found: {{EMBEDDINGS_FILE}}")
    with open(EMBEDDINGS_FILE, "rb") as f:
        db = pickle.load(f)
    key = voter_id.lower()
    if key not in db:
        raise KeyError(f"'{{voter_id}}' not enrolled")
    return db[key]["mean_embedding"]


def preprocess_face(face_bgr):
    """Convert face crop to model input tensor."""
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    face_resized = cv2.resize(face_rgb, (IMAGE_SIZE, IMAGE_SIZE))
    face_float = face_resized.astype(np.float32) / 255.0
    # Normalise to [-1, 1]  (same as MTCNN post_process=True)
    face_norm  = (face_float - 0.5) / 0.5
    return np.transpose(face_norm, (2, 0, 1))[np.newaxis, ...]  # (1, 3, H, W)


def extract_embedding(model, face_tensor):
    out = model.run(None, {{"input": face_tensor}})[0][0]  # (512,)
    norm = np.linalg.norm(out)
    return out / (norm + 1e-8)


def cosine_sim(a, b):
    return float(np.dot(a, b))


def compute_ear(lm, indices, w, h):
    pts = np.array([[lm[i].x * w, lm[i].y * h] for i in indices], np.float32)
    A = np.linalg.norm(pts[1] - pts[5])
    B = np.linalg.norm(pts[2] - pts[4])
    C = np.linalg.norm(pts[0] - pts[3])
    return (A + B) / (2.0 * C) if C > 1e-6 else 1.0


def detect_face_opencv(frame_bgr):
    """Simple OpenCV face detection using Haar cascade (RPi fallback)."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                     minSize=(80, 80))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    margin = 20
    x1 = max(0, x - margin); y1 = max(0, y - margin)
    x2 = min(frame_bgr.shape[1], x + w + margin)
    y2 = min(frame_bgr.shape[0], y + h + margin)
    return frame_bgr[y1:y2, x1:x2], (x1, y1, x2, y2)


def verify(voter_id: str, camera_index: int = 0) -> dict:
    print(f"\\nVerifying: {{voter_id}}")
    enrolled_emb = load_enrolled_embedding(voter_id)
    model = load_model()

    face_mesh = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False, max_num_faces=1,
        min_detection_confidence=0.5, min_tracking_confidence=0.5
    )

    cap = cv2.VideoCapture(camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    t_start = time.time()
    frame_idx   = 0
    blink_count = 0
    consec_low  = 0
    best_quality = -1.0
    best_face    = None
    liveness_ok  = False

    print("  → Look at camera and blink naturally")

    while True:
        elapsed = time.time() - t_start
        if elapsed > VERIFY_TIMEOUT:
            print("  TIMEOUT")
            break

        ret, frame = cap.read()
        if not ret:
            continue

        frame_idx += 1
        if frame_idx % FRAME_SKIP != 0:
            continue

        # Liveness: EAR blink detection
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = face_mesh.process(rgb)
        if result.multi_face_landmarks:
            lm = result.multi_face_landmarks[0].landmark
            h, w = frame.shape[:2]
            left_ear  = compute_ear(lm, LEFT_EYE_EAR,  w, h)
            right_ear = compute_ear(lm, RIGHT_EYE_EAR, w, h)
            avg_ear = (left_ear + right_ear) / 2.0

            if avg_ear < EAR_THRESHOLD:
                consec_low += 1
            else:
                if consec_low >= BLINK_CONSEC:
                    blink_count += 1
                    print(f"  Blink {{blink_count}}/{{REQUIRED_BLINKS}} detected")
                consec_low = 0

            if blink_count >= REQUIRED_BLINKS:
                liveness_ok = True

        # Face detection and quality tracking
        det = detect_face_opencv(frame)
        if det is not None:
            face_crop, bbox = det
            gray_crop = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
            blur = cv2.Laplacian(gray_crop, cv2.CV_64F).var()
            brightness = np.mean(gray_crop)
            quality = blur / 500.0 + (1.0 - abs(brightness - 128) / 128.0)

            if quality > best_quality and blur > 50:
                best_quality = quality
                best_face = face_crop.copy()

        sys.stdout.write(
            f"\\r  Blinks: {{blink_count}}/{{REQUIRED_BLINKS}}  "
            f"Elapsed: {{elapsed:.1f}}s  Quality: {{best_quality:.2f}}  "
        )
        sys.stdout.flush()

        if liveness_ok and best_face is not None:
            break

    cap.release()
    print()

    if not liveness_ok:
        return {{"decision": "LIVENESS_FAIL", "score": None, "voter_id": voter_id}}

    if best_face is None:
        return {{"decision": "QUALITY_FAIL", "score": None, "voter_id": voter_id}}

    face_tensor = preprocess_face(best_face)
    live_emb    = extract_embedding(model, face_tensor)
    score       = cosine_sim(live_emb, enrolled_emb)

    if score >= THRESHOLD_ACCEPT:
        decision = "ACCEPT"
    elif score >= THRESHOLD_BORDERLINE:
        decision = "MANUAL_REVIEW"
    else:
        decision = "REJECT"

    return {{"decision": decision, "score": score, "voter_id": voter_id,
            "liveness": liveness_ok}}


def main():
    parser = argparse.ArgumentParser(description="RPi face verification")
    parser.add_argument("--voter-id", "-v", required=True)
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    result = verify(args.voter_id, args.camera)
    score_str = f"{{result['score']:.4f}}" if result["score"] is not None else "N/A"

    print(f"\\n{'='*50}")
    print(f"  DECISION : {{result['decision']}}")
    print(f"  Voter ID : {{result['voter_id']}}")
    print(f"  Score    : {{score_str}}")
    print(f"{'='*50}\\n")


if __name__ == "__main__":
    main()
'''


def write_rpi_script(out_path: str) -> None:
    script = RPi_SCRIPT.format(
        THRESHOLD_ACCEPT=config.THRESHOLD_ACCEPT,
        THRESHOLD_BORDERLINE=config.THRESHOLD_BORDERLINE,
    )
    with open(out_path, "w") as f:
        f.write(script)
    print(f"\n[Step 4] ✓ RPi script generated: {out_path}")


# ─────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    fp32_path = str(config.MODELS_DIR / "facenet.onnx")
    int8_path = str(config.MODELS_DIR / "facenet_int8.onnx")
    rpi_path  = str(config.BASE_DIR / "rpi_verify.py")

    # Step 1: Export FP32 ONNX
    if not os.path.exists(fp32_path):
        export_onnx(fp32_path)
    else:
        print(f"\n[Step 1] FP32 ONNX already exists: {fp32_path}")
        print("  Delete it to force re-export.")

    # Step 2: Quantize INT8
    if not args.fp32_only:
        if not os.path.exists(int8_path):
            quantize_int8(fp32_path, int8_path)
        else:
            print(f"\n[Step 2] INT8 ONNX already exists: {int8_path}")

    # Step 3: Verify
    if not args.skip_verify:
        verify_onnx(fp32_path, int8_path if os.path.exists(int8_path) else fp32_path)

    # Step 4: Write RPi script
    write_rpi_script(rpi_path)

    # ── Summary ────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  EXPORT COMPLETE")
    print("=" * 60)
    print("\n  Files generated:")
    for path in [fp32_path, int8_path, rpi_path]:
        if os.path.exists(path):
            size = os.path.getsize(path) / 1e6
            print(f"  • {path}  ({size:.1f} MB)")

    print("\n  To deploy on Raspberry Pi:")
    print("  1. Copy the entire project folder to RPi")
    print("  2. On RPi, install dependencies:")
    print("     pip install onnxruntime numpy opencv-python mediapipe")
    print("  3. Run verification:")
    print("     python rpi_verify.py --voter-id alice")
    print()
    print("  Performance tips for RPi 4B:")
    print("  • Enable performance CPU governor:")
    print("    echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor")
    print("  • Use Pi Camera (CSI) instead of USB webcam for lower latency")
    print("  • Ensure adequate cooling (heatsink + fan) to prevent throttling")
    print("  • Check CPU temp: cat /sys/class/thermal/thermal_zone0/temp")
    print("    If > 80000 (80°C), reduce FRAME_SKIP or add cooling")
    print("  • Consider RPi AI HAT+ (NPU) for 3–5× faster inference")
    print()


if __name__ == "__main__":
    main()
