"""
embedding_extractor.py — Face embedding extraction via InceptionResnetV1.

Model: InceptionResnetV1 pretrained on VGGFace2 (facenet-pytorch)
Output: 512-dimensional L2-normalised embedding vector

Why InceptionResnetV1 + VGGFace2?
- Pretrained on 3.3M images, 9131 identities (VGGFace2)
- Achieves 99.65% on LFW benchmark
- ~89 MB on disk, ~35 MB in RAM; manageable on modern PCs
- Exports cleanly to ONNX for Raspberry Pi
- Cosine similarity between same-person embeddings: typically 0.6–0.95
- Cosine similarity between different-person embeddings: typically 0.0–0.45

The embedding extractor is decoupled from the face detector so that
either component can be swapped independently.
"""

import numpy as np
import torch
import torch.nn.functional as F
from typing import List, Optional

from facenet_pytorch import InceptionResnetV1

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.utils import get_logger

logger = get_logger("EmbeddingExtractor")


class EmbeddingExtractor:
    """
    Wraps InceptionResnetV1 to extract L2-normalised 512-D face embeddings.

    Usage
    -----
    extractor = EmbeddingExtractor()

    # Single face tensor (3, 160, 160) from FaceDetector
    embedding = extractor.embed(face_tensor)          # np.ndarray (512,)

    # Batch of face tensors
    embeddings = extractor.embed_batch(tensors)       # np.ndarray (N, 512)
    """

    def __init__(self, device: str = config.DEVICE):
        self.device = device

        logger.info("Loading InceptionResnetV1 (VGGFace2 pretrained)…")
        self._model = InceptionResnetV1(
            pretrained="vggface2",
            classify=False,         # embedding mode, not classification
        ).to(device).eval()

        logger.info(f"Model loaded on {device}. Output dim: {config.EMBEDDING_DIM}")

    # ─────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────

    @torch.no_grad()
    def embed(self, face_tensor: torch.Tensor) -> Optional[np.ndarray]:
        """
        Extract a single L2-normalised embedding.

        Parameters
        ----------
        face_tensor : torch.Tensor
            Shape (3, 160, 160) in [-1, 1], as returned by MTCNN
            with post_process=True.

        Returns
        -------
        np.ndarray of shape (512,), L2-normalised, or None on error.
        """
        if face_tensor is None:
            return None

        try:
            x = face_tensor.unsqueeze(0).to(self.device)   # (1, 3, 160, 160)
            emb = self._model(x)                            # (1, 512)
            emb = F.normalize(emb, p=2, dim=1)             # L2 normalise
            return emb.squeeze(0).cpu().numpy()             # (512,)
        except Exception as e:
            logger.error(f"Embedding extraction failed: {e}")
            return None

    @torch.no_grad()
    def embed_batch(self, face_tensors: List[torch.Tensor]) -> np.ndarray:
        """
        Batch embedding extraction — more efficient than calling embed() in a loop.

        Parameters
        ----------
        face_tensors : list of torch.Tensor, each (3, 160, 160)
            Tensors returned by MTCNN (post_process=True).

        Returns
        -------
        np.ndarray of shape (N, 512), L2-normalised rows.
        Empty array if all inputs are None or list is empty.
        """
        valid = [(i, t) for i, t in enumerate(face_tensors) if t is not None]
        if not valid:
            return np.zeros((0, config.EMBEDDING_DIM), dtype=np.float32)

        indices, tensors = zip(*valid)
        batch = torch.stack(tensors).to(self.device)        # (N, 3, 160, 160)
        embs = self._model(batch)                           # (N, 512)
        embs = F.normalize(embs, p=2, dim=1)               # L2 normalise
        result = np.zeros((len(face_tensors), config.EMBEDDING_DIM), dtype=np.float32)
        for out_idx, emb in zip(indices, embs.cpu().numpy()):
            result[out_idx] = emb
        return result

    def pytorch_model(self) -> InceptionResnetV1:
        """Return the raw PyTorch model (needed for ONNX export)."""
        return self._model


# ─────────────────────────────────────────────────────────────────
# Similarity helpers (used by verification.py and calibrator)
# ─────────────────────────────────────────────────────────────────

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    Cosine similarity between two L2-normalised embedding vectors.

    Since both vectors are unit-length, this equals their dot product.
    Range: [-1, 1].  Same person: typically > 0.55.
    """
    a = a / (np.linalg.norm(a) + 1e-8)
    b = b / (np.linalg.norm(b) + 1e-8)
    return float(np.dot(a, b))


def euclidean_distance(a: np.ndarray, b: np.ndarray) -> float:
    """
    L2 (Euclidean) distance between two embeddings.

    For L2-normalised vectors, distance = sqrt(2 - 2*cosine_similarity).
    Same person: typically < 0.9.
    """
    return float(np.linalg.norm(a - b))


def aggregate_embeddings(embeddings: List[np.ndarray]) -> np.ndarray:
    """
    Aggregate multiple per-image embeddings into one representative embedding.

    Strategy: mean then re-normalise.
    This is more robust than using any single image embedding.
    """
    stacked = np.stack(embeddings, axis=0)          # (N, 512)
    mean_emb = np.mean(stacked, axis=0)             # (512,)
    norm = np.linalg.norm(mean_emb)
    if norm < 1e-8:
        return mean_emb
    return mean_emb / norm                           # unit vector
