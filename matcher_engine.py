import numpy as np
from typing import List, Dict, Any, Optional
from numpy.linalg import norm
from logger import logger


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Returns absolute cosine similarity [0.0 to 1.0]."""
    if a is None or b is None:
        return 0.0
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if a.shape != b.shape:
        return 0.0
    denom = norm(a) * norm(b)
    if denom < 1e-8:
        return 0.0
    return float(np.clip(np.dot(a, b) / denom, 0.0, 1.0))


def calibrate_threshold(gallery: List[np.ndarray], base_threshold: float = 0.935) -> float:
    """Compute a slightly conservative threshold from the gallery statistics."""
    if not gallery:
        return base_threshold
    scores = []
    for sample in gallery:
        scores.append(float(np.mean([cosine_similarity(sample[:51], other[:51]) for other in gallery if not np.array_equal(sample, other)])))
    if not scores:
        return base_threshold
    return float(np.clip(np.mean(scores) - 0.01, 0.70, 0.99))


def verify_user(vec: np.ndarray, gallery: List[np.ndarray], threshold: Optional[float] = None) -> Dict[str, Any]:
    """
    Hardened verification comparing geometric features.
    Returns a dictionary matching the self-test expectations.
    """
    if not gallery:
        return {"status": "NO_TEMPLATE", "score": 0.0, "confidence": 0.0}

    if threshold is None:
        threshold = 0.935

    if len(vec) <= 51:
        return {"status": "REJECTED", "score": 0.0, "confidence": 0.0}

    enrolled_is_right = gallery[0][-1] > 0.5
    current_is_right = vec[-1] > 0.5

    if enrolled_is_right != current_is_right:
        logger.warn(f"REJECTED: Hand mismatch (Enrolled: {'R' if enrolled_is_right else 'L'}, Detected: {'R' if current_is_right else 'L'})")
        return {"status": "REJECTED", "score": 0.0, "confidence": 0.0, "reason": "WRONG_HAND"}

    scores = [cosine_similarity(vec[:51], g[:51]) for g in gallery]
    max_score = float(np.max(scores))

    if max_score >= threshold:
        return {"status": "APPROVED", "score": max_score, "confidence": max_score, "reason": "MATCH"}
    return {"status": "REJECTED", "score": max_score, "confidence": max_score, "reason": "LOW_SIMILARITY"}
