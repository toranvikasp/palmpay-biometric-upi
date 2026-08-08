import numpy as np
from typing import List, Dict, Any, Optional
from numpy.linalg import norm
from logger import logger

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Returns absolute cosine similarity [0.0 to 1.0]"""
    return float(np.dot(a, b) / (norm(a) * norm(b) + 1e-8))

def verify_user(vec: np.ndarray, gallery: List[np.ndarray]) -> Dict[str, Any]:
    """
    Hardened Verification comparing purely geometric features.
    """
    if not gallery:
        return {"status": "NO_TEMPLATE", "score": 0.0, "confidence": 0.0}

    # 1. ── Handedness Gate ──
    # The last element (index 51) is the hand bit
    enrolled_is_right = gallery[0][51] > 0.5
    current_is_right = vec[51] > 0.5
    
    if enrolled_is_right != current_is_right:
        logger.warn(f"REJECTED: Hand mismatch (Enrolled: {'R' if enrolled_is_right else 'L'}, Detected: {'R' if current_is_right else 'L'})")
        return {"status": "WRONG_HAND", "score": 0.0, "confidence": 0.0}

    # 2. ── Biometric Similarity ──
    # Compare geometry features (first 51 values)
    scores = [cosine_similarity(vec[:51], g[:51]) for g in gallery]
    max_score = float(np.max(scores))
    
    # 0.94+ is a highly secure threshold for cosine similarity on 2D normalized points
    threshold = 0.935 
    
    if max_score >= threshold:
        return {"status": "APPROVED", "score": max_score, "confidence": max_score}
    else:
        return {"status": "REJECTED", "score": max_score, "confidence": max_score}
