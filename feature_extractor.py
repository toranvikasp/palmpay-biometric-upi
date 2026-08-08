import numpy as np
import math
import json
import base64
from typing import List, Any, Optional
from numpy.linalg import norm

# ─── Constants ───────────────────────────────────────────────────────────
VEC_DIM = 52  # 51 Geometric + 1 Handedness Gate

def extract_vector(landmarks, label: str = "Unknown") -> Optional[np.ndarray]:
    """
    Convert MediaPipe 21 landmarks into a UNIQUE, normalized 2D feature vector.
    Returns: numpy array of 52 values representing unique palm geometry.
    """
    if not hasattr(landmarks, 'landmark'):
        return None
        
    pts = np.array([(lm.x, lm.y) for lm in landmarks.landmark])
    
    # === NORMALIZATION (CRITICAL FOR UNIQUENESS) ===
    # 1. Translate: move wrist (index 0) to origin
    pts = pts - pts[0]
    
    # 2. Scale: divide by absolute palm size
    palm_size = norm(pts[9])
    if palm_size < 0.01: 
        return None
    pts = pts / palm_size
    
    # 3. Rotate: align wrist→middle_finger vertically
    angle = np.arctan2(pts[9][1], pts[9][0])
    cos_a, sin_a = np.cos(angle - np.pi/2), np.sin(angle - np.pi/2)
    rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
    pts = pts @ rot.T
    
    # === FEATURE ENGINEERING ===
    features = []
    
    # A. Normalized coordinates (42 values)
    features.extend(pts.flatten())
    
    # B. Distance ratios (5 values)
    def dist(i, j): return norm(pts[i] - pts[j])
    ratios = [
        dist(4, 8) / palm_size,   # thumb↔index
        dist(8, 12) / palm_size,  # index↔middle
        dist(12, 16) / palm_size, # middle↔ring
        dist(16, 20) / palm_size, # ring↔pinky
        dist(0, 4) / palm_size,   # wrist↔thumb
    ]
    features.extend(ratios)
    
    # C. Angles between fingers (4 values)
    def get_angle(p1, p2, p3):
        v1 = pts[p1] - pts[p2]
        v2 = pts[p3] - pts[p2]
        cos_theta = np.dot(v1, v2) / (norm(v1) * norm(v2) + 1e-8)
        return np.degrees(np.arccos(np.clip(cos_theta, -1, 1))) / 180.0
    
    angles = [
        get_angle(4, 2, 0),   # thumb base
        get_angle(8, 5, 0),   # index spread
        get_angle(12, 9, 0),  # middle spread
        get_angle(20, 17, 0), # pinky spread
    ]
    features.extend(angles)
    
    # D. Handedness Gate (1 value)
    features.append(1.0 if label == "Right" else 0.0)
    
    vec = np.array(features, dtype=np.float32)
    
    if len(vec) != VEC_DIM or np.isnan(vec).any():
        return None
        
    return vec

# ─── Serialization ───────────────────────────────────────────────────────
def vector_to_safe_string(vec: np.ndarray) -> str:
    """Serializes vector to a comma-separated string."""
    return ",".join(map(str, vec.tolist()))


def safe_string_to_vector(s: str) -> np.ndarray:
    """Deserializes string to numpy vector."""
    try:
        return np.array([float(x) for x in s.split(',')], dtype=np.float32)
    except:
        return np.zeros((VEC_DIM,), dtype=np.float32)
