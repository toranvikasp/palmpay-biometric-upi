import numpy as np
import math

"""
Palm Biometric Feature Extractor v2
====================================
This version focuses on IDENTITY-SPECIFIC features:
- Finger length ratios (unique bone proportions)
- Finger segment ratios (phalanx proportions)  
- Inter-finger spread angles
- Palm geometry (width/height ratio)
- Cross-finger distances

These features capture the ANATOMY of a hand, not its pose.
Two different people's hands will have different ratios even in the same pose.
"""

# MediaPipe landmark indices
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

# Finger definitions: each finger as a list of [base, joint1, joint2, tip]
FINGERS = {
    'thumb':  [THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP],
    'index':  [INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP],
    'middle': [MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP],
    'ring':   [RING_MCP, RING_PIP, RING_DIP, RING_TIP],
    'pinky':  [PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP],
}

# MCP joints (knuckles) for palm width calculation
MCP_JOINTS = [INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]


def _dist(points, i, j):
    """Euclidean distance between two landmark points."""
    return np.linalg.norm(points[i] - points[j])


def _angle_between(points, a, b, c):
    """
    Angle at point b, formed by vectors b->a and b->c.
    Returns angle in degrees.
    """
    v1 = points[a] - points[b]
    v2 = points[c] - points[b]
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 == 0 or n2 == 0:
        return 0.0
    cos_val = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
    return np.degrees(np.arccos(cos_val))


def _finger_segment_lengths(points, finger_indices):
    """
    Returns the lengths of each segment of a finger.
    For a finger with indices [base, j1, j2, tip]:
      segment 0: base -> j1 (metacarpal/proximal)
      segment 1: j1 -> j2 (middle phalanx)
      segment 2: j2 -> tip (distal phalanx)
    """
    segs = []
    for k in range(len(finger_indices) - 1):
        segs.append(_dist(points, finger_indices[k], finger_indices[k + 1]))
    return segs


def extract_features(landmarks) -> np.ndarray:
    """
    Converts MediaPipe 21 hand landmarks into an IDENTITY-SPECIFIC feature vector.
    
    The features are designed to capture the unique anatomy of a person's hand,
    NOT the pose. Two different hands in the same pose will produce DIFFERENT vectors.
    
    Args:
        landmarks: List of 21 MediaPipe NormalizedLandmark objects.
        
    Returns:
        np.ndarray: 1D feature vector (~35 features), or None if invalid.
    """
    if not landmarks or len(landmarks) != 21:
        return None

    # Extract (x, y) coordinates into numpy array
    points = np.array([[lm.x, lm.y] for lm in landmarks])
    
    # Use wrist-to-middle-MCP distance as the normalization reference (palm size)
    palm_size = _dist(points, WRIST, MIDDLE_MCP)
    if palm_size < 1e-6:
        return None

    features = []

    # =========================================================
    # FEATURE GROUP 1: Finger Length Ratios (5 values)
    # Total length of each finger normalized by palm size.
    # These are unique to a person's bone structure.
    # =========================================================
    finger_total_lengths = []
    for name, indices in FINGERS.items():
        segs = _finger_segment_lengths(points, indices)
        total = sum(segs)
        finger_total_lengths.append(total / palm_size)
    features.extend(finger_total_lengths)

    # =========================================================
    # FEATURE GROUP 2: Finger Segment Ratios (15 values)
    # Ratio of each phalanx to total finger length.
    # These are HIGHLY individual — different people have
    # different proportions of proximal/middle/distal bones.
    # =========================================================
    for name, indices in FINGERS.items():
        segs = _finger_segment_lengths(points, indices)
        total = sum(segs)
        if total < 1e-6:
            features.extend([0.0] * len(segs))
        else:
            for s in segs:
                features.append(s / total)

    # =========================================================
    # FEATURE GROUP 3: Inter-finger Spread Angles (4 values)
    # Angle between adjacent fingers at the MCP (knuckle) joints.
    # Captures natural finger spacing unique to each person.
    # =========================================================
    finger_tips = [THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]
    finger_bases = [THUMB_MCP, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]
    
    for i in range(4):
        angle = _angle_between(points, finger_tips[i], WRIST, finger_tips[i + 1])
        features.append(angle / 180.0)  # Normalize to 0-1

    # =========================================================
    # FEATURE GROUP 4: Palm Geometry (3 values)
    # Width/height ratio and other structural palm measurements.
    # =========================================================
    # Palm width: distance between index MCP and pinky MCP
    palm_width = _dist(points, INDEX_MCP, PINKY_MCP)
    features.append(palm_width / palm_size)
    
    # Palm height: wrist to middle MCP (this is 1.0 by definition, but
    # we can use wrist to middle fingertip as a proxy for total hand length)
    hand_length = _dist(points, WRIST, MIDDLE_TIP)
    features.append(hand_length / palm_size)
    
    # Thumb offset: how far the thumb sticks out relative to palm width
    thumb_offset = _dist(points, THUMB_TIP, INDEX_MCP)
    features.append(thumb_offset / palm_size)

    # =========================================================
    # FEATURE GROUP 5: Cross-finger Distances (6 values)
    # Distances between non-adjacent fingertips, normalized.
    # Captures unique hand spread geometry.
    # =========================================================
    tip_pairs = [
        (THUMB_TIP, MIDDLE_TIP),
        (THUMB_TIP, RING_TIP),
        (THUMB_TIP, PINKY_TIP),
        (INDEX_TIP, RING_TIP),
        (INDEX_TIP, PINKY_TIP),
        (MIDDLE_TIP, PINKY_TIP),
    ]
    for (a, b) in tip_pairs:
        features.append(_dist(points, a, b) / palm_size)

    # =========================================================
    # FEATURE GROUP 6: Wrist-to-fingertip ratios (5 values)
    # Distance from wrist to each fingertip, normalized.
    # =========================================================
    for tip in finger_tips:
        features.append(_dist(points, WRIST, tip) / palm_size)

    # =========================================================
    # FEATURE GROUP 7: MCP-to-MCP distances (3 values)
    # Adjacent knuckle distances normalized by palm width
    # =========================================================
    if palm_width > 1e-6:
        for i in range(len(MCP_JOINTS) - 1):
            features.append(_dist(points, MCP_JOINTS[i], MCP_JOINTS[i + 1]) / palm_width)

    return np.array(features, dtype=np.float64)
