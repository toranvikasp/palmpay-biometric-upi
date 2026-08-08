"""
enrollment_manager.py — Quality-Gated Enrollment with Adaptive Calibration
Ensures only high-quality palm scans are enrolled, and computes
a per-user verification threshold based on intra-class variance.
"""
import numpy as np
from typing import List, Tuple, Optional

# ─── Quality Scoring ─────────────────────────────────────────────────────

def calculate_quality_score(landmarks, history: list) -> float:
    """
    Compute capture quality score (0.0–1.0).
    Weights: stability (0.4), landmark confidence proxy (0.3), feature variance (0.3).
    Accepts landmark objects or (21, 3) ndarray.
    """
    if isinstance(landmarks, np.ndarray):
        pts = landmarks
    else:
        pts = np.array([
            [lm.x, lm.y, getattr(lm, 'z', 0.0)] for lm in landmarks
        ])

    # ── Stability (motion across recent frames) ──
    if len(history) < 2:
        stability = 0.6
    else:
        recent = history[-3:] if len(history) >= 3 else history
        diffs = []
        for i in range(1, len(recent)):
            prev = recent[i - 1] if isinstance(recent[i - 1], np.ndarray) \
                else np.array([[lm.x, lm.y, getattr(lm, 'z', 0.0)] for lm in recent[i - 1]])
            curr = recent[i] if isinstance(recent[i], np.ndarray) \
                else np.array([[lm.x, lm.y, getattr(lm, 'z', 0.0)] for lm in recent[i]])
            diffs.append(np.mean(np.linalg.norm(curr - prev, axis=1)))
        stability = max(0.0, 1.0 - np.mean(diffs) / 0.05)

    # ── Landmark confidence proxy (spatial spread) ──
    spread = float(np.std(pts))
    conf = min(1.0, spread / 0.15)

    # ── Feature variance (ensures non-degenerate pose) ──
    feat_var = float(np.var(pts))
    var_score = min(1.0, feat_var / 0.02)

    score = stability * 0.4 + conf * 0.3 + var_score * 0.3
    return float(np.clip(score, 0.0, 1.0))


# ─── Threshold Calibration ──────────────────────────────────────────────

def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Local cosine similarity (avoids circular import with matcher_engine)."""
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def calibrate_threshold(vectors: List[np.ndarray]) -> float:
    """
    Compute optimal per-user threshold from enrollment vectors.
    Uses intra-class pairwise cosine similarity.
    threshold = mean - 1.5 * std, clamped to [0.85, 0.95].
    """
    if len(vectors) < 2:
        return 0.90

    scores = []
    for i in range(len(vectors)):
        for j in range(i + 1, len(vectors)):
            scores.append(_cosine_sim(vectors[i], vectors[j]))

    mean_s = float(np.mean(scores))
    std_s = float(np.std(scores))
    threshold = mean_s - 1.5 * std_s
    return float(np.clip(threshold, 0.85, 0.95))


# ─── Enrollment Session ─────────────────────────────────────────────────

class EnrollmentSession:
    """Manages multi-sample enrollment with quality gating and calibration."""

    def __init__(self, user_id: str, target_samples: int = 5):
        self.user_id = user_id
        self.target = target_samples
        self.samples: List[np.ndarray] = []
        self.qualities: List[float] = []
        self.threshold: float = 0.90
        self.min_quality = 0.78

    def add_sample(
        self, vector: np.ndarray, quality: float
    ) -> Tuple[bool, str]:
        """Add a sample if it passes quality gating."""
        if quality < self.min_quality:
            msg = f"❌ Quality {quality:.2f} < {self.min_quality} — rejected"
            print(msg)
            return False, msg

        self.samples.append(vector)
        self.qualities.append(quality)
        msg = (
            f"📊 Quality: {quality:.2f} | "
            f"Sample {len(self.samples)}/{self.target}"
        )
        print(msg)
        return True, msg

    def is_complete(self) -> bool:
        return len(self.samples) >= self.target

    def finalize(self) -> Tuple[float, float]:
        """Calibrate threshold and return (threshold, avg_quality)."""
        if len(self.samples) >= 2:
            self.threshold = calibrate_threshold(self.samples)
        avg_q = float(np.mean(self.qualities)) if self.qualities else 0.0
        print(
            f"📊 Enrollment Done | Threshold: {self.threshold:.3f} | "
            f"Avg Quality: {avg_q:.2f}"
        )
        return self.threshold, avg_q


# ─── Mock Test ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Testing enrollment_manager.py...\n")

    np.random.seed(42)

    # Mock quality scoring
    class MockLM:
        def __init__(self, x, y, z):
            self.x, self.y, self.z = x, y, z

    mock_lms = [MockLM(0.5 + np.random.normal(0, 0.05),
                       0.5 + np.random.normal(0, 0.05),
                       np.random.normal(0, 0.02)) for _ in range(21)]
    q = calculate_quality_score(mock_lms, [])
    print(f"  Quality score (no history): {q:.3f}")

    # Enrollment session
    session = EnrollmentSession("user_test")
    base = np.random.rand(76)
    for i in range(5):
        vec = base + np.random.normal(0, 0.01, 76)
        quality = 0.80 + np.random.uniform(0, 0.15)
        session.add_sample(vec, quality)

    assert session.is_complete()
    thresh, avg_q = session.finalize()
    print(f"\n  Threshold: {thresh:.3f}, Avg Quality: {avg_q:.3f}")

    # Calibration test
    vecs = [base + np.random.normal(0, 0.01, 76) for _ in range(5)]
    t = calibrate_threshold(vecs)
    print(f"  Standalone calibration: {t:.3f}")

    print("\n✅ enrollment_manager.py PASSED")
