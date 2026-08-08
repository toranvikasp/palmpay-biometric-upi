import numpy as np
from core.db import get_samples

"""
Palm Biometric Matcher v2
==========================
Uses Euclidean distance on identity-specific feature vectors.
Euclidean distance is better than cosine similarity for ratio-based features
because it measures ACTUAL differences in proportions, not just vector direction.
"""


def euclidean_distance(a: np.ndarray, b: np.ndarray) -> float:
    """
    Computes Euclidean distance between two feature vectors.
    Lower = more similar. 0.0 = identical.
    """
    try:
        return float(np.linalg.norm(a - b))
    except Exception as e:
        print(f"Error computing distance: {e}")
        return float('inf')


def verify_user(input_vector: np.ndarray, stored_vectors: list[np.ndarray], threshold: float = 0.15) -> tuple[float, str]:
    """
    Compares input_vector against stored_vectors using Euclidean distance.
    
    The threshold is a MAXIMUM DISTANCE. If the best (lowest) distance is
    below the threshold, the user is approved.
    
    Args:
        input_vector: Feature vector from live capture
        stored_vectors: List of stored feature vectors for the enrolled user
        threshold: Maximum allowed distance (lower = stricter)
    
    Returns:
        (best_distance, status): best_distance and "APPROVED" or "REJECTED"
    """
    if input_vector is None or not stored_vectors:
        return float('inf'), "REJECTED"
    
    # Compute mean of stored vectors for more stable comparison
    stored_mean = np.mean(stored_vectors, axis=0)
    
    # Distance to the mean template
    dist_to_mean = euclidean_distance(input_vector, stored_mean)
    
    # Also check individual samples and take the minimum
    best_individual = float('inf')
    for idx, stored_vec in enumerate(stored_vectors):
        d = euclidean_distance(input_vector, stored_vec)
        print(f"  Sample {idx+1}: distance = {d:.6f}")
        if d < best_individual:
            best_individual = d
    
    # Use the better of mean-distance and best-individual
    best_distance = min(dist_to_mean, best_individual)
    
    print(f"  Distance to mean: {dist_to_mean:.6f}")
    print(f"  Best individual:  {best_individual:.6f}")
    print(f"  Final distance:   {best_distance:.6f} (threshold: {threshold})")
    
    # APPROVED only if distance is BELOW threshold (close enough)
    status = "APPROVED" if best_distance <= threshold else "REJECTED"
    return best_distance, status


def verify_with_retry(input_func, user_id: str, max_retries: int = 2, threshold: float = 0.15) -> tuple[float, str]:
    """
    Attempts verification with retries.
    Returns the best (lowest) distance and final status.
    """
    stored_vectors = get_samples(user_id)
    if not stored_vectors:
        print(f"User '{user_id}' has no stored samples.")
        return float('inf'), "REJECTED"
    
    overall_best = float('inf')
    
    for attempt in range(max_retries + 1):
        print(f"\n=== Verification Attempt {attempt + 1}/{max_retries + 1} ===")
        input_vector = input_func()
        
        if input_vector is None:
            print("No hand captured.")
            continue
        
        distance, status = verify_user(input_vector, stored_vectors, threshold)
        if distance < overall_best:
            overall_best = distance
        
        if status == "APPROVED":
            return overall_best, "APPROVED"
        
        print(f"Attempt {attempt + 1} failed (distance: {distance:.6f}).")
    
    print(f"\nAll {max_retries + 1} attempts failed.")
    return overall_best, "FALLBACK_TO_PIN"
