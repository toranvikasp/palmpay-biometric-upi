import numpy as np
import time
import feature_extractor
import matcher_engine
from logger import logger

def run_self_test():
    """Full pipeline simulation: enroll → match → verify. Zero camera/DB required."""
    print("\n" + "="*60)
    print("  PALMPAY AUTOMATED PIPELINE SELF-TEST (76-dim)")
    print("="*60)

    np.random.seed(42)

    # 1. Generate mock enrollment gallery (76-dim, Right hand)
    print("\n[1] Generating mock enrollment vectors...")
    base = np.concatenate([np.random.rand(75), [1.0]])  # Right hand
    gallery = [base + np.random.normal(0, 0.01, 76) for _ in range(5)]
    print(f"    Gallery: {len(gallery)} samples, dim={gallery[0].shape[0]}")

    # 2. Calibrate threshold
    thresh = matcher_engine.calibrate_threshold(gallery)
    print(f"    Calibrated threshold: {thresh:.4f}")

    # 3. Test: Valid user, SAME hand
    print("\n[2] Testing VALID user (same hand)...")
    live = base + np.random.normal(0, 0.02, 76)
    res_pos = matcher_engine.verify_user(live, gallery, thresh)
    print(f"    Result: {res_pos['status']} | Score: {res_pos['score']:.4f} | Confidence: {res_pos['confidence']:.2f}")

    # 4. Test: Intruder, same hand type
    print("\n[3] Testing INTRUDER (different person)...")
    intruder = np.concatenate([np.random.rand(75), [1.0]])
    res_neg = matcher_engine.verify_user(intruder, gallery, thresh)
    print(f"    Result: {res_neg['status']} | Score: {res_neg['score']:.4f} | Confidence: {res_neg['confidence']:.2f}")

    # 5. Test: Wrong hand
    print("\n[4] Testing WRONG HAND (Left vs enrolled Right)...")
    wrong = base.copy()
    wrong[-1] = 0.0
    res_hand = matcher_engine.verify_user(wrong, gallery, thresh)
    print(f"    Result: {res_hand['status']} | Score: {res_hand['score']:.4f}")

    # 6. Results
    print("\n" + "-"*60)
    success = (res_pos['status'] == "APPROVED"
               and res_neg['status'] == "REJECTED"
               and res_hand['status'] == "REJECTED")

    if success:
        print("  ✅ ALL TESTS PASSED — Pipeline logic verified.")
    else:
        print("  ❌ TESTS FAILED — Check thresholds or feature engine.")

    print("-"*60)
    return success

if __name__ == "__main__":
    run_self_test()
