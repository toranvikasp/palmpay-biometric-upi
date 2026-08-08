import cv2
import numpy as np
from core.capture import HandTracker
from core.features import extract_features
from core.matcher import verify_user
from core.db import store_sample, get_samples, is_enrolled

def run_test():
    print("--- PalmPay UPI Engine: Quick Test Runner ---")
    user_id = "test_user_123"
    tracker = HandTracker()
    
    print("\n1. Enrollment Test")
    print("Please hold your hand in front of the camera for 3 seconds...")
    
    samples = []
    while len(samples) < 3:
        success, frame, landmarks = tracker.process_frame()
        if success and landmarks:
            vector = extract_features(landmarks)
            if vector is not None:
                samples.append(vector)
                print(f"Captured sample {len(samples)}/3")
                cv2.waitKey(1000) # Wait a bit between samples
        
        if success:
            cv2.imshow("Test Runner", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break
            
    if len(samples) == 3:
        print("Saving samples to DB...")
        for s in samples:
            store_sample(user_id, s)
        print(f"User {user_id} enrolled: {is_enrolled(user_id)}")
    
    print("\n2. Verification Test")
    print("Hold your hand again to verify...")
    
    stored = get_samples(user_id)
    verified = False
    
    # Try to verify for 5 seconds
    import time
    start = time.time()
    while time.time() - start < 5:
        success, frame, landmarks = tracker.process_frame()
        if success and landmarks:
            vector = extract_features(landmarks)
            if vector is not None:
                score, status = verify_user(vector, stored)
                if status == "APPROVED":
                    print(f"MATCH FOUND! Score: {score:.4f}")
                    verified = True
                    break
        
        if success:
            cv2.imshow("Test Runner", frame)
    
    if not verified:
        print("Verification failed or timed out.")
        
    tracker.release()
    cv2.destroyAllWindows()
    print("\nTest completed.")

if __name__ == "__main__":
    run_test()
