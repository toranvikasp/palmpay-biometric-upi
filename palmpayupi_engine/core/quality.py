import cv2
import numpy as np

def check_camera_quality(frame: np.ndarray, blur_threshold: float = 100.0, brightness_threshold: float = 40.0) -> bool:
    """
    Detects if the frame is too blurry or too dark.
    Returns True if quality is acceptable, False otherwise.
    """
    if frame is None:
        return False
        
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Check blur via Laplacian variance
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    if laplacian_var < blur_threshold:
        print(f"Frame is too blurry (variance: {laplacian_var:.2f}).")
        return False
        
    # Check lighting via mean brightness
    mean_brightness = np.mean(gray)
    if mean_brightness < brightness_threshold:
        print(f"Frame is too dark. Move to better light. (brightness: {mean_brightness:.2f})")
        return False
        
    return True
