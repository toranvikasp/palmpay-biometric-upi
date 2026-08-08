import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import time
import os
from logger import logger
from config import cfg

class CameraCapture:
    def __init__(self):
        self.cap = None
        self.detector = None
        self._init_detector()
        self._init_camera()
        self.prev_time = 0

    def _init_detector(self):
        """Initializes the new MediaPipe Tasks HandLandmarker."""
        model_path = 'hand_landmarker.task'
        if not os.path.exists(model_path):
            logger.error(f"Model file {model_path} not found. please download it.")
            return

        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=1,
            min_hand_detection_confidence=0.7,
            min_hand_presence_confidence=0.7,
            running_mode=vision.RunningMode.IMAGE
        )
        self.detector = vision.HandLandmarker.create_from_options(options)
        logger.info("MediaPipe HandLandmarker initialized (Tasks API).")

    def _init_camera(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            logger.error("Failed to open camera.")
            return False
        return True

    def get_frame(self):
        if not self.cap or not self.cap.isOpened():
            if not self._init_camera(): return None, None, None
            
        ret, frame = self.cap.read()
        if not ret:
            logger.warn("Frame drop detected. Reconnecting...")
            self._init_camera()
            return None, None, None
            
        frame = cv2.flip(frame, 1)
        
        # Calculate FPS
        curr_time = time.time()
        fps = 1 / (curr_time - self.prev_time) if self.prev_time > 0 else 0
        self.prev_time = curr_time
        
        cv2.putText(frame, f"FPS: {int(fps)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # New API processing
        results = None
        label = "Unknown"
        if self.detector:
            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            results = self.detector.detect(mp_image)
            
            if results and results.hand_landmarks:
                # Extract label (Left/Right)
                label = results.handedness[0][0].category_name
                cv2.putText(frame, f"Hand: {label}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                
                for hand_landmarks in results.hand_landmarks:
                    for lm in hand_landmarks:
                        px = int(lm.x * frame.shape[1])
                        py = int(lm.y * frame.shape[0])
                        cv2.circle(frame, (px, py), 3, (0, 255, 0), -1)

        return frame, results, label

    def get_stable_landmarks(self, timeout_sec=2):
        """Blocks until a steady hand is detected or timeout occurs."""
        start_time = time.time()
        history = []
        stability_thresh = cfg.get("system.stability_threshold")
        
        while (time.time() - start_time) < timeout_sec:
            frame, results, label = self.get_frame()
            if results and results.hand_landmarks:
                lms = results.hand_landmarks[0]
                pts = np.array([[lm.x, lm.y] for lm in lms])
                history.append(pts)
                if len(history) > 3: history.pop(0)
                
                if len(history) == 3:
                    diff = np.mean([np.linalg.norm(history[i] - history[i-1]) for i in range(1, 3)])
                    if diff < stability_thresh:
                        return lms, label
            time.sleep(0.01)
        return None, "Unknown"

    def release(self):
        if self.cap: self.cap.release()
        if self.detector: self.detector.close()
        cv2.destroyAllWindows()
