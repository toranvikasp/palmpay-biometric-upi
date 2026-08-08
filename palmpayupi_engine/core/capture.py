import cv2
import mediapipe as mp
import numpy as np
import time

# Use the explicit path to solutions to avoid ModuleNotFoundError on some platforms
try:
    import mediapipe.solutions.hands as mp_hands
    import mediapipe.solutions.drawing_utils as mp_drawing
except ModuleNotFoundError:
    import mediapipe.python.solutions.hands as mp_hands
    import mediapipe.python.solutions.drawing_utils as mp_drawing

class HandTracker:
    """
    A modular class to handle webcam capture and MediaPipe hand tracking
    with a guided capture overlay.
    """
    def __init__(self):
        # Open default webcam
        self.cap = cv2.VideoCapture(0)
        self.mp_hands = mp_hands
        self.mp_drawing = mp_drawing
        
        # Initialize MediaPipe Hands model
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7
        )
        
        # State for "hold steady" detection
        self._hand_in_zone_since = None
        self._last_center = None

    def _draw_guide_overlay(self, frame, hand_detected=False, progress=0.0):
        """
        Draws a dotted hand-shaped guide in the center of the frame.
        Changes color based on detection state.
        """
        h, w = frame.shape[:2]
        cx, cy = w // 2, h // 2
        
        # Guide region: an oval in the center
        axes_x = int(w * 0.18)
        axes_y = int(h * 0.30)
        
        # Color: gray when waiting, green when hand is detected, bright green when capturing
        if progress > 0:
            color = (0, 255, 100)  # Bright green = capturing
            thickness = 3
        elif hand_detected:
            color = (0, 220, 0)   # Green = hand in zone
            thickness = 2
        else:
            color = (180, 180, 180)  # Gray = waiting
            thickness = 2
        
        # Draw dotted ellipse (simulated with small arcs)
        num_dashes = 30
        for i in range(num_dashes):
            angle_start = int(i * 360 / num_dashes)
            angle_end = int(angle_start + 360 / num_dashes / 2)
            cv2.ellipse(frame, (cx, cy), (axes_x, axes_y), 0, angle_start, angle_end, color, thickness)
        
        # Draw 5 finger tip circles (dotted guide for fingers)
        finger_positions = [
            (cx - axes_x + 15, cy - axes_y + 30),   # Thumb
            (cx - int(axes_x * 0.45), cy - axes_y - 10),  # Index
            (cx, cy - axes_y - 20),                  # Middle
            (cx + int(axes_x * 0.45), cy - axes_y - 5),   # Ring
            (cx + axes_x - 15, cy - axes_y + 35),    # Pinky
        ]
        for (fx, fy) in finger_positions:
            cv2.circle(frame, (fx, fy), 8, color, thickness)
        
        # Draw palm center cross
        cross_size = 12
        cv2.line(frame, (cx - cross_size, cy), (cx + cross_size, cy), color, 1)
        cv2.line(frame, (cx, cy - cross_size), (cx, cy + cross_size), color, 1)
        
        # Progress bar at the bottom of the guide zone
        if progress > 0:
            bar_y = cy + axes_y + 25
            bar_w = int(axes_x * 2 * progress)
            bar_x_start = cx - axes_x
            cv2.rectangle(frame, (bar_x_start, bar_y - 6), (bar_x_start + bar_w, bar_y + 6), (0, 255, 100), -1)
            cv2.rectangle(frame, (cx - axes_x, bar_y - 6), (cx + axes_x, bar_y + 6), color, 2)
        
        # Instruction text
        if progress > 0:
            text = "Hold still... Capturing"
            text_color = (0, 255, 100)
        elif hand_detected:
            text = "Hand detected! Hold steady..."
            text_color = (0, 220, 0)
        else:
            text = "Place your palm inside the guide"
            text_color = (200, 200, 200)
            
        font = cv2.FONT_HERSHEY_SIMPLEX
        text_size = cv2.getTextSize(text, font, 0.7, 2)[0]
        text_x = (w - text_size[0]) // 2
        text_y = cy + axes_y + 60
        # Dark background for text readability
        cv2.rectangle(frame, (text_x - 10, text_y - text_size[1] - 10), 
                      (text_x + text_size[0] + 10, text_y + 10), (0, 0, 0), -1)
        cv2.putText(frame, text, (text_x, text_y), font, 0.7, text_color, 2)
        
        return frame

    def _is_hand_in_guide_zone(self, landmarks, frame_shape):
        """Check if the palm center (landmark 9 = middle finger MCP) is within the guide zone."""
        if not landmarks:
            return False
            
        h, w = frame_shape[:2]
        cx, cy = w // 2, h // 2
        axes_x = int(w * 0.18)
        axes_y = int(h * 0.30)
        
        # Use wrist (0) and middle finger MCP (9) to estimate palm center
        wrist = landmarks[0]
        mcp9 = landmarks[9]
        palm_cx = int((wrist.x + mcp9.x) / 2 * w)
        palm_cy = int((wrist.y + mcp9.y) / 2 * h)
        
        # Check if palm center is inside the elliptical guide zone
        dx = (palm_cx - cx) / axes_x
        dy = (palm_cy - cy) / axes_y
        return (dx * dx + dy * dy) <= 1.0

    def process_frame_guided(self, hold_seconds=1.5):
        """
        Reads a frame, detects hand, draws guide overlay, and tracks
        how long the hand has been held steady in the zone.
        
        Returns:
            success (bool): Whether the frame was successfully read.
            frame (numpy.ndarray): The processed frame with guide overlay.
            landmarks (list or None): Landmarks if hand is detected.
            ready (bool): True if hand has been held steady long enough to capture.
            progress (float): 0.0-1.0 progress of hold time.
        """
        success, frame = self.cap.read()
        if not success:
            return False, None, None, False, 0.0

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)

        landmarks_list = None
        hand_in_zone = False
        progress = 0.0
        ready = False

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                self.mp_drawing.draw_landmarks(
                    frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS
                )
                landmarks_list = hand_landmarks.landmark
                
                # Check if hand is inside the guide zone
                hand_in_zone = self._is_hand_in_guide_zone(landmarks_list, frame.shape)
                
                if hand_in_zone:
                    if self._hand_in_zone_since is None:
                        self._hand_in_zone_since = time.time()
                    elapsed = time.time() - self._hand_in_zone_since
                    progress = min(elapsed / hold_seconds, 1.0)
                    if elapsed >= hold_seconds:
                        ready = True
                else:
                    self._hand_in_zone_since = None
        else:
            self._hand_in_zone_since = None

        # Draw the guide overlay on top
        frame = self._draw_guide_overlay(frame, hand_detected=hand_in_zone, progress=progress)

        return True, frame, landmarks_list, ready, progress

    def process_frame(self):
        """
        Legacy method: Reads a frame, detects hand, draws landmarks.
        """
        success, frame = self.cap.read()
        if not success:
            return False, None, None

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)

        landmarks_list = None
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                self.mp_drawing.draw_landmarks(
                    frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS
                )
                landmarks_list = hand_landmarks.landmark

        return True, frame, landmarks_list

    def reset_hold(self):
        """Reset the hold-steady timer."""
        self._hand_in_zone_since = None

    def release(self):
        """Release webcam and MediaPipe resources."""
        self.cap.release()
        self.hands.close()

def main():
    tracker = HandTracker()
    print("Starting webcam... Press ESC to exit.")
    
    while True:
        success, frame, landmarks, ready, progress = tracker.process_frame_guided()
        if not success:
            print("Failed to read from webcam.")
            break

        if ready:
            print("Hand held steady! Ready to capture.")

        cv2.imshow("Hand Tracking", frame)
        
        if cv2.waitKey(1) & 0xFF == 27:
            print("ESC pressed. Exiting...")
            break

    tracker.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
