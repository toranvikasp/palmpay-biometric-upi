import cv2
import time
import numpy as np
from camera_capture import CameraCapture
import feature_extractor
import db_connector
import matcher_engine
import enrollment_manager
from logger import logger
from export_report import ReportExporter

class PalmPayDemo:
    def __init__(self):
        self.cam = CameraCapture()
        self.db = db_connector.DBConnector()
        self.exporter = ReportExporter()
        self.state = "IDLE"
        self.current_user = None
        self.session = None
        self.last_msg = ""
        self.last_score = 0.0
        self.db.init_db()

    def draw_overlay(self, frame, text, color=(0, 255, 0)):
        h, w, _ = frame.shape
        cv2.rectangle(frame, (0, h-60), (w, h), (40, 40, 40), -1)
        cv2.putText(frame, text, (20, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    def run(self):
        logger.info("Starting PalmPay Demo State Machine...")
        
        while True:
            frame, results, label = self.cam.get_frame()
            if frame is None: continue
            
            key = cv2.waitKey(1) & 0xFF
            
            if self.state == "IDLE":
                self.draw_overlay(frame, "[E] Enroll | [V] Verify | [ESC] Exit", (255, 255, 255))
                if key == ord('e'):
                    self.current_user = input("Enter User ID for enrollment: ").strip()
                    self.session = enrollment_manager.EnrollmentSession(self.current_user)
                    self.state = "ENROLLING"
                elif key == ord('v'):
                    self.current_user = input("Enter User ID to verify: ").strip()
                    self.state = "VERIFYING"
                elif key == 27: break

            if self.state == "ENROLLING":
                status = f"Enrolling {self.current_user}: {len(self.session.samples)}/5 | Hand: {label}"
                self.draw_overlay(frame, status, (0, 255, 255))
                
                if results and results.hand_landmarks:
                    lms = results.hand_landmarks[0]
                    quality = enrollment_manager.calculate_quality_score(lms, [])
                    
                    if key == ord('s'): 
                        vec = feature_extractor.extract_vector(lms, label)
                        if vec is not None:
                            self.db.store_vector(self.current_user, feature_extractor.vector_to_safe_string(vec))
                            self.session.samples.append(vec)
                
                if self.session.is_complete():
                    self.state = "IDLE"
                    logger.info("Enrollment Complete.")

            elif self.state == "VERIFYING":
                self.draw_overlay(frame, f"Searching for {self.current_user}'s {label} Palm...", (0, 255, 255))
                if results and results.hand_landmarks:
                    start = time.time()
                    lms = results.hand_landmarks[0]
                    vec = feature_extractor.extract_vector(lms, label)
                    if vec is not None:
                        gallery_strs = self.db.get_vectors(self.current_user)
                        gallery = [feature_extractor.safe_string_to_vector(s) for s in gallery_strs]
                        res = matcher_engine.verify_user(vec, gallery)
                        latency = (time.time() - start) * 1000
                        self.exporter.add_attempt(self.current_user, res['score'], res['status'], latency)
                        
                        if res['status'] == "APPROVED":
                            logger.info(f"MATCH FOUND: {res['score']:.4f}")
                            self.state = "CONFIRMING"
                            self.last_score = res['score']
                            self.last_msg = f"Match: {res['score']:.4f}. Confirm 50$ Payment?"
                        elif res['score'] == 0.0 and res['confidence'] == 0.0 and gallery:
                            # ── Wrong hand detected ──
                            enrolled_hand = "Right" if gallery[0][-1] > 0.5 else "Left"
                            # Red border flash
                            cv2.rectangle(frame, (0, 0), (frame.shape[1], frame.shape[0]), (0, 0, 255), 8)
                            h = frame.shape[0]
                            cv2.rectangle(frame, (0, h-100), (frame.shape[1], h), (0, 0, 180), -1)
                            cv2.putText(frame, f"WRONG HAND! Show your {enrolled_hand} palm.", 
                                        (20, h-60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                            cv2.putText(frame, f"You enrolled with: {enrolled_hand} | Detected: {label}",
                                        (20, h-25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 255), 1)
                            cv2.imshow("PalmPay demo", frame)
                            cv2.waitKey(1500)
                        else:
                            self.draw_overlay(frame, f"NO MATCH ({res['score']:.3f})", (0, 0, 255))
                            cv2.imshow("PalmPay demo", frame)
                            cv2.waitKey(500) 
            
            elif self.state == "CONFIRMING":
                self.draw_overlay(frame, f"💰 {self.last_msg} [Y/N]", (0, 255, 0))
                if key == ord('y'):
                    logger.info("Payment Confirmed.")
                    self.db.log_transaction(self.current_user, amount=50.00, status="COMPLETED", match_score=self.last_score)
                    self.draw_overlay(frame, "✅ Payment Success. Logged to DB.", (0, 255, 0))
                    cv2.imshow("PalmPay demo", frame)
                    cv2.waitKey(1500)
                    self.state = "IDLE"
                elif key == ord('n'):
                    logger.warn("Payment Cancelled.")
                    self.db.log_transaction(self.current_user, amount=50.00, status="CANCELLED", match_score=self.last_score)
                    self.state = "IDLE"

            elif self.state == "FALLBACK":
                self.draw_overlay(frame, "❌ Rejected. Returning to IDLE...", (0, 0, 255))
                time.sleep(1)
                self.state = "IDLE"

            cv2.imshow("PalmPay demo", frame)
            if key == 27: break

        self.cam.release()
        self.exporter.save_reports()

if __name__ == "__main__":
    demo = PalmPayDemo()
    demo.run()
