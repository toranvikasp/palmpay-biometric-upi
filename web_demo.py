import cv2
import time
import math
import threading
from flask import Flask, render_template, Response, jsonify, request

import numpy as np
from camera_capture import CameraCapture
import feature_extractor
import db_connector
import matcher_engine
import enrollment_manager
from logger import logger
from export_report import ReportExporter

app = Flask(__name__)

class WebDemoState:
    def __init__(self):
        self.cam = CameraCapture()
        self.db = db_connector.DBConnector()
        self.exporter = ReportExporter()
        self.state = "IDLE"
        self.current_user = None
        self.session = None
        self.last_msg = ""
        self.last_score = 0.0
        self.temp_score = 0.0
        self.manual_action = None
        self.success_time = 0
        self.last_capture_time = 0
        self.db.init_db()
        logger.info("WebDemoState initialized.")

demo = WebDemoState()

@app.route('/')
def index():
    return render_template('index.html')

def draw_overlay(frame, text, color=(0, 255, 0)):
    h, w, _ = frame.shape
    cv2.rectangle(frame, (0, h-60), (w, h), (40, 40, 40), -1)
    cv2.putText(frame, text, (20, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

def generate_frames():
    global demo
    logger.info("Starting Web Video Stream...")
    
    while True:
        frame, results, label = demo.cam.get_frame()
        if frame is None: 
            time.sleep(0.01)
            continue
            
        action = demo.manual_action
        demo.manual_action = None # reset action
        
        # ── Draw Alignment Guide ──
        h, w, _ = frame.shape
        cx, cy = w // 2, h // 2 - 40
        radius = 120
        is_aligned = False
        
        if demo.state in ["ENROLLING", "VERIFYING"]:
            if results and results.hand_landmarks:
                lms = results.hand_landmarks[0]
                # Palm center = weighted avg of wrist(0) and middle MCP(9)
                px, py = int(lms[0].x * w), int(lms[0].y * h)
                mx, my = int(lms[9].x * w), int(lms[9].y * h)
                palm_cx, palm_cy = (px + mx) // 2, (py + my) // 2
                
                dist = math.sqrt((palm_cx - cx)**2 + (palm_cy - cy)**2)
                if dist < 60: is_aligned = True
            
            # Draw Guide Circle
            color = (0, 255, 0) if is_aligned else (200, 200, 200)
            thickness = 2 if is_aligned else 1
            cv2.circle(frame, (cx, cy), radius, color, thickness, cv2.LINE_AA)
            # Add 'Align Palm Here' text
            cv2.putText(frame, "ALIGN PALM HERE", (cx - 80, cy - radius - 15), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
        
        if demo.state == "IDLE":
            draw_overlay(frame, "System Standby - Awaiting Command", (200, 200, 200))

        elif demo.state == "ENROLLING":
            status = f"Enrolling {demo.current_user}: {len(demo.session.samples)}/5 | Hand: {label}"
            draw_overlay(frame, status, (0, 255, 255))
            
            if results and results.hand_landmarks:
                lms = results.hand_landmarks[0]
                quality = enrollment_manager.calculate_quality_score(lms, [])
                
                # ── Automatic & Manual Capture ──
                current_time = time.time()
                if (quality > 0.82 and is_aligned and (current_time - demo.last_capture_time) > 0.7) or action == 'capture':
                    vec = feature_extractor.extract_vector(lms, label)
                    if vec is not None:
                        demo.db.store_vector(demo.current_user, feature_extractor.vector_to_safe_string(vec))
                        demo.session.samples.append(vec)
                        demo.last_capture_time = current_time
                        logger.info(f"Captured enrollment sample {len(demo.session.samples)}/5")
            
            if demo.session.is_complete():
                demo.state = "IDLE"
                demo.last_msg = "Enrollment Complete."
                logger.info("Enrollment Complete.")

        elif demo.state == "VERIFYING":
            draw_overlay(frame, f"Searching for {demo.current_user}'s {label} Palm...", (0, 255, 255))
            if results and results.hand_landmarks:
                start = time.time()
                lms = results.hand_landmarks[0]
                vec = feature_extractor.extract_vector(lms, label)
                if vec is not None:
                    gallery_strs = demo.db.get_vectors(demo.current_user)
                    gallery = [feature_extractor.safe_string_to_vector(s) for s in gallery_strs]
                    res = matcher_engine.verify_user(vec, gallery)
                    demo.temp_score = res['score']
                    latency = (time.time() - start) * 1000
                    demo.exporter.add_attempt(demo.current_user, res['score'], res['status'], latency)
                    
                    if res['status'] == "APPROVED":
                        logger.info(f"MATCH FOUND for {demo.current_user}: {res['score']:.4f}")
                        demo.state = "CONFIRMING"
                        demo.last_score = res['score']
                        demo.last_msg = f"Match: {demo.current_user} ({res['score']:.2f}). Confirm $50?"
                    elif res['score'] == 0.0 and res['confidence'] == 0.0 and gallery:
                        enrolled_hand = "Right" if gallery[0][-1] > 0.5 else "Left"
                        cv2.rectangle(frame, (0, 0), (frame.shape[1], frame.shape[0]), (0, 0, 255), 8)
                        h = frame.shape[0]
                        cv2.rectangle(frame, (0, h-100), (frame.shape[1], h), (0, 0, 180), -1)
                        cv2.putText(frame, f"WRONG HAND! Show your {enrolled_hand} palm.", (20, h-60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                        cv2.putText(frame, f"You enrolled with: {enrolled_hand} | Detected: {label}",(20, h-25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 255), 1)
                    else:
                        draw_overlay(frame, f"NO MATCH ({res['score']:.3f})", (0, 0, 255))
        
        elif demo.state == "CONFIRMING":
            draw_overlay(frame, f"💰 {demo.last_msg} (Awaiting Input)", (0, 255, 0))
            if action == 'confirm':
                logger.info("Payment Confirmed.")
                demo.db.log_transaction(demo.current_user, amount=50.00, status="COMPLETED", match_score=demo.last_score)
                demo.state = "SUCCESS"
                demo.success_time = time.time()
            elif action == 'cancel':
                logger.warn("Payment Cancelled.")
                demo.db.log_transaction(demo.current_user, amount=50.00, status="CANCELLED", match_score=demo.last_score)
                demo.state = "IDLE"
                demo.temp_score = 0.0
                
        elif demo.state == "SUCCESS":
            draw_overlay(frame, "✅ Payment Success. Logged to DB.", (0, 255, 0))
            if time.time() - getattr(demo, 'success_time', 0) > 2.0:
                demo.state = "IDLE"

        # Encode frame to stream
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/status')
def status():
    return jsonify({
        "state": demo.state,
        "user": demo.current_user,
        "message": demo.last_msg,
        "score": demo.last_score,
        "temp_score": getattr(demo, 'temp_score', 0.0)
    })

@app.route('/api/start_enroll', methods=['POST'])
def start_enroll():
    data = request.json
    demo.current_user = data.get("user_id")
    if demo.current_user:
        demo.session = enrollment_manager.EnrollmentSession(demo.current_user)
        demo.state = "ENROLLING"
        return jsonify({"status": "ok"})
    return jsonify({"error": "No user_id"}), 400

@app.route('/api/start_verify', methods=['POST'])
def start_verify():
    data = request.json
    demo.current_user = data.get("user_id")
    if demo.current_user:
        demo.state = "VERIFYING"
        return jsonify({"status": "ok"})
    return jsonify({"error": "No user_id"}), 400

@app.route('/api/action', methods=['POST'])
def take_action():
    data = request.json
    demo.manual_action = data.get("action")
    return jsonify({"status": "ok"})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8080, threaded=True)
