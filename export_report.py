import json
import csv
from datetime import datetime
import os

class ReportExporter:
    def __init__(self):
        self.session_data = {
            "start_time": datetime.now().isoformat(),
            "attempts": [],
            "stats": {
                "approvals": 0,
                "rejections": 0,
                "latency_avg_ms": 0
            }
        }

    def add_attempt(self, user_id, score, status, latency_ms):
        entry = {
            "time": datetime.now().isoformat(),
            "user_id": user_id,
            "score": score,
            "status": status,
            "latency": latency_ms
        }
        self.session_data["attempts"].append(entry)
        if status == "APPROVED":
            self.session_data["stats"]["approvals"] += 1
        else:
            self.session_data["stats"]["rejections"] += 1

    def save_reports(self):
        # JSON Report
        with open("demo_report.json", "w") as f:
            json.dump(self.session_data, f, indent=4)
            
        # CSV Metrics
        with open("accuracy_metrics.csv", "w", newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["Time", "User", "Score", "Status", "Latency"])
            for att in self.session_data["attempts"]:
                writer.writerow([att["time"], att["user_id"], att["score"], att["status"], att["latency"]])
        
        print(f"✅ Reports exported: demo_report.json, accuracy_metrics.csv")
