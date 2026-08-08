import streamlit as st
import cv2
import numpy as np
import time

# Update Python path so we can import 'core' in Streamlit if run from another directory
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.capture import HandTracker
from core.features import extract_features
from core.db import (store_sample, get_samples, is_enrolled, log_transaction, 
                      get_transactions, get_connection, get_all_table_data)
from core.matcher import verify_user, verify_with_retry
from core.quality import check_camera_quality

st.set_page_config(page_title="PalmPay UPI Demo", layout="centered")

def init_session():
    if "user_id" not in st.session_state:
        st.session_state["user_id"] = "demo_user"
    if "flow_step" not in st.session_state:
        st.session_state["flow_step"] = "home"
    if "payment_target" not in st.session_state:
        st.session_state["payment_target"] = "XYZ Store"
    if "payment_amount" not in st.session_state:
        st.session_state["payment_amount"] = 500
    if "last_match_score" not in st.session_state:
        st.session_state["last_match_score"] = None
        
init_session()

def capture_single_vector_guided(status_placeholder=None, hold_seconds=1.5):
    """
    Captures a single valid feature vector using the guided overlay.
    User must hold hand inside the dotted guide for hold_seconds.
    """
    tracker = HandTracker()
    start_time = time.time()
    feature_vector = None
    
    cam_placeholder = st.empty()
    
    while time.time() - start_time < 15:
        success, frame, landmarks, ready, progress = tracker.process_frame_guided(hold_seconds=hold_seconds)
        if not success:
            continue
            
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        cam_placeholder.image(rgb_frame, channels="RGB", use_container_width=True)
        
        if ready and landmarks:
            if not check_camera_quality(frame):
                if status_placeholder:
                    status_placeholder.warning("⚠️ Poor lighting or blur. Move to better light.")
                tracker.reset_hold()
                continue
                
            vector = extract_features(landmarks)
            if vector is not None:
                feature_vector = vector
                if status_placeholder:
                    status_placeholder.success("✅ Palm captured!")
                time.sleep(0.5)
                break
            else:
                tracker.reset_hold()
                
    cam_placeholder.empty()
    tracker.release()
    return feature_vector

def enroll_user():
    st.header("✋ Enroll Your Palm")
    user_id = st.session_state["user_id"]
    
    if is_enrolled(user_id):
        st.info("✅ You are already enrolled!")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Back Home"):
                st.session_state["flow_step"] = "home"
                st.rerun()
        with col2:
            if st.button("🔄 Re-Enroll (Clear Data)"):
                # Clear existing samples by dropping and recreating
                import mysql.connector
                from core.db import DB_CONFIG
                conn = mysql.connector.connect(**DB_CONFIG)
                cursor = conn.cursor()
                cursor.execute("DELETE FROM Palm_Biometrics WHERE user_id = %s", (user_id,))
                conn.commit()
                conn.close()
                st.rerun()
        return

    st.write("We need **5 samples** of your palm.")
    st.write("👉 Place your hand inside the **dotted guide** and **hold still** until captured.")
    st.info("💡 Keep the SAME hand in a similar open-palm position for all 5 captures.")
    
    if st.button("🟢 Start Enrollment"):
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        samples_collected = 0
        while samples_collected < 5:
            status_text.info(f"📸 Capturing sample {samples_collected + 1}/5 — Place hand in the guide...")
            vector = capture_single_vector_guided(status_text, hold_seconds=1.5)
            
            if vector is not None:
                if store_sample(user_id, vector):
                    samples_collected += 1
                    progress_bar.progress(samples_collected / 5)
                    if samples_collected < 5:
                        status_text.info("✅ Good! Move hand slightly and place it back.")
                        time.sleep(1.5) 
                else:
                    status_text.error("❌ Database Error.")
                    break
            else:
                status_text.error("⏰ Timeout. Please try again.")
                break
                
        if samples_collected == 5:
            st.balloons()
            st.success("✅ Enrollment Complete! Your palm identity is saved.")
            st.session_state["flow_step"] = "home"
            time.sleep(2)
            st.rerun()

def verify_and_pay():
    st.header("🔒 Verify & Pay")
    user_id = st.session_state["user_id"]
    
    if not is_enrolled(user_id):
        st.error("❌ Please enroll first!")
        if st.button("Go to Enrollment"):
            st.session_state["flow_step"] = "enroll"
            st.rerun()
        return

    st.write("Place the **same palm** you enrolled inside the guide.")
    status_placeholder = st.empty()
    
    if st.button("🔍 Start Verification Scan"):
        def get_input():
            return capture_single_vector_guided(status_placeholder, hold_seconds=1.5)
        
        # threshold=0.15: max Euclidean distance for match
        distance, status = verify_with_retry(get_input, user_id, max_retries=2, threshold=0.15)
        
        # Store match score for transaction logging
        st.session_state["last_match_score"] = float(distance) if distance else None
        
        if status == "APPROVED":
            status_placeholder.success(f"✅ Identity Verified! (Distance: {distance:.4f})")
            time.sleep(1)
            st.session_state["flow_step"] = "confirm_payment"
            st.rerun()
        elif status == "FALLBACK_TO_PIN":
            status_placeholder.error(f"❌ Verification failed. Distance: {distance:.4f} (need < 0.15)")
            log_transaction(user_id, st.session_state["payment_amount"], 
                          st.session_state["payment_target"], "FAILED", 
                          float(distance), "BIOMETRIC")
            time.sleep(1)
            st.session_state["flow_step"] = "fallback"
            st.rerun()
        else:
            log_transaction(user_id, st.session_state["payment_amount"], 
                          st.session_state["payment_target"], "REJECTED", 
                          float(distance), "BIOMETRIC")
            st.error(f"❌ Rejected (Distance: {distance:.4f})")

def confirm_payment():
    st.header("💸 Confirm Payment")
    user_id = st.session_state["user_id"]
    amount = st.session_state["payment_amount"]
    target = st.session_state["payment_target"]
    match_score = st.session_state.get("last_match_score")
    
    st.write(f"### Send ₹{amount} to {target}?")
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("✅ Confirm"):
            # ── Log transaction to MySQL ──
            success = log_transaction(user_id, amount, target, "COMPLETED", match_score, "BIOMETRIC")
            if success:
                st.success("✅ Transaction Approved & Logged to Database")
            else:
                st.warning("✅ Transaction Approved (DB log failed — check MySQL connection)")
            time.sleep(2)
            st.session_state["flow_step"] = "home"
            st.rerun()
    with col2:
        if st.button("❌ Cancel"):
            # ── Log cancelled transaction to MySQL ──
            log_transaction(user_id, amount, target, "CANCELLED", match_score, "BIOMETRIC")
            st.warning("Transaction Cancelled & Logged")
            time.sleep(1)
            st.session_state["flow_step"] = "home"
            st.rerun()

def fallback():
    st.header("🔑 Verification Failed")
    st.error("Biometric verification failed. Fallback to UPI PIN.")
    user_id = st.session_state["user_id"]
    amount = st.session_state["payment_amount"]
    target = st.session_state["payment_target"]
    
    pin = st.text_input("Enter UPI PIN", type="password")
    if st.button("Submit PIN"):
        if pin:
            # ── Log PIN-verified transaction to MySQL ──
            log_transaction(user_id, amount, target, "COMPLETED", None, "UPI_PIN")
            st.success("✅ Transaction Approved via PIN & Logged to Database")
            time.sleep(2)
            st.session_state["flow_step"] = "home"
            st.rerun()
            
    if st.button("Cancel"):
        log_transaction(user_id, amount, target, "CANCELLED", None, "UPI_PIN")
        st.session_state["flow_step"] = "home"
        st.rerun()

# --- Main App Logic ---
st.title("✋ PalmPay UPI")

step = st.session_state["flow_step"]

if step == "home":
    st.write(f"Welcome, **{st.session_state['user_id']}**")
    st.divider()
    
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("✋ Enroll Palm", use_container_width=True):
            st.session_state["flow_step"] = "enroll"
            st.rerun()
    with col2:
        if st.button("💸 Verify & Pay", use_container_width=True):
            st.session_state["flow_step"] = "verify"
            st.rerun()
    with col3:
        if st.button("🗄️ DB Records", use_container_width=True):
            st.session_state["flow_step"] = "db_view"
            st.rerun()

    # ── Quick Transaction Summary on Home ──
    st.divider()
    st.subheader("📊 Recent Transactions")
    txns = get_transactions(st.session_state["user_id"])
    if txns:
        import pandas as pd
        df = pd.DataFrame(txns)
        # Show only the last 5
        st.dataframe(df.head(5), use_container_width=True, hide_index=True)
        st.caption(f"Showing latest {min(5, len(txns))} of {len(txns)} total transactions")
    else:
        st.info("No transactions yet. Complete a Verify & Pay flow to see data here.")

elif step == "enroll":
    enroll_user()
elif step == "verify":
    verify_and_pay()
elif step == "confirm_payment":
    confirm_payment()
elif step == "fallback":
    fallback()
elif step == "db_view":
    import pandas as pd
    
    st.header("🗄️ MySQL Database — All Tables")
    
    if st.button("← Back Home"):
        st.session_state["flow_step"] = "home"
        st.rerun()
    
    st.divider()
    
    # Define all 8 tables with icons
    TABLE_INFO = [
        ("User",             "👤", "Registered users with UPI handles"),
        ("Bank_Account",     "🏦", "User bank accounts and balances"),
        ("Merchant",         "🏪", "Payment merchants"),
        ("Palm_Biometrics",  "🖐️", "Biometric feature vectors (Streamlit engine)"),
        ("Palm_Data",        "🔐", "Biometric data (relational FK schema)"),
        ("Transaction",      "💳", "Relational transactions with FK references"),
        ("UPI_Transactions", "📱", "Flat UPI transaction log"),
        ("Fraud_Alert",      "🚨", "Auto-generated fraud alerts"),
    ]
    
    # ── Row count summary ──
    st.subheader("📊 Table Summary")
    summary_cols = st.columns(4)
    for i, (tname, icon, desc) in enumerate(TABLE_INFO):
        rows = get_all_table_data(tname)
        with summary_cols[i % 4]:
            st.metric(f"{icon} {tname}", f"{len(rows)} rows")
    
    st.divider()
    
    # ── Show each table ──
    for tname, icon, desc in TABLE_INFO:
        with st.expander(f"{icon} {tname} — {desc}", expanded=False):
            rows = get_all_table_data(tname)
            if rows:
                df = pd.DataFrame(rows)
                # For Palm_Biometrics, truncate the feature_vector for display
                if "feature_vector" in df.columns:
                    df["feature_vector"] = df["feature_vector"].astype(str).str[:80] + "..."
                st.dataframe(df, use_container_width=True, hide_index=True)
                st.success(f"✅ {len(rows)} records")
            else:
                st.info(f"No data in {tname} yet.")
    
    st.divider()
    
    # ── Fraud Alert highlight ──
    st.subheader("🚨 Fraud Alerts")
    alerts = get_all_table_data("Fraud_Alert")
    if alerts:
        df_alerts = pd.DataFrame(alerts)
        pending = sum(1 for a in alerts if a.get("status") == "PENDING")
        resolved = sum(1 for a in alerts if a.get("status") == "Resolved")
        
        col1, col2 = st.columns(2)
        col1.metric("⏳ Pending", pending)
        col2.metric("✅ Resolved", resolved)
        
        st.dataframe(df_alerts, use_container_width=True, hide_index=True)
    else:
        st.info("No fraud alerts. Alerts auto-generate on failed biometric attempts, high-value transactions, and PIN fallbacks.")
    
    st.divider()
    st.caption("🔄 Live data from MySQL `palmpayupi` database. Refresh the page to see latest updates.")
