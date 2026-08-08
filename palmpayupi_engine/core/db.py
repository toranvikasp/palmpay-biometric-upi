from __future__ import annotations
import mysql.connector
from mysql.connector import Error
import json
import numpy as np
import random
from typing import Optional, List

# Database configuration
DB_CONFIG = {
    'host': 'localhost',
    'user': 'root',
    'password': 'Hakunamatata@123',
    'database': 'palmpayupi'
}

def get_connection():
    """Establish and return a database connection."""
    try:
        connection = mysql.connector.connect(**DB_CONFIG)
        if connection.is_connected():
            return connection
    except Error as e:
        print(f"Error connecting to MySQL: {e}")
    return None

def init_db():
    """
    Create all tables if they don't exist and ensure default merchant exists.
    """
    try:
        conn = get_connection()
        if conn:
            cursor = conn.cursor()

            # ── Core relational tables ──
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS User (
                    user_id INT AUTO_INCREMENT PRIMARY KEY,
                    name VARCHAR(100) NOT NULL,
                    phone VARCHAR(15) NOT NULL UNIQUE,
                    upi_handle VARCHAR(50) NOT NULL
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS Bank_Account (
                    account_id INT AUTO_INCREMENT PRIMARY KEY,
                    bank_name VARCHAR(100) NOT NULL,
                    account_number VARCHAR(30) NOT NULL UNIQUE,
                    balance DECIMAL(12,2) DEFAULT 0.00,
                    user_id INT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES User(user_id)
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS Merchant (
                    merchant_id INT AUTO_INCREMENT PRIMARY KEY,
                    merchant_name VARCHAR(100) NOT NULL,
                    location VARCHAR(100)
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS Palm_Data (
                    palm_id INT AUTO_INCREMENT PRIMARY KEY,
                    feature_vector TEXT NOT NULL,
                    version INT DEFAULT 1,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                    user_id INT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES User(user_id)
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS Transaction (
                    transaction_id INT AUTO_INCREMENT PRIMARY KEY,
                    amount DECIMAL(10,2) NOT NULL,
                    transaction_date DATETIME DEFAULT CURRENT_TIMESTAMP,
                    status VARCHAR(20) DEFAULT 'PENDING',
                    user_id INT NOT NULL,
                    account_id INT NOT NULL,
                    merchant_id INT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES User(user_id),
                    FOREIGN KEY (account_id) REFERENCES Bank_Account(account_id),
                    FOREIGN KEY (merchant_id) REFERENCES Merchant(merchant_id)
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS Fraud_Alert (
                    alert_id INT AUTO_INCREMENT PRIMARY KEY,
                    reason VARCHAR(255),
                    alert_time DATETIME DEFAULT CURRENT_TIMESTAMP,
                    status VARCHAR(20) DEFAULT 'PENDING',
                    transaction_id INT NOT NULL,
                    FOREIGN KEY (transaction_id) REFERENCES Transaction(transaction_id)
                )
            """)

            # ── Streamlit-specific tables (string user_id for simplicity) ──
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS Palm_Biometrics (
                    palm_id INT AUTO_INCREMENT PRIMARY KEY,
                    user_id VARCHAR(255) NOT NULL,
                    feature_vector JSON NOT NULL,
                    version INT DEFAULT 1,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS UPI_Transactions (
                    txn_id INT AUTO_INCREMENT PRIMARY KEY,
                    user_id VARCHAR(255) NOT NULL,
                    amount DECIMAL(10,2) NOT NULL,
                    merchant VARCHAR(255),
                    status VARCHAR(50) DEFAULT 'PENDING',
                    match_score FLOAT DEFAULT NULL,
                    method VARCHAR(20) DEFAULT 'BIOMETRIC',
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # ── Ensure a default merchant exists ──
            cursor.execute("SELECT merchant_id FROM Merchant WHERE merchant_id = 1")
            if not cursor.fetchone():
                cursor.execute(
                    "INSERT INTO Merchant (merchant_id, merchant_name, location) "
                    "VALUES (1, 'Main Store', 'Presentation Desk')"
                )

            conn.commit()
            cursor.close()
            conn.close()
            print("[DB] All 8 tables initialized successfully.")
    except Error as e:
        print(f"Error initializing DB: {e}")


# ═══════════════════════════════════════════════════════════════════════
#  USER / ACCOUNT MANAGEMENT — populates User, Bank_Account tables
# ═══════════════════════════════════════════════════════════════════════

def _ensure_relational_user(user_name: str) -> int | None:
    """
    Ensures a row exists in the `User` and `Bank_Account` tables for the
    given user_name. Returns the integer user_id (PK) or None on failure.
    This bridges the Streamlit string user_id to the relational FK schema.
    """
    conn = get_connection()
    if not conn:
        return None
    try:
        cursor = conn.cursor()

        # Check if user already exists
        cursor.execute("SELECT user_id FROM User WHERE name = %s", (user_name,))
        row = cursor.fetchone()
        if row:
            return row[0]

        # Create new User
        phone = f"999-{random.randint(1000, 9999)}"
        upi_handle = f"{user_name}@palmpay"
        cursor.execute(
            "INSERT INTO User (name, phone, upi_handle) VALUES (%s, %s, %s)",
            (user_name, phone, upi_handle)
        )
        uid = cursor.lastrowid

        # Create Bank Account for the user
        cursor.execute(
            "INSERT INTO Bank_Account (bank_name, account_number, balance, user_id) "
            "VALUES (%s, %s, %s, %s)",
            ("PalmBank", f"ACT-{uid}", 10000.00, uid)
        )

        conn.commit()
        print(f"[DB] Created User (id={uid}) + Bank_Account for '{user_name}'")
        return uid
    except Error as e:
        print(f"[DB] Error ensuring relational user: {e}")
        return None
    finally:
        conn.close()


def _get_user_account(uid: int) -> int | None:
    """Returns the first account_id for a given user_id."""
    conn = get_connection()
    if not conn:
        return None
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT account_id FROM Bank_Account WHERE user_id = %s LIMIT 1", (uid,))
        row = cursor.fetchone()
        return row[0] if row else None
    except Error as e:
        print(f"[DB] Error getting account: {e}")
        return None
    finally:
        conn.close()


def _get_or_create_merchant(merchant_name: str) -> int:
    """Returns merchant_id for the given name, creating one if needed."""
    conn = get_connection()
    if not conn:
        return 1  # fallback to default
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT merchant_id FROM Merchant WHERE merchant_name = %s", (merchant_name,))
        row = cursor.fetchone()
        if row:
            return row[0]

        # Create new merchant
        cursor.execute(
            "INSERT INTO Merchant (merchant_name, location) VALUES (%s, %s)",
            (merchant_name, "Online")
        )
        conn.commit()
        mid = cursor.lastrowid
        print(f"[DB] Created Merchant '{merchant_name}' (id={mid})")
        return mid
    except Error as e:
        print(f"[DB] Error with merchant: {e}")
        return 1
    finally:
        conn.close()


# ═══════════════════════════════════════════════════════════════════════
#  BIOMETRIC STORAGE — populates Palm_Biometrics + Palm_Data tables
# ═══════════════════════════════════════════════════════════════════════

def store_sample(user_id: str, vector: np.ndarray) -> bool:
    """
    Stores a biometric vector in BOTH tables:
      • Palm_Biometrics (JSON, string user_id — used by Streamlit matcher)
      • Palm_Data (TEXT, integer FK — relational schema)
    """
    if vector is None:
        return False

    # ── 1. Palm_Biometrics (Streamlit engine) ──
    conn = get_connection()
    if not conn:
        return False
    try:
        cursor = conn.cursor()
        vector_json = json.dumps(vector.tolist())
        cursor.execute(
            "INSERT INTO Palm_Biometrics (user_id, feature_vector) VALUES (%s, %s)",
            (user_id, vector_json)
        )
        conn.commit()
        print(f"[DB] Palm_Biometrics: stored sample for '{user_id}'")
    except Error as e:
        print(f"[DB] Error storing in Palm_Biometrics: {e}")
        return False
    finally:
        conn.close()

    # ── 2. Palm_Data (relational FK schema) ──
    uid = _ensure_relational_user(user_id)
    if uid:
        conn = get_connection()
        if conn:
            try:
                cursor = conn.cursor()
                vector_str = json.dumps(vector.tolist())
                cursor.execute(
                    "INSERT INTO Palm_Data (feature_vector, user_id) VALUES (%s, %s)",
                    (vector_str, uid)
                )
                conn.commit()
                print(f"[DB] Palm_Data: stored sample for user_id={uid}")
            except Error as e:
                print(f"[DB] Error storing in Palm_Data: {e}")
            finally:
                conn.close()

    return True


def get_samples(user_id: str) -> list[np.ndarray]:
    """Retrieves stored samples for a user from Palm_Biometrics."""
    conn = get_connection()
    samples = []
    if not conn:
        return samples

    try:
        cursor = conn.cursor()
        query = "SELECT feature_vector FROM Palm_Biometrics WHERE user_id = %s"
        cursor.execute(query, (user_id,))

        records = cursor.fetchall()
        for row in records:
            vector_list = json.loads(row[0])
            samples.append(np.array(vector_list))
    except Error as e:
        print(f"Error retrieving samples: {e}")
    finally:
        if conn:
            conn.close()

    return samples


def is_enrolled(user_id: str, min_samples: int = 5) -> bool:
    """Checks if a user has at least min_samples enrolled."""
    samples = get_samples(user_id)
    return len(samples) >= min_samples


# ═══════════════════════════════════════════════════════════════════════
#  TRANSACTION LOGGING — populates UPI_Transactions + Transaction +
#                         Fraud_Alert (on suspicious activity)
# ═══════════════════════════════════════════════════════════════════════

def log_transaction(user_id: str, amount: float, merchant: str,
                    status: str, match_score: float = None,
                    method: str = "BIOMETRIC") -> bool:
    """
    Logs a UPI transaction across ALL relevant tables:
      1. UPI_Transactions  — simple flat log (string user_id)
      2. Transaction        — relational FK log (integer user_id → User, Bank_Account, Merchant)
      3. Fraud_Alert        — auto-generated when transaction is suspicious
    """
    success = True

    # ── 1. UPI_Transactions (flat, always works) ──
    conn = get_connection()
    if not conn:
        print(f"[DB] ERROR: No MySQL connection for {user_id}")
        return False
    try:
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO UPI_Transactions (user_id, amount, merchant, status, match_score, method) "
            "VALUES (%s, %s, %s, %s, %s, %s)",
            (user_id, amount, merchant, status, match_score, method)
        )
        conn.commit()
        print(f"[DB] UPI_Transactions: {status} ₹{amount} for '{user_id}' via {method}")
    except Error as e:
        print(f"[DB] Error in UPI_Transactions: {e}")
        success = False
    finally:
        conn.close()

    # ── 2. Transaction (relational FK schema) ──
    uid = _ensure_relational_user(user_id)
    acc_id = _get_user_account(uid) if uid else None
    merch_id = _get_or_create_merchant(merchant)
    txn_id = None

    if uid and acc_id:
        conn = get_connection()
        if conn:
            try:
                cursor = conn.cursor()
                cursor.execute(
                    "INSERT INTO Transaction (amount, status, user_id, account_id, merchant_id) "
                    "VALUES (%s, %s, %s, %s, %s)",
                    (amount, status, uid, acc_id, merch_id)
                )
                conn.commit()
                txn_id = cursor.lastrowid
                print(f"[DB] Transaction: id={txn_id}, user_id={uid}, status={status}")

                # ── Update balance on completed transactions ──
                if status == "COMPLETED":
                    cursor.execute(
                        "UPDATE Bank_Account SET balance = balance - %s WHERE account_id = %s",
                        (amount, acc_id)
                    )
                    conn.commit()
                    print(f"[DB] Bank_Account: deducted ₹{amount} from account_id={acc_id}")

            except Error as e:
                print(f"[DB] Error in Transaction table: {e}")
                success = False
            finally:
                conn.close()
    else:
        print(f"[DB] WARNING: Could not create relational Transaction (uid={uid}, acc_id={acc_id})")

    # ── 3. Fraud_Alert — auto-detect suspicious activity ──
    if txn_id:
        fraud_reason = _detect_fraud(status, amount, match_score, method)
        if fraud_reason:
            _create_fraud_alert(txn_id, fraud_reason)

    return success


def _detect_fraud(status: str, amount: float, match_score: float, method: str) -> str | None:
    """
    Returns a fraud reason string if the transaction looks suspicious, else None.
    Rules:
      • FAILED/REJECTED biometric attempts → possible impersonation
      • High amount (≥ 5000) → flag for review
      • Multiple fallbacks to PIN → biometric bypass attempt
      • Very low match score on approved tx → borderline match
    """
    if status in ("FAILED", "REJECTED") and method == "BIOMETRIC":
        return f"Biometric verification {status.lower()} — possible unauthorized access attempt"

    if status == "COMPLETED" and amount >= 5000:
        return f"High-value transaction: ₹{amount} flagged for review"

    if status == "COMPLETED" and match_score is not None and match_score > 0.14:
        return f"Borderline biometric match (distance={match_score:.4f}) — near threshold"

    if status == "COMPLETED" and method == "UPI_PIN":
        return "Transaction completed via PIN fallback after biometric failure"

    return None


def _create_fraud_alert(transaction_id: int, reason: str) -> bool:
    """Inserts a row into the Fraud_Alert table."""
    conn = get_connection()
    if not conn:
        return False
    try:
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO Fraud_Alert (reason, status, transaction_id) VALUES (%s, %s, %s)",
            (reason, "PENDING", transaction_id)
        )
        conn.commit()
        print(f"[DB] Fraud_Alert: CREATED — {reason} (txn_id={transaction_id})")
        return True
    except Error as e:
        print(f"[DB] Error creating Fraud_Alert: {e}")
        return False
    finally:
        conn.close()


# ═══════════════════════════════════════════════════════════════════════
#  QUERY HELPERS — used by the Streamlit DB Records page
# ═══════════════════════════════════════════════════════════════════════

def get_transactions(user_id: str = None) -> list[dict]:
    """
    Retrieves transactions from UPI_Transactions.
    If user_id is provided, filters by that user; otherwise returns all.
    """
    conn = get_connection()
    if not conn:
        return []

    try:
        cursor = conn.cursor(dictionary=True)
        if user_id:
            query = "SELECT * FROM UPI_Transactions WHERE user_id = %s ORDER BY created_at DESC"
            cursor.execute(query, (user_id,))
        else:
            query = "SELECT * FROM UPI_Transactions ORDER BY created_at DESC"
            cursor.execute(query)

        return cursor.fetchall()
    except Error as e:
        print(f"[DB] Error retrieving transactions: {e}")
        return []
    finally:
        if conn:
            conn.close()


def get_all_table_data(table_name: str) -> list[dict]:
    """
    Generic helper to fetch all rows from any table.
    Used by the DB Records view in the Streamlit app.
    """
    # Whitelist of allowed table names to prevent SQL injection
    ALLOWED_TABLES = {
        "User", "Bank_Account", "Merchant", "Palm_Data",
        "Palm_Biometrics", "Transaction", "UPI_Transactions", "Fraud_Alert"
    }
    if table_name not in ALLOWED_TABLES:
        print(f"[DB] Rejected query for unknown table: {table_name}")
        return []

    conn = get_connection()
    if not conn:
        return []
    try:
        cursor = conn.cursor(dictionary=True)
        cursor.execute(f"SELECT * FROM `{table_name}` ORDER BY 1 DESC LIMIT 50")
        return cursor.fetchall()
    except Error as e:
        print(f"[DB] Error reading {table_name}: {e}")
        return []
    finally:
        conn.close()


# Initialize the db on import
init_db()
