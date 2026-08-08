import mysql.connector
from cryptography.fernet import Fernet
import os
import json
import numpy as np
from logger import logger
from config import cfg

class DBConnector:
    def __init__(self):
        self.key_path = cfg.get("security.key_path")
        self.cipher = self._load_cipher()
        # ⚠️ UPDATE YOUR PASSWORD HERE ⚠️
        self.config = {
            "host": "localhost",
            "user": "root",
            "password": "Hakunamatata@123", 
            "database": "palmpayupi"
        }

    def _load_cipher(self):
        if not os.path.exists(self.key_path):
            key = Fernet.generate_key()
            with open(self.key_path, 'wb') as f: f.write(key)
        else:
            with open(self.key_path, 'rb') as f: key = f.read()
        return Fernet(key)

    def _get_connection(self):
        try:
            return mysql.connector.connect(**self.config)
        except Exception as e:
            logger.error(f"MySQL Connection failed: {e}")
            return None

    def init_db(self):
        """Ensures a default merchant and account exists so transactions don't fail."""
        conn = self._get_connection()
        if not conn: return
        try:
            cursor = conn.cursor()
            # Create a default merchant if none exists
            cursor.execute("INSERT IGNORE INTO Merchant (merchant_id, merchant_name, location) VALUES (1, 'Main Store', 'Presentation Desk')")
            conn.commit()
        except Exception as e:
            logger.error(f"Init helper failed: {e}")
        finally:
            conn.close()

    def _ensure_user_exists(self, user_name):
        """Creates a dummy user/account if needed to satisfy foreign keys."""
        conn = self._get_connection()
        if not conn: return None
        try:
            cursor = conn.cursor()
            # Try to find user
            cursor.execute("SELECT user_id FROM User WHERE name = %s", (user_name,))
            res = cursor.fetchone()
            if res: return res[0]
            
            # Create User
            cursor.execute("INSERT INTO User (name, phone, upi_handle) VALUES (%s, %s, %s)", 
                          (user_name, f"999-{np.random.randint(1000,9999)}", f"{user_name}@palmpay"))
            u_id = cursor.lastrowid
            
            # Create Bank Account
            cursor.execute("INSERT INTO Bank_Account (bank_name, account_number, balance, user_id) VALUES (%s, %s, %s, %s)",
                          ("PalmBank", f"ACT-{u_id}", 1000.00, u_id))
            conn.commit()
            return u_id
        except Exception as e:
            logger.error(f"User creation failed: {e}")
            return None
        finally:
            conn.close()

    def store_vector(self, user_name, vector_str):
        u_id = self._ensure_user_exists(user_name)
        if not u_id: return False
        
        encrypted = self.cipher.encrypt(vector_str.encode()).decode()
        conn = self._get_connection()
        if not conn: return False
        try:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO Palm_Data (user_id, feature_vector) VALUES (%s, %s)", 
                (u_id, encrypted)
            )
            conn.commit()
            return True
        except Exception as e:
            logger.error(f"MySQL store error: {e}")
            return False
        finally:
            conn.close()

    def get_vectors(self, user_name):
        conn = self._get_connection()
        if not conn: return []
        try:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT p.feature_vector 
                FROM Palm_Data p 
                JOIN User u ON p.user_id = u.user_id 
                WHERE u.name = %s
            """, (user_name,))
            rows = cursor.fetchall()
            vectors = []
            for (enc,) in rows:
                decrypted = self.cipher.decrypt(enc.encode()).decode()
                vectors.append(decrypted)
            return vectors
        except Exception as e:
            logger.error(f"MySQL retrieval error: {e}")
            return []
        finally:
            conn.close()
                
    def log_transaction(self, user_name, amount, status, match_score):
        u_id = self._ensure_user_exists(user_name)
        if not u_id: return False
        
        conn = self._get_connection()
        if not conn: return False
        try:
            cursor = conn.cursor()
            # Get the user's account
            cursor.execute("SELECT account_id FROM Bank_Account WHERE user_id = %s", (u_id,))
            acc_id = cursor.fetchone()[0]
            
            cursor.execute("""
                INSERT INTO Transaction (amount, status, user_id, account_id, merchant_id) 
                VALUES (%s, %s, %s, %s, %s)
            """, (amount, status, u_id, acc_id, 1))
            conn.commit()
            return True
        except Exception as e:
            logger.error(f"MySQL Transaction Log error: {e}")
            return False
        finally:
            conn.close()
