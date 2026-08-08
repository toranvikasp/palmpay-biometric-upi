import mysql.connector
import sys

passwords = ["", "root", "password", "12345678", "admin"]
success = False

schema = """
CREATE DATABASE IF NOT EXISTS palmpayupi;
USE palmpayupi;
CREATE TABLE IF NOT EXISTS Palm_Auth (
    id INT AUTO_INCREMENT PRIMARY KEY,
    user_id VARCHAR(100),
    encrypted_vector TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS Transactions (
    txn_id INT AUTO_INCREMENT PRIMARY KEY, 
    user_id VARCHAR(100), 
    amount DECIMAL(10,2),
    status VARCHAR(50),
    match_score FLOAT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""

for p in passwords:
    try:
        print(f"Trying password: '{p}'")
        conn = mysql.connector.connect(
            host="localhost",
            user="root",
            password=p
        )
        if conn.is_connected():
            print(f"✅ Success with password: '{p}'")
            cursor = conn.cursor()
            for statement in schema.split(';'):
                if statement.strip():
                    cursor.execute(statement)
            conn.commit()
            conn.close()
            success = True
            with open("mysql_pass.txt", "w") as f: f.write(p)
            break
    except Exception as e:
        print(f"❌ Failed: {e}")

if not success:
    print("\n⚠️ I tried the 5 most common passwords but none worked.")
    sys.exit(1)
else:
    print("\n🎉 Database Initialized Successfully!")
