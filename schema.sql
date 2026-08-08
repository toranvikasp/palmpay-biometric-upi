CREATE DATABASE IF NOT EXISTS palmpayupi;
USE palmpayupi;

-- ── User & Account Tables (used by Flask web_demo.py) ──
CREATE TABLE IF NOT EXISTS User (
    user_id INT AUTO_INCREMENT PRIMARY KEY,
    name VARCHAR(100) NOT NULL,
    phone VARCHAR(15) NOT NULL UNIQUE,
    upi_handle VARCHAR(50) NOT NULL
);

CREATE TABLE IF NOT EXISTS Bank_Account (
    account_id INT AUTO_INCREMENT PRIMARY KEY,
    bank_name VARCHAR(100),
    account_number VARCHAR(50),
    balance DECIMAL(10,2) DEFAULT 0.00,
    user_id INT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES User(user_id)
);

CREATE TABLE IF NOT EXISTS Merchant (
    merchant_id INT AUTO_INCREMENT PRIMARY KEY,
    merchant_name VARCHAR(100),
    location VARCHAR(200)
);

-- ── Palm Data (used by Flask web_demo.py / db_connector.py) ──
CREATE TABLE IF NOT EXISTS Palm_Data (
    palm_id INT AUTO_INCREMENT PRIMARY KEY,
    feature_vector TEXT NOT NULL,
    version INT DEFAULT 1,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    user_id INT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES User(user_id)
);

-- ── Transactions (used by Flask web_demo.py / db_connector.py) ──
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
);

-- ── Palm Biometrics (used by Streamlit palmpayupi_engine/core/db.py) ──
CREATE TABLE IF NOT EXISTS Palm_Biometrics (
    palm_id INT AUTO_INCREMENT PRIMARY KEY,
    user_id VARCHAR(255) NOT NULL,
    feature_vector JSON NOT NULL,
    version INT DEFAULT 1,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);

-- ── UPI Transactions (used by Streamlit palmpayupi_engine/core/db.py) ──
CREATE TABLE IF NOT EXISTS UPI_Transactions (
    txn_id INT AUTO_INCREMENT PRIMARY KEY,
    user_id VARCHAR(255) NOT NULL,
    amount DECIMAL(10,2) NOT NULL,
    merchant VARCHAR(255),
    status VARCHAR(50) DEFAULT 'PENDING',
    match_score FLOAT DEFAULT NULL,
    method VARCHAR(20) DEFAULT 'BIOMETRIC',
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);

-- ── Fraud Alerts ──
CREATE TABLE IF NOT EXISTS Fraud_Alert (
    alert_id INT AUTO_INCREMENT PRIMARY KEY,
    alert_type VARCHAR(50),
    description TEXT,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    user_id INT,
    FOREIGN KEY (user_id) REFERENCES User(user_id)
);
