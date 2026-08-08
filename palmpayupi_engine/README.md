# PalmPay UPI Engine - Biometric Identity Platform

A high-precision, geometry-based biometric authentication engine using palm recognition for secure UPI transactions.

## 📁 Project Structure
- `core/`
    - `capture.py`: Camera handling and MediaPipe hand tracking.
    - `features.py`: Scale/rotation-invariant feature extraction.
    - `db.py`: MySQL integration for storing feature vectors.
    - `matcher.py`: Cosine similarity matching and retry logic.
    - `quality.py`: Device readiness (blur/brightness detection).
- `ui/`
    - `app.py`: Streamlit-based web dashboard.
- `main.py`: CLI test runner.

## 🚀 Setup & Installation

1. **Prerequisites**:
   - Python 3.9+
   - MySQL Server running on `localhost:3306` (root user, no password by default).
   - Webcam.

2. **Installation**:
   ```bash
   cd palmpayupi_engine
   python -m venv .venv
   source .venv/bin/activate  # Mac/Linux
   pip install -r requirements.txt
   ```

3. **Database Initialization**:
   The system automatically attempts to create the `palmpayupi` database and `Palm_Data` table on the first run of `db.py`.

## 🎮 How to Run

### Option 1: Streamlit Web Demo (Recommended)
```bash
streamlit run ui/app.py
```
- **Flow**: Home -> Enroll Palm (5 samples) -> Verify & Pay -> Transaction Confirmation.

### Option 2: CLI Quick Test
```bash
python main.py
```
- Quickly tests enrollment and matching in an OpenCV window.

## 🧠 Technical Highlights
- **Geometry Matching**: Uses 21 MediaPipe landmarks.
- **Normalization**: Translation-invariant (wrist center), Scale-invariant (palm size ratio), and Rotation-invariant (vertical alignment).
- **Security**: Features are stored as JSON vectors; raw images are never saved.
- **Accuracy**: Targeting >95% accuracy under controlled lighting using quality gates.
