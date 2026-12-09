# PalmPay: Contactless Palm-Biometric UPI Payments

Pay by showing your palm to a camera instead of entering a UPI PIN. PalmPay is a computer-vision prototype that identifies a person by the **shape of their hand**, verifies them against their enrolled template, and completes a UPI-style payment, with a PIN fallback and basic fraud flags.

> Team project by **Ritvikesh** ([@Ritvikesh253](https://github.com/Ritvikesh253)) and **Vikas Polisetty** ([@toranvikasp](https://github.com/toranvikasp)).
> Forked from the original repository: [Ritvikesh253/PalmPay](https://github.com/Ritvikesh253/PalmPay)

---

## How it works

```
Webcam frame
   │
   ▼
Quality gate ──► reject if blurry (Laplacian variance) or too dark
   │
   ▼
MediaPipe Hands ──► 21 hand landmarks
   │
   ▼
Feature extraction ──► identity-specific vector:
   │                    finger-length ratios, phalanx (segment) ratios,
   │                    inter-finger spread angles, palm width/height, cross-finger distances
   │                    (normalised for position, scale and rotation)
   ▼
Matcher ──► Euclidean distance to the user's enrolled template (5 samples)
   │         approve if distance ≤ threshold, up to 3 attempts
   ▼
APPROVED → payment logged      REJECTED → fallback to PIN
                               borderline match → fraud alert
```

**Why hand geometry?** The features describe the anatomy of a hand (bone proportions and angles), not its pose. Two people holding their hands the same way still produce different vectors.

**Privacy:** only numeric feature vectors are stored. Raw palm images are never saved.

---

## Features

- **Enrollment:** captures 5 guided palm samples per user
- **Verification:** distance to both the mean template and the closest single sample, with retries
- **Quality checks:** rejects blurry or poorly lit frames before matching
- **Payment flow:** Home → Enroll → Verify & Pay → Confirmation, in a Streamlit web app
- **Fallback and fraud flags:** PIN fallback after failed attempts; alerts for borderline matches
- **MySQL storage:** users, palm templates, merchants, transactions and fraud alerts

## Tech stack

Python · OpenCV · MediaPipe · NumPy · Streamlit · MySQL

---

## Getting started

### Prerequisites
- Python 3.9–3.11 (MediaPipe 0.10.14 does not support newer versions)
- MySQL Server running on `localhost:3306`
- A webcam

### Install

```bash
git clone https://github.com/toranvikasp/PalmPay.git
cd PalmPay/palmpayupi_engine
python -m venv .venv
# Windows: .venv\Scripts\activate     Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

The app creates the database and tables on first run. Check the MySQL user and password in `core/db.py` before you start.

### Run

```bash
streamlit run ui/app.py     # web app (recommended)
python main.py              # quick test from the command line, in an OpenCV window
```

---

## Project structure

```
palmpayupi_engine/          ← main application
├── core/
│   ├── capture.py          camera handling and MediaPipe hand tracking
│   ├── quality.py          blur and brightness checks
│   ├── features.py         identity-specific feature extraction
│   ├── matcher.py          distance matching and retry logic
│   └── db.py               MySQL storage, transactions, fraud alerts
├── ui/app.py               Streamlit web app
└── main.py                 command-line test runner

*.py (repository root)      earlier prototype (v1, cosine-similarity matching)
schema.sql                  example database schema
```

---

## My contribution (Vikas Polisetty)

- [Fill in what you built, e.g. "Designed the MySQL schema and the transaction / fraud-alert logic in core/db.py"]
- [e.g. "Built the Streamlit payment flow in ui/app.py"]
- [e.g. "Tested the matching threshold across different users and lighting"]

## Limitations and next steps

- Hand-geometry matching is sensitive to lighting and hand pose. The threshold (0.15) was tuned by hand.
- No liveness detection yet, so a photo of a hand could in principle be used.
- Next steps: measure false-accept and false-reject rates on more users, add liveness checks, and try a learned embedding (e.g. a small CNN on palm images).

## License

MIT. See [LICENSE](LICENSE). Original copyright © 2026 Ritvikesh.
