# PalmPay

PalmPay is a biometric palm-payment prototype that explores palm-based authentication and payment confirmation using Python, OpenCV, MediaPipe, NumPy, and MySQL.

## Project Overview

This project contains:
- biometric feature extraction logic
- palm matching and verification flow
- demo and testing scripts
- a simple web/demo interface for showcasing the workflow

## Features

- Palm feature extraction from hand landmarks
- Cosine similarity-based matching
- Retry-based verification flow
- Demo scripts for authentication testing
- Local database support for sample enrollment data

## Requirements

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Demo

From the project root:

```bash
python main_demo.py
```

Or for the web demo:

```bash
streamlit run web_demo.py
```

## Project Structure

- `camera_capture.py` - hand capture and landmark processing
- `feature_extractor.py` - palm feature extraction logic
- `matcher_engine.py` - verification and retry decision logic
- `main_demo.py` - console demo entry point
- `web_demo.py` - interactive web demo
- `schema.sql` - example database schema

## License

This project is for demonstration and educational purposes.
