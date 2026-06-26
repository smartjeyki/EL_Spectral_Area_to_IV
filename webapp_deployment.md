# Web Application Deployment Guide

## Overview

The Streamlit web application (`PerovskitePredictor_v2.py`) allows any researcher to upload a raw EL spectrum file and immediately receive Physics-6 and Random Forest IV parameter predictions without installing MATLAB or running the full pipeline.

---

## Run Locally (Recommended for Testing)

### Prerequisites
```bash
pip install -r requirements.txt
```

### Launch
```bash
cd python/webapp
streamlit run PerovskitePredictor_v2.py
```

Open your browser at `http://localhost:8501`.

---


### Using a Python virtual environment on a Linux server

```bash
# Create environment
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Run with nohup for persistent background operation
nohup streamlit run python/webapp/PerovskitePredictor_v2.py \
    --server.port 8501 \
    --server.address 0.0.0.0 \
    > streamlit.log 2>&1 &
```

---