# Aerial Image Classifier - Streamlit Deployment

Streamlit web app for classifying aerial images into four categories:
**oil/gas field**, **oil well**, **storage tank**, and **transformer station**.

---

## Quick Start

### 1. Configure

```bash
cp .env.example .env
```

Edit `.env` to match your model.  See `.env.example` for a description of
each variable.

### 2. Place your model checkpoint

Drop your trained model file into `models/`.

### 3. Build and run

```bash
docker build -t aerial-classifier .
docker run -p 8501:8501 -v "$(pwd)/models:/app/models:ro" --env-file .env aerial-classifier
```

Open **http://localhost:8501**.
