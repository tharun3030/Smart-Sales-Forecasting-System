# Deployment Guide — Smart Sales Forecasting System

## Overview

This guide covers deploying the Smart Sales Forecasting System in three environments:
1. **Local development** (your machine)
2. **Streamlit Cloud** (free hosting for the UI)
3. **Docker** (portable containerized deployment)

---

## 1. Local Development

### Prerequisites
- Python 3.9 or higher
- pip
- Git

### Steps

```bash
# Clone
git clone https://github.com/yourusername/Smart_Sales_Forecasting_System.git
cd Smart_Sales_Forecasting_System

# Virtual environment
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt

# Train model (generates models/best_model.pkl)
cd src && python model_training.py && cd ..

# Run Streamlit UI
streamlit run app/streamlit_app.py

# Run API (separate terminal)
uvicorn app.api:app --reload
```

---

## 2. Streamlit Cloud Deployment

Streamlit Cloud offers free hosting for public GitHub repositories.

### Steps

1. Push your project to a public GitHub repo (excluding `data/processed/final_dataset.csv` — too large).

2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.

3. Click **New app** → select your repo → set:
   - **Branch:** `main`
   - **Main file path:** `app/streamlit_app.py`

4. Add a `packages.txt` if you need system dependencies (usually not needed).

5. Click **Deploy**.

> ⚠️ Streamlit Cloud does not persist files between restarts. Pre-train your model locally, commit `models/best_model.pkl` to Git, and load it in the app.

---

## 3. Docker Deployment

### Dockerfile

Create a `Dockerfile` in the project root:

```dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Pre-train model at build time
RUN cd src && python model_training.py && cd ..

EXPOSE 8501 8000

# Default: run Streamlit
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

### Build and Run

```bash
# Build image
docker build -t sales-forecasting .

# Run Streamlit UI
docker run -p 8501:8501 sales-forecasting

# Run API instead
docker run -p 8000:8000 sales-forecasting \
  uvicorn app.api:app --host 0.0.0.0 --port 8000
```

---

## Environment Variables

| Variable       | Default         | Description                      |
|----------------|-----------------|----------------------------------|
| `MODEL_PATH`   | `models/best_model.pkl` | Path to serialized model  |
| `DATA_PATH`    | `data/raw/`     | Raw data directory               |
| `PORT`         | `8000`          | API server port                  |

Set them before running:
```bash
export MODEL_PATH=models/best_model.pkl
```

---

## File Size Notes

The `data/processed/final_dataset.csv` is ~77MB and should be added to `.gitignore`. Regenerate it by running `src/model_training.py`. The trained model `best_model.pkl` (~470KB) can safely be committed to Git.

---

## Running Tests

```bash
# From project root
pytest tests/ -v

# Expected output:
# tests/test_model.py::test_model_load PASSED
# tests/test_preprocessing.py::test_preprocessing PASSED
```

---

## Troubleshooting

| Issue | Cause | Fix |
|-------|-------|-----|
| `ModuleNotFoundError: feature_engineering` | Wrong working directory | Run `python model_training.py` from inside `src/` |
| `FileNotFoundError: data/raw/train.csv` | Missing dataset | Ensure all 4 raw CSVs are in `data/raw/` |
| Streamlit port 8501 in use | Another Streamlit running | Kill with `pkill -f streamlit` |
| `XGBRegressor` not found | xgboost not installed | `pip install xgboost` |
| Docker build fails on model training | Data not in Docker build context | Ensure `data/raw/` is present before `docker build` |