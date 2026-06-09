# 📈 Smart Sales Forecasting System

A production-ready machine learning system that predicts **Walmart weekly store sales** using historical sales data, store attributes, promotional markdowns, and macroeconomic indicators.

---

## 🎯 Project Overview

This system solves a real-world retail business problem: **accurately forecasting weekly sales** across 45 Walmart stores and up to 99 departments. Accurate forecasts enable better inventory management, staffing, and promotional planning.

**Best Model:** XGBoost Regressor — R² = 0.9658, RMSE = $4,257

---

## 🗂️ Project Structure

```
Smart_Sales_Forecasting_System/
├── data/
│   ├── raw/                    # Original Walmart dataset files
│   │   ├── train.csv           # Historical weekly sales (421,570 rows)
│   │   ├── test.csv            # Test set for predictions
│   │   ├── features.csv        # Store/regional features (temperature, CPI, etc.)
│   │   └── stores.csv          # Store type and size (45 stores)
│   └── processed/
│       ├── final_dataset.csv   # Feature-engineered training data
│       └── predictions.csv     # Model output on test set
├── src/
│   ├── data_preprocessing.py   # DataPreprocessor class — loads, merges, cleans data
│   ├── feature_engineering.py  # FeatureEngineer class — creates lag/rolling features
│   ├── model_training.py       # ModelTrainer class — trains and saves best model
│   ├── evaluation.py           # Model comparison table
│   └── explainability.py       # Feature importance chart generation
├── app/
│   ├── streamlit_app.py        # Interactive web UI (Streamlit)
│   └── api.py                  # REST API (FastAPI)
├── models/
│   └── best_model.pkl          # Serialized XGBoost model (joblib)
├── scripts/
│   └── predict.py              # Batch prediction on test set
├── tests/
│   ├── test_model.py           # Model load test
│   └── test_preprocessing.py   # Data pipeline test
├── docs/
│   ├── model_comparison.csv    # MAE / RMSE / R² for all 3 models
│   ├── feature_importance.csv  # XGBoost feature importances
│   └── feature_importance.png  # Top-15 importance bar chart
├── config/
│   └── config.yaml             # Configuration parameters
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

---

## ⚙️ Setup Instructions

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/Smart_Sales_Forecasting_System.git
cd Smart_Sales_Forecasting_System
```

### 2. Create and activate a virtual environment
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Verify dataset files
Ensure the following files exist under `data/raw/`:
- `train.csv`
- `test.csv`
- `features.csv`
- `stores.csv`

---

## 🚀 Running the System

### Train the model
```bash
cd src
python model_training.py
```
This will:
- Load and merge all raw data
- Engineer lag and rolling features
- Train Linear Regression, Random Forest, and XGBoost
- Save the best model to `models/best_model.pkl`
- Export feature importance to `docs/feature_importance.csv`

### Generate predictions on test set
```bash
python scripts/predict.py
```
Output saved to `data/processed/predictions.csv`.

### Launch the Streamlit web app
```bash
streamlit run app/streamlit_app.py
```
Opens in browser at `http://localhost:8501`

### Start the FastAPI server
```bash
uvicorn app.api:app --reload
```
API available at `http://localhost:8000`  
Docs at `http://localhost:8000/docs`

### Run tests
```bash
pytest tests/ -v
```

---

## 📊 Model Results

| Model              |      MAE |     RMSE |     R²   |
|--------------------|----------|----------|----------|
| Linear Regression  | 2,224.99 | 6,774.59 | 0.9135   |
| Random Forest      | 1,540.53 | 5,189.21 | 0.9493   |
| **XGBoost**        | **1,560.89** | **4,257.39** | **0.9658** |

**XGBoost** achieves the best overall performance with the lowest RMSE and highest R².

---

## 🔍 Top Features (XGBoost Importance)

| Rank | Feature         | Importance |
|------|----------------|------------|
| 1    | Lag_1           | 61.1%      |
| 2    | Rolling_4       | 25.1%      |
| 3    | Lag_4           | 3.0%       |
| 4    | Month           | 1.4%       |
| 5    | Dept_Avg_Sales  | 0.9%       |

The most recent week's sales (`Lag_1`) is by far the strongest predictor, confirming strong temporal autocorrelation in retail sales.

---

## 🛠️ Technologies Used

| Category       | Library / Tool       |
|----------------|----------------------|
| Data           | pandas, numpy        |
| ML Models      | scikit-learn, xgboost|
| Serialization  | joblib               |
| Visualization  | matplotlib, seaborn, plotly |
| Web UI         | Streamlit            |
| REST API       | FastAPI, uvicorn     |
| Explainability | SHAP                 |
| Testing        | pytest               |

---

## 📋 Requirements

See `requirements.txt`:
```
pandas, numpy, scikit-learn, xgboost, joblib,
matplotlib, seaborn, plotly, streamlit,
fastapi, uvicorn, shap, pydantic, pytest, jupyter
```

---

## 📄 License

MIT License — free to use and adapt for academic and commercial purposes.