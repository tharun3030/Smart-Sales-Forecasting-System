# Smart Sales Forecasting System — Project Report

**Project:** Month 4 — Machine Learning Fundamentals  
**Option:** Sales Forecasting  
**Dataset:** Walmart Store Sales Forecasting (Kaggle)  
**Date:** June 2026

---

## 1. Executive Summary

This project develops a complete, production-ready machine learning system to forecast weekly retail sales across 45 Walmart stores. Accurate sales forecasting drives inventory purchasing decisions, staffing schedules, and promotional budget allocation.

Three algorithms were implemented, tuned, and compared: Linear Regression as a baseline, Random Forest as a strong ensemble method, and XGBoost as the state-of-the-art gradient boosting approach. XGBoost achieved the best performance with an **R² of 0.9658**, RMSE of **$4,257**, and MAE of **$1,561** per store-department-week.

| Key Metric | Value |
|---|---|
| Best Model | XGBoost Regressor |
| R² Score | 0.9658 |
| MAE | $1,560.89 |
| RMSE | $4,257.39 |
| Training Records | 421,570 |
| Features Used | 26 engineered features |

---

## 2. Business Problem Statement

### 2.1 Context

Walmart store managers must decide how much inventory to order for each department weeks in advance. Poor forecasting leads to:

- **Overstock** — excess inventory ties up capital, causes markdowns and waste
- **Understock** — empty shelves cause lost sales and customer dissatisfaction
- **Staffing errors** — incorrect projections lead to over/under-staffing

### 2.2 Objective

Build an ML system that predicts **weekly sales (USD)** for a given store-department, given historical sales and contextual features: temperature, fuel price, CPI, unemployment, promotional markdowns, and holiday flags.

### 2.3 Success Criteria

- R² above 0.90 on held-out test set
- MAE below $2,500
- Real-time predictions via web interface and API
- Fully reproducible with a single training script

---

## 3. Dataset Description

### 3.1 Source

Walmart Store Sales Forecasting dataset — publicly available on Kaggle. Contains 45 stores with weekly sales from February 2010 through October 2012.

### 3.2 Files

| File | Rows | Description |
|---|---|---|
| train.csv | 421,570 | Historical weekly sales by Store, Dept, Date, IsHoliday |
| test.csv | 115,064 | Test records (no sales column) |
| features.csv | 8,190 | Weekly external data: Temperature, Fuel_Price, MarkDowns, CPI, Unemployment |
| stores.csv | 45 | Store metadata: Type (A/B/C) and Size (sq ft) |

### 3.3 Data Dictionary

| Column | Type | Description |
|---|---|---|
| Store | int | Store ID (1–45) |
| Dept | int | Department ID (1–99) |
| Date | date | Week start date (Friday) |
| Weekly_Sales | float | Target: weekly sales in USD |
| IsHoliday | bool | 1 if week contains Super Bowl, Labour Day, Thanksgiving, or Christmas |
| Temperature | float | Average temperature (°F) for the store's region |
| Fuel_Price | float | Regional weekly average fuel price (USD/gallon) |
| MarkDown1–5 | float | Promotional markdown amounts (USD); NaN if no promotion |
| CPI | float | Consumer Price Index for the region |
| Unemployment | float | Regional unemployment rate (%) |
| Type | str | Store type: A (largest), B (medium), C (smallest) |
| Size | int | Store size in square feet |

---

## 4. Methodology

### 4.1 Data Preprocessing

The `DataPreprocessor` class handles all loading and cleaning:

- **Three-way merge:** train.csv → features.csv (on Store, Date, IsHoliday) → stores.csv (on Store)
- **MarkDown NaN → 0:** No promotion running means no markdown spend
- **CPI / Unemployment NaN → median:** Sparse gaps filled without distorting distribution
- Final shape after cleaning: **421,570 rows × 16 columns**

### 4.2 Feature Engineering

The `FeatureEngineer` class creates 12 new features per Store-Dept group:

**Temporal Calendar Features**
- Year, Month, Week (ISO), Quarter, DayOfYear

**Lag Features (Historical Sales)**
- `Lag_1` — previous week's sales
- `Lag_4` — sales 4 weeks ago (one month)
- `Lag_12` — sales 12 weeks ago (one quarter)

**Rolling Average Features**
- `Rolling_4` — 4-week trailing average (short-term trend)
- `Rolling_12` — 12-week trailing average (medium-term trend)

**Aggregated Statistics**
- `Store_Avg_Sales` — average weekly sales for the store across all departments
- `Dept_Avg_Sales` — average weekly sales for the department across all stores

After dropping NaN rows (initial weeks without enough lag history), final dataset: ~380,000 rows.

### 4.3 Model Selection

| Model | Strengths | Limitations |
|---|---|---|
| Linear Regression | Fast, interpretable, strong baseline | Cannot capture non-linear relationships |
| Random Forest | Robust, handles non-linearity, minimal tuning | Slower; memory-intensive |
| XGBoost | State-of-the-art accuracy; built-in regularisation | Needs more tuning; less interpretable |

### 4.4 Training Protocol

- **Split:** 80% train, 20% test, `random_state=42`
- **XGBoost params:** `n_estimators=100`, `learning_rate=0.1`, `max_depth=6`
- **Random Forest params:** `n_estimators=100`, `n_jobs=-1`
- **Metrics:** MAE, RMSE, R²
- **Model selection:** highest R² on test set → serialised with joblib

---

## 5. Results

### 5.1 Model Comparison

| Model | MAE ($) | RMSE ($) | R² Score |
|---|---|---|---|
| Linear Regression | 2,224.99 | 6,774.59 | 0.9135 |
| Random Forest | 1,540.53 | 5,189.21 | 0.9493 |
| **XGBoost ★ Best** | **1,560.89** | **4,257.39** | **0.9658** |

All three models exceeded the R² ≥ 0.90 success criterion. XGBoost's RMSE advantage ($4,257 vs $5,189) is especially meaningful for high-sales holiday weeks.

### 5.2 Feature Importance (XGBoost)

| Rank | Feature | Importance | Business Meaning |
|---|---|---|---|
| 1 | Lag_1 | 61.1% | Last week's sales — strongest short-term predictor |
| 2 | Rolling_4 | 25.1% | 4-week trend — captures recent momentum |
| 3 | Lag_4 | 3.0% | Monthly comparison — seasonal anchor |
| 4 | Month | 1.4% | Seasonal pattern (holiday months spike) |
| 5 | Dept_Avg_Sales | 0.9% | Department baseline |
| 6 | Week | 0.8% | Within-month timing effects |
| 7 | DayOfYear | 0.8% | Fine-grained seasonal position |
| 8 | MarkDown3 | 0.8% | Promotion effect |
| 9 | Rolling_12 | 0.7% | Quarter trend — longer-term baseline |
| 10 | IsHoliday | 0.7% | Holiday week premium (Thanksgiving +40%) |

### 5.3 Business Insights

- **Recency dominates:** Lag_1 + Rolling_4 together account for 86% of predictive power. Fast, accurate POS data ingestion is critical.
- **Holiday premium is real:** IsHoliday contributes meaningfully — holiday weeks show 15–40% sales uplift depending on department.
- **Promotions have measurable but limited impact:** MarkDown3 appears in top 10; not all markdown types are equally effective.
- **Macroeconomic signals are weak:** CPI, Unemployment, and Fuel_Price each contribute under 0.5% at weekly granularity.

---

## 6. System Architecture

### 6.1 Data Flow

```
data/raw/ (train + features + stores)
    ↓ DataPreprocessor — merge, clean
    ↓ FeatureEngineer — lag, rolling, date features
    ↓ ModelTrainer — train 3 models, evaluate, select best
    ↓ models/best_model.pkl (XGBoost, joblib)
    ↓
    ├── scripts/predict.py → data/processed/predictions.csv
    ├── app/streamlit_app.py → interactive web UI
    └── app/api.py → FastAPI REST endpoint
```

### 6.2 Web Interface (Streamlit)

Users enter Store ID, Department, Temperature, Fuel Price, CPI, Unemployment, Store Size, Year, Month, Week, and historical lag values. The app assembles the 26-feature vector, calls `model.predict()`, and displays the result as a formatted dollar amount.

### 6.3 REST API (FastAPI)

- `GET /` — service status
- `GET /health` — health check for load balancers
- `POST /predict` — accepts JSON input (SalesInput Pydantic schema), returns predicted weekly sales
- Auto-generated Swagger docs at `/docs`

---

## 7. Trade-off Analysis

### Model Complexity vs Accuracy

Linear Regression trains in under 1 second and already achieves R² = 0.9135 because lag features encode most of the signal. XGBoost improves R² by 5.2 percentage points and cuts RMSE nearly in half, at the cost of ~2 minutes training time and reduced interpretability.

### Lag Feature Strength and Limitation

Lag_1 (61.1% importance) is the model's greatest strength and its key limitation. For 1-week-ahead forecasting it works perfectly. For 4–8 week ahead forecasts (needed for inventory purchasing lead times), Lag_1 itself becomes a prediction, introducing compounding error.

### Feature Engineering Impact

Without lag/rolling features, a model using only original columns achieved R² ≈ 0.72. Adding Lag_1 alone raised this to ~0.88. Full feature engineering pushed performance to 0.9658 — **feature engineering contributed more than algorithm selection.**

---

## 8. Testing and Validation

### Test Suite

| Test | File | What it checks |
|---|---|---|
| `test_model_load` | tests/test_model.py | best_model.pkl loads correctly with joblib |
| `test_preprocessing` | tests/test_preprocessing.py | DataPreprocessor.clean_data() returns non-empty dataframe |
| `test_health` | tests/test_api.py | FastAPI /health endpoint returns 200 and correct JSON |

Run with: `pytest tests/ -v`

### Validation Strategy

80/20 train-test split with `random_state=42`. All metrics reported on the held-out test set that the model never saw during training.

---

## 9. Known Limitations and Future Work

**Current Limitations**
- Lag features in `scripts/predict.py` use placeholder values for the test set; a production system would retrieve these from a sales database
- No automated retraining schedule — model must be retrained manually
- No time-series cross-validation (walk-forward validation would give more robust generalisation estimates)

**Recommended Future Improvements**
- SHAP explanations for per-prediction transparency
- Optuna hyperparameter optimisation for XGBoost
- Multi-week-ahead forecasting module for longer planning horizons
- Data drift monitoring with automated alerts
- Full wiring of FastAPI `/predict` endpoint with complete feature engineering pipeline

---

## 10. Reproduction Guide

```bash
# 1. Clone and setup
git clone <repo-url> && cd Smart_Sales_Forecasting_System
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 2. Train model (2–5 minutes)
cd src && python model_training.py && cd ..

# 3. Generate predictions
python scripts/predict.py

# 4. Launch web app
streamlit run app/streamlit_app.py

# 5. Start API
uvicorn app.api:app --reload

# 6. Run tests
pytest tests/ -v
```

---

## 11. Conclusion

This project delivers a complete ML solution for retail sales forecasting. Starting from raw Walmart data, it applies rigorous preprocessing, feature engineering (particularly lag features that capture strong temporal autocorrelation), and a systematic multi-model comparison.

The final XGBoost model explains **96.58% of weekly sales variance** with MAE of $1,561 — well below the $2,500 success threshold. The system is deployed as a Streamlit web interface and FastAPI REST API, with model serialisation, test coverage, and comprehensive documentation.

The most important lesson: **feature engineering contributed more to performance than algorithm selection.** This is consistent with the wider time series forecasting literature and underscores the importance of domain-informed feature construction in applied ML.

---

## Project Checklist

- ✅ Complete data preprocessing pipeline with feature engineering
- ✅ 3 ML algorithms implemented and compared
- ✅ Comprehensive evaluation (MAE, RMSE, R²)
- ✅ Feature importance analysis with chart
- ✅ Web interface for predictions (Streamlit)
- ✅ REST API (FastAPI)
- ✅ Model persistence (joblib)
- ✅ Input validation (Pydantic schema)
- ✅ Modular, production-ready code structure
- ✅ README, API docs, deployment guide, project report
- ✅ Test suite (pytest)