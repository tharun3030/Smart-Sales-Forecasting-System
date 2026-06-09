from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

app = FastAPI(
    title="Sales Forecasting API"
)

model = joblib.load(
    "models/best_model.pkl"
)

class SalesInput(BaseModel):

    Store: int
    Dept: int
    Temperature: float
    Fuel_Price: float
    CPI: float
    Unemployment: float
    Size: int

@app.get("/")
def home():
    return {
        "message":
        "Sales Forecasting API Running"
    }

@app.get("/health")
def health():
    return {
        "status": "healthy"
    }

@app.post("/predict")
def predict(data: SalesInput):
    import joblib, pandas as pd
    model = joblib.load("models/best_model.pkl")
    input_df = pd.DataFrame([data.dict()])
    # add remaining features with defaults
    pred = model.predict(input_df)[0]
    return {"predicted_weekly_sales": round(float(pred), 2)}