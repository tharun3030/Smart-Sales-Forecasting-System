import pandas as pd

results = {
    "Model": [
        "Linear Regression",
        "Random Forest",
        "XGBoost"
    ],
    "MAE": [
        2224.99,
        1540.53,
        1560.89
    ],
    "RMSE": [
        6774.59,
        5189.21,
        4257.39
    ],
    "R2": [
        0.9135,
        0.9493,
        0.9658
    ]
}

df = pd.DataFrame(results)

print(df)

df.to_csv(
    "docs/model_comparison.csv",
    index=False
)

print(
    "\nSaved to docs/model_comparison.csv"
)