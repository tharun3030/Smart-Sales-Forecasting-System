import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from xgboost import XGBRegressor

from feature_engineering import FeatureEngineer


class ModelTrainer:

    def __init__(self):

        fe = FeatureEngineer()

        self.df = fe.create_sales_features()

    def prepare_data(self):

        df = self.df.copy()

        df["Type"] = df["Type"].astype("category").cat.codes

        df["IsHoliday"] = df["IsHoliday"].astype(int)

        df = df.drop(columns=["Date"])

        X = df.drop(columns=["Weekly_Sales"])

        y = df["Weekly_Sales"]

        return train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42
        )

    def evaluate(
        self,
        model,
        X_test,
        y_test
    ):

        predictions = model.predict(X_test)

        mae = mean_absolute_error(
            y_test,
            predictions
        )

        mse = mean_squared_error(
        y_test,
        predictions
        )

        rmse = mse ** 0.5

        r2 = r2_score(
            y_test,
            predictions
        )

        return mae, rmse, r2

    def train(self):

        X_train, X_test, y_train, y_test = (
            self.prepare_data()
        )

        models = {
            "Linear Regression":
                LinearRegression(),

            "Random Forest":
                RandomForestRegressor(
                    n_estimators=100,
                    random_state=42,
                    n_jobs=-1
                ),

            "XGBoost":
                XGBRegressor(
                    n_estimators=100,
                    learning_rate=0.1,
                    max_depth=6,
                    random_state=42
                )
        }

        results = {}

        best_model = None
        best_r2 = -999

        for name, model in models.items():

            print(f"\nTraining {name}...")

            model.fit(
                X_train,
                y_train
            )

            mae, rmse, r2 = self.evaluate(
                model,
                X_test,
                y_test
            )

            results[name] = {
                "MAE": mae,
                "RMSE": rmse,
                "R2": r2
            }

            print(
                f"MAE: {mae:,.2f}"
            )

            print(
                f"RMSE: {rmse:,.2f}"
            )

            print(
                f"R²: {r2:.4f}"
            )

            if r2 > best_r2:

                best_r2 = r2

                best_model = model

        joblib.dump(
            best_model,
            "models/best_model.pkl"
        )

        if hasattr(best_model, "feature_importances_"):

            feature_importance = pd.DataFrame({
                "Feature": X_train.columns,
                "Importance": best_model.feature_importances_
            })

            feature_importance = (
                feature_importance
                .sort_values(
                    by="Importance",
                    ascending=False
                )
            )

            print("\nTop 15 Important Features:\n")

            print(
                feature_importance.head(15)
            )

            feature_importance.to_csv(
                "docs/feature_importance.csv",
                index=False
            )

        print(
            "\nBest model saved!"
        )

        return results


if __name__ == "__main__":

    trainer = ModelTrainer()

    trainer.train()