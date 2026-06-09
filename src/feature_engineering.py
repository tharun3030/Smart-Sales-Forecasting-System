import pandas as pd
from data_preprocessing import DataPreprocessor


class FeatureEngineer:

    def __init__(self):
        processor = DataPreprocessor()
        self.df = processor.clean_data()

    def create_date_features(self):

        self.df["Date"] = pd.to_datetime(self.df["Date"])

        self.df["Year"] = self.df["Date"].dt.year
        self.df["Month"] = self.df["Date"].dt.month
        self.df["Week"] = self.df["Date"].dt.isocalendar().week.astype(int)
        self.df["Quarter"] = self.df["Date"].dt.quarter
        self.df["DayOfYear"] = self.df["Date"].dt.dayofyear

        return self.df

    def create_sales_features(self):

        self.df = self.create_date_features()

        self.df = self.df.sort_values(
            ["Store", "Dept", "Date"]
        )

        self.df["Lag_1"] = (
            self.df.groupby(
                ["Store", "Dept"]
            )["Weekly_Sales"]
            .shift(1)
        )

        self.df["Lag_4"] = (
            self.df.groupby(
                ["Store", "Dept"]
            )["Weekly_Sales"]
            .shift(4)
        )

        self.df["Lag_12"] = (
            self.df.groupby(
                ["Store", "Dept"]
            )["Weekly_Sales"]
            .shift(12)
        )

        self.df["Rolling_4"] = (
            self.df.groupby(
                ["Store", "Dept"]
            )["Weekly_Sales"]
            .transform(
                lambda x:
                x.shift(1)
                .rolling(4)
                .mean()
            )
        )

        self.df["Rolling_12"] = (
            self.df.groupby(
                ["Store", "Dept"]
            )["Weekly_Sales"]
            .transform(
                lambda x:
                x.shift(1)
                .rolling(12)
                .mean()
            )
        )

        self.df["Store_Avg_Sales"] = (
            self.df.groupby("Store")
            ["Weekly_Sales"]
            .transform("mean")
        )

        self.df["Dept_Avg_Sales"] = (
            self.df.groupby("Dept")
            ["Weekly_Sales"]
            .transform("mean")
        )

        self.df = self.df.dropna()

        self.df.to_csv(
            "data/processed/final_dataset.csv",
            index=False
        )

        return self.df


if __name__ == "__main__":

    fe = FeatureEngineer()

    df = fe.create_sales_features()

    print("\nFeature Engineered Shape:")
    print(df.shape)

    print("\nNew Features:")
    print(
        [
            "Year",
            "Month",
            "Week",
            "Quarter",
            "DayOfYear",
            "Lag_1",
            "Lag_4",
            "Lag_12",
            "Rolling_4",
            "Rolling_12",
            "Store_Avg_Sales",
            "Dept_Avg_Sales"
        ]
    )

    print("\nSample Data:")
    print(df.head())