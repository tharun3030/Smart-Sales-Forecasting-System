import pandas as pd


class DataPreprocessor:

    def __init__(self):
        self.train_path = "data/raw/train.csv"
        self.features_path = "data/raw/features.csv"
        self.stores_path = "data/raw/stores.csv"

    def load_data(self):
        train = pd.read_csv(self.train_path)
        features = pd.read_csv(self.features_path)
        stores = pd.read_csv(self.stores_path)

        return train, features, stores

    def merge_data(self):
        train, features, stores = self.load_data()

        df = pd.merge(
            train,
            features,
            on=["Store", "Date", "IsHoliday"],
            how="left"
        )

        df = pd.merge(
            df,
            stores,
            on="Store",
            how="left"
        )

        return df

    def clean_data(self):
        df = self.merge_data()

        markdown_cols = [
            "MarkDown1",
            "MarkDown2",
            "MarkDown3",
            "MarkDown4",
            "MarkDown5"
        ]

        for col in markdown_cols:
            df[col] = df[col].fillna(0)

        df["CPI"] = df["CPI"].fillna(df["CPI"].median())
        df["Unemployment"] = df["Unemployment"].fillna(
            df["Unemployment"].median()
        )

        return df


if __name__ == "__main__":

    processor = DataPreprocessor()

    df = processor.clean_data()

    print("\nDataset Shape:")
    print(df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nFirst 5 Rows:")
    print(df.head())