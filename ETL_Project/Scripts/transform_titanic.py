import os
import pandas as pd

from extract_titanic import extract_data


def transform_data(raw_path):
    # Base directories
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    staged_dir = os.path.join(base_dir, "data", "staged")
    os.makedirs(staged_dir, exist_ok=True)

    # Read raw data
    df = pd.read_csv(raw_path)


    numeric_cols = ["survived","age", "fare", "sibsp", "parch", "pclass"]

    for col in numeric_cols:
        df[col] = df[col].fillna(df[col].median())

    categorical_cols = ["embarked", "deck", "embark_town"]

    for col in categorical_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

    # -------------------------------------------------
    # 2. Feature Engineering
    # -------------------------------------------------

    # Family size feature
    df["family_size"] = df["sibsp"] + df["parch"] + 1

    # Fare per person
    df["fare_per_person"] = df["fare"] / df["family_size"]

    # Age group
    df["is_child"] = (df["age"] < 18).astype(int)

    # -------------------------------------------------
    # 3. Drop Unnecessary Columns
    # -------------------------------------------------

    df.drop(columns=["deck"], inplace=True, errors="ignore")

    # -------------------------------------------------
    # 4. Save Transformed Data
    # -------------------------------------------------

    staged_path = os.path.join(staged_dir, "titanic_transformed.csv")
    df.to_csv(staged_path, index=False)

    print(f"Titanic data transformed and saved at: {staged_path}")
    return staged_path


if __name__ == "__main__":
    raw_path = extract_data()
    transform_data(raw_path)
