
import pandas as pd
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parents[1]

# Dataset location
DATASET_PATH = BASE_DIR / "dataset" / "AI-Data.csv"

# Features used by our ML model
FEATURES = [
    "raisedhands",
    "VisITedResources",
    "Discussion",
    "StudentAbsenceDays"
]

# Explicit target encoding
CLASS_MAPPING = {
    "L": 0,
    "M": 1,
    "H": 2
}

# Absence encoding
ABSENCE_MAPPING = {
    "Above-7": 0,
    "Under-7": 1
}


def load_and_preprocess_data():

    print("\n===== DATA PREPROCESSING =====")

    # 1. Load dataset
    data = pd.read_csv(DATASET_PATH)

    print("Original dataset shape:", data.shape)

    # 2. Remove duplicate records
    duplicate_count = data.duplicated().sum()

    print("Duplicate records found:", duplicate_count)

    data = data.drop_duplicates().copy()

    print("Shape after removing duplicates:", data.shape)

    # 3. Check missing values
    if data.isnull().sum().sum() > 0:
        raise ValueError("Dataset contains missing values!")

    print("Missing values: None")

    # 4. Select input features
    X = data[FEATURES].copy()

    # 5. Encode absence days
    X["StudentAbsenceDays"] = (
        X["StudentAbsenceDays"].map(ABSENCE_MAPPING)
    )

    # 6. Encode target variable
    y = data["Class"].map(CLASS_MAPPING)

    # 7. Validate encoding
    if X.isnull().sum().sum() > 0:
        raise ValueError("Invalid feature values found!")

    if y.isnull().sum() > 0:
        raise ValueError("Invalid target labels found!")

    # 8. Validate numerical feature ranges
    numerical_features = [
        "raisedhands",
        "VisITedResources",
        "Discussion"
    ]

    for column in numerical_features:

        if not X[column].between(0, 100).all():
            raise ValueError(
                f"Invalid values detected in {column}"
            )

    # 9. Display processed data
    print("\nSelected Features:")
    print(X.head())

    print("\nEncoded Target:")
    print(y.head())

    print("\nClass Mapping:")
    print(CLASS_MAPPING)

    print("\nFinal Feature Shape:", X.shape)
    print("Final Target Shape:", y.shape)

    print("\nPreprocessing completed successfully!")

    return X, y


if __name__ == "__main__":

    X, y = load_and_preprocess_data()
