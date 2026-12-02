
import pandas as pd
from pathlib import Path

# Locate project root directory
BASE_DIR = Path(__file__).resolve().parents[1]

# Dataset location
DATASET_PATH = BASE_DIR / "dataset" / "AI-Data.csv"


def inspect_dataset():

    print("\n===== STUDENT PERFORMANCE DATASET =====")

    # Load dataset
    data = pd.read_csv(DATASET_PATH)

    # Dataset dimensions
    print("\n1. Dataset Shape:")
    print(data.shape)

    # First five records
    print("\n2. First Five Records:")
    print(data.head())

    # Column information
    print("\n3. Dataset Information:")
    data.info()

    # Missing values
    print("\n4. Missing Values:")
    print(data.isnull().sum())

    # Duplicate records
    print("\n5. Duplicate Records:")
    print(data.duplicated().sum())

    # Target distribution
    print("\n6. Student Performance Distribution:")
    print(data["Class"].value_counts())

    # Dataset statistics
    print("\n7. Numerical Statistics:")
    print(data.describe())


if __name__ == "__main__":
    inspect_dataset()
