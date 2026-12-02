
from sklearn.model_selection import train_test_split

from preprocessing import load_and_preprocess_data


def split_dataset():
    # Load preprocessed features and target
    X, y = load_and_preprocess_data()

    # Split dataset into 70% training and 30% testing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=42,
        stratify=y
    )

    print("\n===== TRAIN-TEST SPLIT =====")

    print("Original dataset:", X.shape)
    print("Training features:", X_train.shape)
    print("Testing features:", X_test.shape)

    print("\nTraining target:", y_train.shape)
    print("Testing target:", y_test.shape)

    print("\nTraining class distribution:")
    print(y_train.value_counts().sort_index())

    print("\nTesting class distribution:")
    print(y_test.value_counts().sort_index())

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    split_dataset()
