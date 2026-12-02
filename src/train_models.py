
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Perceptron, LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import joblib
from pathlib import Path

from split_data import split_dataset


def train_models():

    # Step 1: Get training and testing data
    X_train, X_test, y_train, y_test = split_dataset()

    # Step 2: Define five ML algorithms
    models = {
        "Decision Tree": DecisionTreeClassifier(
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ),

        "Perceptron": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Perceptron(random_state=42))
        ]),

        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000))
        ]),

        "MLP Neural Network": Pipeline([
            ("scaler", StandardScaler()),
            ("model", MLPClassifier(
                 hidden_layer_sizes=(100,),
                 max_iter=3000,
                 learning_rate_init=0.001,
                 random_state=42
            ))
        ])
    }

    results = {}

    # Step 3: Train and evaluate every model
    print("\n========== MODEL TRAINING ==========")

    for name, model in models.items():

        print(f"\nTraining: {name}")

        # Train the algorithm
        model.fit(X_train, y_train)

        # Predict using testing data
        y_pred = model.predict(X_test)

        # Calculate accuracy
        accuracy = accuracy_score(y_test, y_pred)

        results[name] = accuracy

        print(f"Accuracy: {accuracy * 100:.2f}%")

        print("\nClassification Report:")
        print(classification_report(
            y_test,
            y_pred,
            labels=[0, 1, 2],
            target_names=["Low", "Medium", "High"],
            zero_division=0
        ))

    # Step 4: Compare all five algorithms
    print("\n========== MODEL COMPARISON ==========")

    for name, accuracy in sorted(
        results.items(),
        key=lambda item: item[1],
        reverse=True
    ):
        print(f"{name}: {accuracy * 100:.2f}%")

    best_model = max(results, key=results.get)

    print("\nBest performing model:", best_model)
    print(f"Best accuracy: {results[best_model] * 100:.2f}%")

    # Step 5: Save all trained models

    BASE_DIR = Path(__file__).resolve().parents[1]
    MODEL_DIR = BASE_DIR / "models"

    MODEL_DIR.mkdir(exist_ok=True)

    for name, model in models.items():

        filename = name.lower().replace(" ", "_") + ".pkl"

        model_path = MODEL_DIR / filename

        joblib.dump(model, model_path)

        print(f"Saved: {model_path.name}")

    print("\nAll models saved successfully!")
    
    return models, results


if __name__ == "__main__":
    train_models()
