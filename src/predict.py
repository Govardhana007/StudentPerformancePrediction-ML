
import joblib
from pathlib import Path


# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "mlp_neural_network.pkl"


# Class mapping
CLASS_MAPPING = {
    0: "Low Performance",
    1: "Medium Performance",
    2: "High Performance"
}


def get_number(prompt, minimum, maximum):
    """Get and validate numerical student input."""

    while True:
        try:
            value = int(input(prompt))

            if minimum <= value <= maximum:
                return value

            print(f"Enter a value between {minimum} and {maximum}.")

        except ValueError:
            print("Please enter a valid whole number.")


def predict_student_performance():

    # Step 1: Load the saved MLP model
    if not MODEL_PATH.exists():
        print("Error: Saved MLP model not found!")
        print("Run: python src/train_models.py")
        return

    model = joblib.load(MODEL_PATH)

    print("\n===== STUDENT PERFORMANCE PREDICTION =====")

    # Step 2: Get student details
    raisedhands = get_number(
        "Enter raised hands (0-100): ", 0, 100
    )

    visited_resources = get_number(
        "Enter visited resources (0-99): ", 0, 99
    )

    discussion = get_number(
        "Enter discussion score (1-99): ", 1, 99
    )

    # Step 3: Get absence category
    while True:
        absence = input(
            "Enter absence days (Above-7 / Under-7): "
        ).strip()

        if absence in ["Above-7", "Under-7"]:
            break

        print("Please enter Above-7 or Under-7.")

    # Apply the same encoding used during preprocessing
    absence_mapping = {
        "Above-7": 0,
        "Under-7": 1
    }

    absence_encoded = absence_mapping[absence]

    # Step 4: Prepare input in the original feature order
    student_data = [[
        raisedhands,
        visited_resources,
        discussion,
        absence_encoded
    ]]

    # Step 5: Make prediction
    prediction = model.predict(student_data)[0]

    # Step 6: Display result
    predicted_class = CLASS_MAPPING[int(prediction)]

    print("\n========== PREDICTION RESULT ==========")

    print("Raised Hands:", raisedhands)
    print("Visited Resources:", visited_resources)
    print("Discussion:", discussion)
    print("Absence Days:", absence)

    print("\nPredicted Student Performance:", predicted_class)

    print("=======================================")


if __name__ == "__main__":
    predict_student_performance()
