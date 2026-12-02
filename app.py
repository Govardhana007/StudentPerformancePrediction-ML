import pandas as pd
from flask import Flask, render_template, request
import joblib
from pathlib import Path

app = Flask(__name__)

# Load saved MLP model
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "mlp_neural_network.pkl"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        "MLP model not found. Run python src/train_models.py first."
    )

model = joblib.load(MODEL_PATH)

CLASS_MAPPING = {
    0: "Low Performance",
    1: "Medium Performance",
    2: "High Performance"
}


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    confidence = None
    error = None

    if request.method == "POST":

        try:
            # Read form inputs
            raisedhands = int(request.form["raisedhands"])
            visited_resources = int(request.form["visited_resources"])
            discussion = int(request.form["discussion"])
            absence = request.form["absence"]

            # Validate numerical values
            if not 0 <= raisedhands <= 100:
                raise ValueError("Raised hands must be between 0 and 100.")

            if not 0 <= visited_resources <= 99:
                raise ValueError("Visited resources must be between 0 and 99.")

            if not 1 <= discussion <= 99:
                raise ValueError("Discussion must be between 1 and 99.")

            # Encode absence category exactly as in preprocessing
            absence_mapping = {
                "Above-7": 0,
                "Under-7": 1
            }

            if absence not in absence_mapping:
                raise ValueError("Please select a valid absence category.")

            absence_encoded = absence_mapping[absence]

            # Keep the same feature order used during training
            student_data = [[
                raisedhands,
                visited_resources,
                discussion,
                absence_encoded
            ]]

            # Predict performance
            predicted_class = int(model.predict(student_data)[0])
            prediction = CLASS_MAPPING[predicted_class]

            # Optional model confidence estimate
            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(student_data)[0]
                confidence = round(float(max(probabilities)) * 100, 2)

        except ValueError as e:
            error = str(e)

        except Exception:
            error = "Something went wrong while making the prediction."

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        error=error
    )


if __name__ == "__main__":
    app.run(debug=True)
