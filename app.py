import pickle
from pathlib import Path

import numpy as np
from flask import Flask, render_template, request


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"
app = Flask(__name__)


def value_predictor(values):
    if not MODEL_PATH.is_file():
        raise FileNotFoundError("model.pkl is missing")

    with MODEL_PATH.open("rb") as model_file:
        loaded_model = pickle.load(model_file)

    features = np.asarray(values, dtype=float).reshape(1, -1)
    expected_features = getattr(loaded_model, "n_features_in_", features.shape[1])
    if features.shape[1] != expected_features:
        raise ValueError(
            f"Model expects {expected_features} features, but received {features.shape[1]}"
        )

    return int(loaded_model.predict(features)[0])


@app.route('/')
def home_():
    return render_template("index.html")


@app.route('/predict', methods=['POST'])
def predict():
    field_names = ("Age", "gender", "BMI", "Steps", "cd", "smoker", "charges")
    missing_fields = [name for name in field_names if not request.form.get(name)]
    if missing_fields:
        return render_template(
            "result.html",
            prediction=f"Missing required values: {', '.join(missing_fields)}",
        ), 400

    try:
        age = float(request.form["Age"])
        bmi = float(request.form["BMI"])
        steps = float(request.form["Steps"])
        children = float(request.form["cd"])
        charges = float(request.form["charges"])

        gender = request.form["gender"].strip().lower()
        smoker = request.form["smoker"].strip().lower()
        if gender not in ("male", "female"):
            raise ValueError("Gender must be male or female")
        if smoker not in ("yes", "no"):
            raise ValueError("Smoker must be yes or no")

        values = [
            age,
            1 if gender == "male" else 0,
            bmi,
            steps,
            children,
            1 if smoker == "yes" else 0,
            charges,
        ]
        result = value_predictor(values)
        prediction = (
            "Yes, the person can claim insurance"
            if result == 1
            else "No, the person will not claim insurance"
        )
        return render_template("result.html", prediction=prediction)
    except (FileNotFoundError, ValueError) as exc:
        return render_template("result.html", prediction=str(exc)), 400
    except Exception as exc:
        app.logger.exception("Prediction failed")
        return render_template(
            "result.html",
            prediction=f"Prediction could not be completed: {exc}",
        ), 500

if __name__ == "__main__":
    app.run(debug=True)