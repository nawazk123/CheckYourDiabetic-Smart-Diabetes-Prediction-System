from flask import Flask, render_template, request

import csv
import joblib
import numpy as np
import os
from datetime import datetime
from pathlib import Path

app = Flask(__name__)

# Ensure model exists
model_path = "model/diabetes_model.pkl"
if not os.path.exists(model_path):
    raise FileNotFoundError(" Model not found! Please run train_model.py first.")

# Load trained model
model = joblib.load(model_path)

DATA_PATH = Path("data")
HISTORY_FILE = DATA_PATH / "prediction_history.csv"


def get_prediction_history(limit: int = None):
    if not HISTORY_FILE.exists():
        return []

    history = []
    with HISTORY_FILE.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            history.append(row)

    if limit:
        return history[-limit:][::-1]
    return history[::-1]  # Return all history, newest first


def append_prediction_row(row: dict):
    DATA_PATH.mkdir(parents=True, exist_ok=True)
    file_exists = HISTORY_FILE.exists()

    fieldnames = ["Date", "Glucose", "BMI", "Result"]

    with HISTORY_FILE.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in fieldnames})


@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        feature_order = ["Glucose", "BloodPressure", "BMI", "Age", "Insulin"]
        form_data = {field: request.form.get(field, "") for field in feature_order}

        # Get form inputs
        features = [float(form_data[field]) for field in feature_order]
        data = np.array(features).reshape(1, -1)

        # Predict
        probabilities = model.predict_proba(data)[0]
        prediction = int(model.predict(data)[0])

        if prediction == 1:
            result_label = "Likely Diabetic"
            confidence_value = probabilities[1] * 100
            result_state = "negative"
        else:
            result_label = "Not Diabetic"
            confidence_value = probabilities[0] * 100
            result_state = "positive"

        result_text = f"{result_label} (Confidence: {confidence_value:.2f}%)"

        append_prediction_row(
            {
                "Date": datetime.utcnow().strftime("%Y-%m-%d %H:%M"),
                "Glucose": f"{form_data.get('Glucose', '')}",
                "BMI": f"{form_data.get('BMI', '')}",
                "Result": result_label,
            }
        )

        return render_template(
            "index.html",
            result_label=result_label,
            confidence_percent=f"{confidence_value:.2f}",
            result_state=result_state,
            form_data=form_data,
            result=result_text,
        )
    except Exception as e:
        return render_template(
            "index.html",
            error_message=str(e),
            result_state="error",
            form_data=request.form.to_dict(),
            result=None,
        )

if __name__ == "__main__":
    app.run(debug=True)
