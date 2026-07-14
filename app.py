"""
Smart Lender - Flask web application
Epic 5: Application Building

Loads the trained XGBoost model (selected as best performer) and serves a
form-based UI where users submit applicant details and receive an instant
loan approval prediction.
"""
import pickle
import os
import pandas as pd
from flask import Flask, render_template, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "smart_lender_model.pkl")

app = Flask(__name__)

with open(MODEL_PATH, "rb") as f:
    artifact = pickle.load(f)

model = artifact["model"]
encoders = artifact["encoders"]
feature_cols = artifact["feature_cols"]
model_name = artifact["model_name"]
metrics = artifact["metrics"]


@app.route("/")
def home():
    return render_template("index.html", model_name=model_name,
                            metrics=metrics.get(model_name, {}))


@app.route("/predict", methods=["POST"])
def predict():
    form = request.form

    raw = {
        "Gender": form.get("gender"),
        "Married": form.get("married"),
        "Dependents": form.get("dependents"),
        "Education": form.get("education"),
        "Self_Employed": form.get("self_employed"),
        "Property_Area": form.get("property_area"),
        "ApplicantIncome": float(form.get("applicant_income", 0)),
        "CoapplicantIncome": float(form.get("coapplicant_income", 0)),
        "LoanAmount": float(form.get("loan_amount", 0)),
        "Loan_Amount_Term": float(form.get("loan_amount_term", 360)),
        "Credit_History": float(form.get("credit_history", 1)),
    }

    df = pd.DataFrame([raw])

    # encode categoricals using the fitted encoders
    for col in ["Gender", "Married", "Dependents", "Education",
                "Self_Employed", "Property_Area"]:
        le = encoders[col]
        val = str(df.at[0, col])
        if val not in le.classes_:
            val = le.classes_[0]
        df[col] = le.transform([val])

    X = df[feature_cols]
    pred = model.predict(X)[0]
    proba = model.predict_proba(X)[0][pred]
    target_le = encoders["Loan_Status"]
    label = target_le.inverse_transform([pred])[0]  # 'Y' or 'N'

    result = {
        "approved": label == "Y",
        "confidence": round(float(proba) * 100, 1),
        "model_name": model_name,
    }
    return render_template("result.html", result=result, inputs=raw)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True, use_reloader=False)
