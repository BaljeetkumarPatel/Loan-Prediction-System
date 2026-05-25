from flask import Flask, jsonify, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

with open("loanmodel.pkl", "rb") as file:
    model = pickle.load(file)

MODEL_FEATURES = list(model.feature_names_in_)


def _get_first(payload, keys, default=None):
    for key in keys:
        if key in payload and str(payload[key]).strip() != "":
            return payload[key]
    return default


def preprocess_payload(payload):
    """Map UI fields to the exact 22 features expected by loanmodel.pkl."""
    gender = str(_get_first(payload, ["Gender", "gender"], "Male"))
    education = str(_get_first(payload, ["Education", "education"], "Graduate"))
    married = str(_get_first(payload, ["Married", "married"], "No"))

    applicant_income = float(
        _get_first(payload, ["ApplicantIncome", "ApplicantInlcome", "applicant_income"], 0)
    )
    coapplicant_income = float(
        _get_first(payload, ["CoapplicantIncome", "coapplicant_income"], 0)
    )
    loan_amount = float(_get_first(payload, ["LoanAmount", "loan_amount"], 0))
    term = float(_get_first(payload, ["Loan_Amount_Term", "loan_term"], 360))
    credit_history = float(_get_first(payload, ["Credit_History", "credit_history"], 1))
    dependents = str(_get_first(payload, ["Dependents", "dependents"], "0"))

    total_income = applicant_income + coapplicant_income
    emp_exp = 2 + (2 if married.lower() == "yes" else 0) + int(dependents.replace("+", "") or "0")

    if education.lower() == "graduate":
        edu_bucket = "Bachelor"
    elif education.lower() == "not graduate":
        edu_bucket = "High School"
    else:
        edu_bucket = "Bachelor"

    property_area = str(_get_first(payload, ["Property_Area", "property_area"], "Urban"))
    if property_area.lower() == "urban":
        home_ownership = "RENT"
    elif property_area.lower() == "semiurban":
        home_ownership = "OWN"
    else:
        home_ownership = "OTHER"

    # Build full feature vector with defaults.
    features = {name: 0.0 for name in MODEL_FEATURES}

    # Numeric features expected by model.
    features["person_age"] = 30.0
    features["person_income"] = max(total_income, 0.0)
    features["person_emp_exp"] = float(emp_exp)
    features["loan_amnt"] = max(loan_amount, 0.0)
    features["loan_int_rate"] = 11.5
    features["loan_percent_income"] = (
        (loan_amount / total_income) if total_income > 0 else 0.0
    )
    features["cb_person_cred_hist_length"] = 6.0 if credit_history >= 1 else 2.0
    features["credit_score"] = 720.0 if credit_history >= 1 else 580.0
    features["previous_loan_defaults_on_file"] = 0.0 if credit_history >= 1 else 1.0

    # One-hot features from UI mapping.
    features["person_gender_male"] = 1.0 if gender.lower() == "male" else 0.0

    if edu_bucket == "Bachelor":
        features["person_education_Bachelor"] = 1.0
    elif edu_bucket == "Doctorate":
        features["person_education_Doctorate"] = 1.0
    elif edu_bucket == "High School":
        features["person_education_High School"] = 1.0
    elif edu_bucket == "Master":
        features["person_education_Master"] = 1.0

    if home_ownership == "OTHER":
        features["person_home_ownership_OTHER"] = 1.0
    elif home_ownership == "OWN":
        features["person_home_ownership_OWN"] = 1.0
    elif home_ownership == "RENT":
        features["person_home_ownership_RENT"] = 1.0

    # Set one default loan intent to keep valid one-hot pattern.
    features["loan_intent_PERSONAL"] = 1.0

    df = pd.DataFrame([features], columns=MODEL_FEATURES)

    explanation_data = {
        "Credit_History": credit_history,
        "ApplicantIncome": applicant_income,
        "CoapplicantIncome": coapplicant_income,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": term,
    }
    return df, explanation_data


def explain_prediction(data, approved):
    total_income = data["ApplicantIncome"] + data["CoapplicantIncome"]

    if approved:
        if data["Credit_History"] >= 1 and total_income >= 5000:
            return "Loan approved because applicant income and credit history are strong."
        return "Loan approved due to balanced risk profile and acceptable repayment capacity."

    if data["Credit_History"] < 1:
        return "Loan rejected mainly due to weak credit history and elevated risk signals."
    if data["LoanAmount"] > max(total_income * 0.5, 1):
        return "Loan rejected because requested amount is high compared to current income."
    return "Loan rejected because model risk indicators did not meet approval threshold."


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        payload = request.get_json(silent=True) or request.form.to_dict()
        model_input, exp_data = preprocess_payload(payload)

        pred = model.predict(model_input)
        proba = model.predict_proba(model_input) if hasattr(model, "predict_proba") else None

        pred_value = int(pred[0])
        approved = pred_value == 1
        prediction_text = "Approved" if approved else "Rejected"

        if proba is not None:
            pred_idx = list(model.classes_).index(pred_value)
            conf = float(proba[0][pred_idx])
        else:
            conf = 0.85 if approved else 0.65

        return jsonify(
            {
                "prediction": prediction_text,
                "confidence": f"{round(conf * 100)}%",
                "explanation": explain_prediction(exp_data, approved),
            }
        )
    except Exception as exc:
        return jsonify({"error": f"Prediction failed: {str(exc)}"}), 400


if __name__ == "__main__":
    app.run(debug=True)
