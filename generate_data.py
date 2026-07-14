"""
Generates a synthetic loan applicant dataset structured identically to the
classic Loan Prediction dataset (Gender, Married, Dependents, Education,
Self_Employed, ApplicantIncome, CoapplicantIncome, LoanAmount,
Loan_Amount_Term, Credit_History, Property_Area, Loan_Status).

Labels are generated from a realistic underlying rule (income, credit
history, loan-to-income ratio) plus noise, so the trained models produce
sensible, non-trivial accuracy figures instead of memorizing randomness.
"""
import numpy as np
import pandas as pd

np.random.seed(42)
N = 614  # matches the size of the classic Kaggle Loan Prediction train set

gender = np.random.choice(["Male", "Female"], N, p=[0.8, 0.2])
married = np.random.choice(["Yes", "No"], N, p=[0.65, 0.35])
dependents = np.random.choice(["0", "1", "2", "3+"], N, p=[0.58, 0.17, 0.17, 0.08])
education = np.random.choice(["Graduate", "Not Graduate"], N, p=[0.78, 0.22])
self_employed = np.random.choice(["Yes", "No"], N, p=[0.14, 0.86])
property_area = np.random.choice(["Urban", "Semiurban", "Rural"], N, p=[0.38, 0.38, 0.24])

applicant_income = np.random.gamma(shape=2.5, scale=2200, size=N).round(0) + 1500
coapplicant_income = np.where(
    married == "Yes",
    np.random.gamma(shape=1.8, scale=1200, size=N).round(0),
    0
)
loan_amount = (np.random.gamma(shape=3, scale=45, size=N) + 40).round(0).astype(float)
loan_amount_term = np.random.choice(
    [360, 180, 240, 120, 300, 60], N, p=[0.72, 0.09, 0.06, 0.06, 0.04, 0.03]
).astype(float)
credit_history = np.random.choice([1.0, 0.0], N, p=[0.84, 0.16])

dependents = dependents.astype(object)
self_employed = self_employed.astype(object)

# introduce some missing values, same as the real dataset, to make the
# preprocessing step meaningful
missing_specs = [(dependents, 0.02), (self_employed, 0.05), (loan_amount, 0.03),
                  (loan_amount_term, 0.02)]
for arr, frac in missing_specs:
    idx = np.random.choice(N, int(N * frac), replace=False)
    if arr.dtype.kind == "f":
        arr[idx] = np.nan
    else:
        arr[idx] = None

total_income = applicant_income + coapplicant_income
loan_to_income = (loan_amount * 1000) / (total_income + 1)

# Rule-based approval score (drives label, kept probabilistic so it isn't
# perfectly separable)
score = (
    1.1
    + 2.2 * credit_history
    - 1.4 * np.nan_to_num(loan_to_income, nan=np.nanmean(loan_to_income)) / 10
    + 0.35 * (education == "Graduate")
    + 0.25 * (property_area == "Semiurban")
    - 0.15 * (property_area == "Rural")
    + np.random.normal(0, 0.6, N)
)
prob_approved = 1 / (1 + np.exp(-score))
loan_status = np.where(prob_approved > 0.5, "Y", "N")

df = pd.DataFrame({
    "Loan_ID": [f"LP{100000+i}" for i in range(N)],
    "Gender": gender,
    "Married": married,
    "Dependents": dependents,
    "Education": education,
    "Self_Employed": self_employed,
    "ApplicantIncome": applicant_income.astype(int),
    "CoapplicantIncome": coapplicant_income.astype(int),
    "LoanAmount": loan_amount,
    "Loan_Amount_Term": loan_amount_term,
    "Credit_History": credit_history,
    "Property_Area": property_area,
    "Loan_Status": loan_status,
})

df.to_csv("/home/claude/smart_lender/data/loan_data.csv", index=False)
print(df.shape)
print(df["Loan_Status"].value_counts())
print(df.isnull().sum())
