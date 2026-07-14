"""
Epic 2 (Visualizing & Analysing the Data) + Epic 3 (Data Pre-processing)

Handles missing-value imputation, categorical encoding, and feature
preparation for the Smart Lender loan approval dataset.
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder


CATEGORICAL_COLS = ["Gender", "Married", "Dependents", "Education",
                     "Self_Employed", "Property_Area"]
NUMERIC_COLS = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount",
                 "Loan_Amount_Term", "Credit_History"]
FEATURE_COLS = CATEGORICAL_COLS + NUMERIC_COLS


def load_data(path="/home/claude/smart_lender/data/loan_data.csv"):
    return pd.read_csv(path)


def clean_and_encode(df: pd.DataFrame, encoders: dict = None, fit: bool = True):
    """
    Cleans missing values and label-encodes categorical columns.
    If fit=True, creates and returns fresh encoders (training time).
    If fit=False, reuses the passed-in encoders (inference time).
    """
    df = df.copy()

    # --- Missing value imputation ---
    for col in ["Gender", "Married", "Dependents", "Self_Employed",
                "Property_Area", "Education"]:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].mode()[0])

    df["LoanAmount"] = df["LoanAmount"].fillna(df["LoanAmount"].median())
    df["Loan_Amount_Term"] = df["Loan_Amount_Term"].fillna(df["Loan_Amount_Term"].mode()[0])
    df["Credit_History"] = df["Credit_History"].fillna(df["Credit_History"].mode()[0])

    # --- Encode categoricals ---
    if encoders is None:
        encoders = {}

    for col in CATEGORICAL_COLS:
        if fit:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        else:
            le = encoders[col]
            df[col] = df[col].astype(str).map(
                lambda v: v if v in le.classes_ else le.classes_[0]
            )
            df[col] = le.transform(df[col])

    if "Loan_Status" in df.columns and fit:
        target_le = LabelEncoder()
        df["Loan_Status"] = target_le.fit_transform(df["Loan_Status"])  # N=0, Y=1
        encoders["Loan_Status"] = target_le

    return df, encoders


def get_feature_target(df: pd.DataFrame):
    X = df[FEATURE_COLS]
    y = df["Loan_Status"]
    return X, y
