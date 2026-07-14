"""
Epic 4: Model Building

Trains Decision Tree, Random Forest, KNN, and XGBoost classifiers on the
loan applicant dataset, evaluates each, and persists the best-performing
model (by test accuracy) to disk for use by the Flask app.
"""
import pickle
import json
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from xgboost import XGBClassifier

from preprocessing import load_data, clean_and_encode, get_feature_target


def main():
    df = load_data()
    df_clean, encoders = clean_and_encode(df, fit=True)
    X, y = get_feature_target(df_clean)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=9),
        "XGBoost": XGBClassifier(
            n_estimators=150, max_depth=4, learning_rate=0.08,
            subsample=0.9, colsample_bytree=0.9,
            eval_metric="logloss", random_state=42
        ),
    }

    results = {}
    trained = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        train_acc = accuracy_score(y_train, model.predict(X_train))
        test_acc = accuracy_score(y_test, model.predict(X_test))
        results[name] = {"train_accuracy": round(train_acc * 100, 1),
                          "test_accuracy": round(test_acc * 100, 1)}
        trained[name] = model
        print(f"{name:15s} | train acc: {train_acc*100:5.1f}% | test acc: {test_acc*100:5.1f}%")

    best_name = max(results, key=lambda k: results[k]["test_accuracy"])
    best_model = trained[best_name]
    print(f"\nBest model: {best_name} ({results[best_name]['test_accuracy']}% test accuracy)")

    print(f"\nClassification report ({best_name}):")
    print(classification_report(y_test, best_model.predict(X_test),
                                 target_names=["Rejected (N)", "Approved (Y)"]))

    # Persist model, encoders, and metadata together
    artifact = {
        "model": best_model,
        "model_name": best_name,
        "encoders": encoders,
        "feature_cols": list(X.columns),
        "metrics": results,
    }
    with open("/home/claude/smart_lender/model/smart_lender_model.pkl", "wb") as f:
        pickle.dump(artifact, f)

    with open("/home/claude/smart_lender/model/metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nSaved model artifact -> model/smart_lender_model.pkl")


if __name__ == "__main__":
    main()
