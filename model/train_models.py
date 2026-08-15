"""
Train all 5 classification models on the UCI Wine Quality dataset.
Run this script once to generate saved models and test_data.csv.
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score,
    recall_score, f1_score, matthews_corrcoef,
    confusion_matrix, classification_report
)

RANDOM_STATE = 42
MODEL_DIR = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------
# 1. Load & prepare dataset
# ---------------------------------------------------------------------------
def load_data():
    """Load Wine Quality (red + white) from local CSV files."""
    data_dir  = os.path.dirname(os.path.abspath(__file__))
    red   = pd.read_csv(os.path.join(data_dir, "winequality-red.csv"),   sep=";")
    white = pd.read_csv(os.path.join(data_dir, "winequality-white.csv"), sep=";")

    red["wine_type"]   = 0   # red   = 0
    white["wine_type"] = 1   # white = 1

    df = pd.concat([red, white], ignore_index=True)

    # Binary target: quality >= 6  →  good (1),  else  bad (0)
    df["target"] = (df["quality"] >= 6).astype(int)
    df.drop(columns=["quality"], inplace=True)

    return df


def get_feature_names():
    return [
        "fixed acidity", "volatile acidity", "citric acid",
        "residual sugar", "chlorides", "free sulfur dioxide",
        "total sulfur dioxide", "density", "pH", "sulphates",
        "alcohol", "wine_type"
    ]


# ---------------------------------------------------------------------------
# 2. Evaluate a fitted model
# ---------------------------------------------------------------------------
def evaluate_model(model, X_test, y_test, model_name, scaler=None):
    X_input = scaler.transform(X_test) if scaler else X_test
    y_pred  = model.predict(X_input)

    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_input)[:, 1]
    else:
        y_proba = y_pred.astype(float)

    metrics = {
        "Model":     model_name,
        "Accuracy":  round(accuracy_score(y_test, y_pred),                         4),
        "AUC":       round(roc_auc_score(y_test, y_proba),                          4),
        "Precision": round(precision_score(y_test, y_pred, zero_division=0),        4),
        "Recall":    round(recall_score(y_test, y_pred, zero_division=0),           4),
        "F1":        round(f1_score(y_test, y_pred, zero_division=0),               4),
        "MCC":       round(matthews_corrcoef(y_test, y_pred),                        4),
    }
    cm     = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    return metrics, cm, report


# ---------------------------------------------------------------------------
# 3. Main training pipeline
# ---------------------------------------------------------------------------
def main():
    print("Loading dataset …")
    df = load_data()
    print(f"Dataset shape: {df.shape}  |  Class distribution:\n{df['target'].value_counts()}\n")

    features = get_feature_names()
    X = df[features].values
    y = df["target"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # Save test split for use in the Streamlit app
    test_df = pd.DataFrame(X_test, columns=features)
    test_df["target"] = y_test
    test_csv_path = os.path.join(os.path.dirname(MODEL_DIR), "test_data.csv")
    test_df.to_csv(test_csv_path, index=False)
    print(f"Test data saved → {test_csv_path}  ({len(test_df)} rows)\n")

    # Scaler (used by models that need it)
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)

    # Save scaler
    with open(os.path.join(MODEL_DIR, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)

    # ------------------------------------------------------------------
    # Model definitions
    # ------------------------------------------------------------------
    model_configs = [
        ("Logistic Regression",   LogisticRegression(max_iter=1000, random_state=RANDOM_STATE), True),
        ("Decision Tree",         DecisionTreeClassifier(random_state=RANDOM_STATE),              False),
        ("K-Nearest Neighbors",   KNeighborsClassifier(n_neighbors=7),                           True),
        ("Naive Bayes",           GaussianNB(),                                                   False),
        ("Random Forest",         RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE), False),
    ]

    all_metrics = []

    for name, model, needs_scaling in model_configs:
        print(f"Training: {name} …")
        X_tr = X_train_sc if needs_scaling else X_train
        model.fit(X_tr, y_train)

        sc = scaler if needs_scaling else None
        metrics, cm, report = evaluate_model(model, X_test, y_test, name, scaler=sc)
        all_metrics.append(metrics)

        print(f"  Accuracy={metrics['Accuracy']}  AUC={metrics['AUC']}  "
              f"F1={metrics['F1']}  MCC={metrics['MCC']}")
        print(f"  Confusion Matrix:\n{cm}")
        print(f"  Classification Report:\n{report}")

        # Save model
        model_filename = name.lower().replace(" ", "_") + ".pkl"
        with open(os.path.join(MODEL_DIR, model_filename), "wb") as f:
            pickle.dump({"model": model, "needs_scaling": needs_scaling}, f)
        print(f"  Saved → model/{model_filename}\n")

    # Summary table
    metrics_df = pd.DataFrame(all_metrics)
    print("\n===== COMPARISON TABLE =====")
    print(metrics_df.to_string(index=False))
    metrics_df.to_csv(os.path.join(MODEL_DIR, "metrics_summary.csv"), index=False)
    print("\nDone. All models saved in model/")


if __name__ == "__main__":
    main()
