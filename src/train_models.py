
from pathlib import Path
import sqlite3
import json
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve
)

from xgboost import XGBClassifier


BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "database/risk_intelligence.db"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports/model_performance"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

FEATURES = [
    "Time",
    "Amount",
    *[f"V{i}" for i in range(1, 29)]
]


def load_data():

    print("Loading financial transaction database...")

    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query(
            "SELECT * FROM transactions",
            conn
        )

    print(f"Original dataset: {len(df):,}")

    # Exclude feature vectors with conflicting labels.
    conflicting = (
        df.groupby(FEATURES)["Class"]
        .transform("nunique") > 1
    )

    print(f"Conflicting records: {conflicting.sum():,}")

    df = df.loc[~conflicting].copy()

    df = df.drop_duplicates(
        subset=FEATURES
    ).reset_index(drop=True)

    print(f"Modeling dataset: {len(df):,}")

    return df


def prepare_data(df):

    X = df[FEATURES]
    y = df["Class"]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=y
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=y_temp
    )

    print("\nDATASET SPLIT")
    print("-" * 60)

    print(f"Training records: {len(X_train):,}")
    print(f"Validation records: {len(X_val):,}")
    print(f"Testing records: {len(X_test):,}")

    print(f"Training fraud cases: {y_train.sum():,}")
    print(f"Validation fraud cases: {y_val.sum():,}")
    print(f"Testing fraud cases: {y_test.sum():,}")

    return (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    )


def create_models(y_train):

    negative = (y_train == 0).sum()
    positive = (y_train == 1).sum()

    return {

        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=RANDOM_STATE
            ))
        ]),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "XGBoost": XGBClassifier(
            n_estimators=150,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=negative / positive,
            eval_metric="aucpr",
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
    }


def optimize_threshold(y_true, probabilities):

    precision, recall, thresholds = precision_recall_curve(
        y_true,
        probabilities
    )

    f1_scores = (
        2 * precision[:-1] * recall[:-1] /
        (precision[:-1] + recall[:-1] + 1e-10)
    )

    return float(thresholds[np.argmax(f1_scores)])


def evaluate_model(model, X, y, threshold):

    probabilities = model.predict_proba(X)[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "accuracy": float(
            accuracy_score(y, predictions)
        ),
        "precision": float(
            precision_score(y, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y, predictions, zero_division=0)
        ),
        "f1_score": float(
            f1_score(y, predictions, zero_division=0)
        ),
        "roc_auc": float(
            roc_auc_score(y, probabilities)
        ),
        "average_precision": float(
            average_precision_score(y, probabilities)
        ),
        "threshold": float(threshold),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp)
    }


def train_models():

    df = load_data()

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    ) = prepare_data(df)

    models = create_models(y_train)

    results = []
    trained_models = {}

    for name, model in models.items():

        print("\n" + "=" * 60)
        print(f"TRAINING: {name}")
        print("=" * 60)

        start = time.time()

        model.fit(X_train, y_train)

        validation_probabilities = (
            model.predict_proba(X_val)[:, 1]
        )

        threshold = optimize_threshold(
            y_val,
            validation_probabilities
        )

        metrics = evaluate_model(
            model,
            X_val,
            y_val,
            threshold
        )

        metrics["model"] = name
        metrics["training_seconds"] = round(
            time.time() - start, 2
        )

        results.append(metrics)

        trained_models[name] = {
            "model": model,
            "threshold": threshold
        }

        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall: {metrics['recall']:.4f}")
        print(f"F1 Score: {metrics['f1_score']:.4f}")
        print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
        print(
            f"Average Precision: "
            f"{metrics['average_precision']:.4f}"
        )
        print(f"Threshold: {threshold:.4f}")

        filename = (
            name.lower().replace(" ", "_")
            + ".joblib"
        )

        joblib.dump(
            model,
            MODEL_DIR / filename
        )

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "average_precision",
        ascending=False
    )

    results_df.to_csv(
        REPORT_DIR / "model_comparison.csv",
        index=False
    )

    best_name = results_df.iloc[0]["model"]

    best_model = trained_models[best_name]["model"]
    best_threshold = trained_models[best_name]["threshold"]

    test_metrics = evaluate_model(
        best_model,
        X_test,
        y_test,
        best_threshold
    )

    test_metrics["model"] = best_name

    joblib.dump(
        best_model,
        MODEL_DIR / "best_fraud_model.joblib"
    )

    metadata = {
        "best_model": best_name,
        "threshold": best_threshold,
        "features": FEATURES,
        "random_state": RANDOM_STATE,
        "test_metrics": test_metrics
    }

    with open(
        MODEL_DIR / "model_metadata.json",
        "w"
    ) as file:
        json.dump(metadata, file, indent=4)

    test_probabilities = (
        best_model.predict_proba(X_test)[:, 1]
    )

    test_predictions = (
        test_probabilities >= best_threshold
    ).astype(int)

    prediction_df = pd.DataFrame({
        "transaction_id": df.loc[
            X_test.index,
            "transaction_id"
        ].values,
        "actual_class": y_test.values,
        "model_score": test_probabilities,
        "predicted_class": test_predictions,
        "Amount": X_test["Amount"].values
    })

    prediction_df.to_csv(
        REPORT_DIR / "test_predictions.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print("MODEL COMPARISON - VALIDATION DATA")
    print("=" * 60)

    print(
        results_df[[
            "model",
            "precision",
            "recall",
            "f1_score",
            "roc_auc",
            "average_precision"
        ]].to_string(index=False)
    )

    print("\nBEST MODEL:", best_name)

    print("\nFINAL TEST PERFORMANCE")

    for key, value in test_metrics.items():
        print(f"{key}: {value}")

    print("\nMachine learning training completed.")
    print("Models saved to:", MODEL_DIR)
    print("Reports saved to:", REPORT_DIR)


if __name__ == "__main__":

    print("=" * 60)
    print("NEKURA RISK INTELLIGENCE")
    print("Machine Learning Training Pipeline")
    print("=" * 60)

    train_models()
