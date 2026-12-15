from pathlib import Path
import sqlite3
import json
import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


# Project configuration
BASE_DIR = Path(__file__).resolve().parent.parent

DB_PATH = BASE_DIR / "database/risk_intelligence.db"
MODEL_DIR = BASE_DIR / "models"

PERFORMANCE_DIR = (
    BASE_DIR / "reports/model_performance"
)

REPORT_DIR = (
    BASE_DIR / "reports/explainability"
)

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# Nekura brand palette
PRIMARY = "#8BA6A0"
BACKGROUND = "#FAF9F6"
TEXT = "#414B50"
ROSE = "#C68F91"
BLUE = "#B7C9DB"

RANDOM_STATE = 42
SAMPLE_SIZE = 500
ALERT_SAMPLE_SIZE = 10


def load_model():

    print("Loading trained fraud detection model...")

    model = joblib.load(
        MODEL_DIR / "best_fraud_model.joblib"
    )

    with open(
        MODEL_DIR / "model_metadata.json"
    ) as file:
        metadata = json.load(file)

    print("Selected model:", metadata["best_model"])

    return model, metadata


def load_data():

    print("\nLoading financial transactions...")

    with sqlite3.connect(DB_PATH) as conn:

        transactions = pd.read_sql_query(
            "SELECT * FROM transactions",
            conn
        )

        alerts = pd.read_sql_query(
            """
            SELECT *
            FROM risk_scores
            WHERE predicted_class = 1
            ORDER BY model_score DESC
            """,
            conn
        )

    test_predictions = pd.read_csv(
        PERFORMANCE_DIR / "test_predictions.csv"
    )

    return transactions, alerts, test_predictions


def create_explainer(model):

    print("\nInitializing SHAP TreeExplainer...")

    return shap.TreeExplainer(model)


def fraud_class_explanation(explainer, X):

    explanation = explainer(X)

    # Recent SHAP versions return an output
    # dimension for each classification class.
    if explanation.values.ndim == 3:

        explanation = explanation[:, :, 1]

    if explanation.values.ndim != 2:

        raise ValueError(
            "Unexpected SHAP explanation shape."
        )

    return explanation


def global_feature_importance(
    explainer,
    transactions,
    test_predictions,
    features
):

    print("\nCalculating global feature importance...")

    test_transactions = transactions[
        transactions["transaction_id"].isin(
            test_predictions["transaction_id"]
        )
    ]

    sample = test_transactions.sample(
        n=min(SAMPLE_SIZE, len(test_transactions)),
        random_state=RANDOM_STATE
    )

    X = sample[features]

    explanation = fraud_class_explanation(
        explainer,
        X
    )

    importance = pd.DataFrame({

        "feature": features,

        "mean_absolute_shap": np.abs(
            explanation.values
        ).mean(axis=0)

    })

    importance = importance.sort_values(
        "mean_absolute_shap",
        ascending=False
    )

    importance.to_csv(
        REPORT_DIR / "shap_feature_importance.csv",
        index=False
    )

    print("\nTOP 10 MODEL FEATURES")
    print("-" * 60)

    print(
        importance.head(10).to_string(index=False)
    )

    top_features = importance.head(15)

    fig, ax = plt.subplots(figsize=(10, 7))

    fig.patch.set_facecolor(BACKGROUND)
    ax.set_facecolor(BACKGROUND)

    ax.barh(
        top_features["feature"],
        top_features["mean_absolute_shap"],
        color=PRIMARY
    )

    ax.invert_yaxis()

    ax.set_title(
        "Nekura Risk Intelligence | SHAP Feature Importance",
        color=TEXT
    )

    ax.set_xlabel(
        "Mean Absolute SHAP Value"
    )

    fig.tight_layout()

    fig.savefig(
        REPORT_DIR / "shap_feature_importance.png",
        dpi=200
    )

    plt.close(fig)

    print("\nGenerating SHAP summary plot...")

    shap.plots.beeswarm(
        explanation,
        max_display=15,
        show=False
    )

    plt.gcf().set_facecolor(BACKGROUND)

    plt.title(
        "SHAP Summary - Held-Out Test Sample"
    )

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "shap_summary.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close("all")

    return importance


def explain_high_risk_transactions(
    explainer,
    transactions,
    alerts,
    features
):

    print("\nExplaining high-risk transactions...")

    selected_alerts = alerts.head(
        ALERT_SAMPLE_SIZE
    ).copy()

    selected = selected_alerts.merge(
        transactions[
            ["transaction_id", *features]
        ],
        on="transaction_id",
        how="inner",
        validate="one_to_one"
    )

    if selected.empty:

        print("No alerts available to explain.")
        return []

    X = selected[features]

    explanation = fraud_class_explanation(
        explainer,
        X
    )

    investigation_reports = []

    for i in range(len(selected)):

        transaction = selected.iloc[i]

        contributions = pd.DataFrame({

            "feature": features,

            "feature_value": X.iloc[i].values,

            "shap_value": explanation.values[i]

        })

        contributions["absolute_impact"] = (
            contributions["shap_value"].abs()
        )

        contributions = contributions.sort_values(
            "absolute_impact",
            ascending=False
        )

        top_contributions = contributions.head(5)

        transaction_id = int(
            transaction["transaction_id"]
        )

        report = {

            "transaction_id": transaction_id,

            "transaction_amount": float(
                transaction["transaction_amount"]
            ),

            "risk_score": float(
                transaction["risk_score"]
            ),

            "risk_level": transaction["risk_level"],

            "investigation_priority":
                transaction["investigation_priority"],

            "top_contributing_features": []

        }

        for _, row in top_contributions.iterrows():

            report["top_contributing_features"].append({

                "feature": row["feature"],

                "feature_value": float(
                    row["feature_value"]
                ),

                "shap_value": float(
                    row["shap_value"]
                ),

                "direction": (
                    "Increases model fraud score"
                    if row["shap_value"] > 0
                    else "Decreases model fraud score"
                    if row["shap_value"] < 0
                    else "No contribution"
                )

            })

        investigation_reports.append(report)

        contributions.to_csv(
            REPORT_DIR /
            f"transaction_{transaction_id}_shap.csv",
            index=False
        )

        if i < 3:

            shap.plots.waterfall(
                explanation[i],
                max_display=10,
                show=False
            )

            plt.gcf().set_facecolor(BACKGROUND)

            plt.title(
                f"Transaction {transaction_id} "
                "- Risk Explanation"
            )

            plt.tight_layout()

            plt.savefig(
                REPORT_DIR /
                f"transaction_{transaction_id}_waterfall.png",
                dpi=200,
                bbox_inches="tight"
            )

            plt.close("all")

        print(
            f"Transaction {transaction_id}: "
            f"{transaction['risk_level']} risk "
            f"({transaction['risk_score']:.2f}/100)"
        )

    with open(
        REPORT_DIR / "investigation_explanations.json",
        "w"
    ) as file:

        json.dump(
            investigation_reports,
            file,
            indent=4
        )

    return investigation_reports


def save_explainability_metrics(
    importance,
    reports,
    metadata
):

    metrics = {

        "model": metadata["best_model"],

        "explanation_method": "SHAP TreeExplainer",

        "global_sample_scope":
            "Held-out test transaction sample",

        "local_explanation_scope":
            "Historical prioritized alerts",

        "global_sample_size": SAMPLE_SIZE,

        "transactions_explained": len(reports),

        "top_feature": importance.iloc[0]["feature"],

        "top_five_features":
            importance.head(5)["feature"].tolist(),

        "interpretation_limitations":
            "V1-V28 are anonymized PCA components. "
            "SHAP explains model behavior, not causal "
            "drivers of fraud."

    }

    with open(
        REPORT_DIR / "explainability_metrics.json",
        "w"
    ) as file:

        json.dump(metrics, file, indent=4)

    return metrics


def main():

    print("=" * 60)
    print("NEKURA RISK INTELLIGENCE")
    print("SHAP Explainable Artificial Intelligence")
    print("=" * 60)

    model, metadata = load_model()

    if metadata["best_model"] != "Random Forest":

        raise ValueError(
            "This implementation expects "
            "the selected Random Forest model."
        )

    transactions, alerts, test_predictions = (
        load_data()
    )

    features = metadata["features"]

    explainer = create_explainer(model)

    importance = global_feature_importance(
        explainer,
        transactions,
        test_predictions,
        features
    )

    reports = explain_high_risk_transactions(
        explainer,
        transactions,
        alerts,
        features
    )

    metrics = save_explainability_metrics(
        importance,
        reports,
        metadata
    )

    print("\nEXPLAINABLE AI SUMMARY")
    print("-" * 60)

    for key, value in metrics.items():

        print(f"{key}: {value}")

    print("\nSHAP analysis completed successfully.")

    print("Reports saved to:", REPORT_DIR)


if __name__ == "__main__":

    main()
