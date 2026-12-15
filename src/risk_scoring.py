
from pathlib import Path
import sqlite3
import json
import joblib
import numpy as np
import pandas as pd


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DB_PATH = BASE_DIR / "database/risk_intelligence.db"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports/risk_analysis"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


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
    print("Detection threshold:", metadata["threshold"])

    return model, metadata


def load_transactions():

    print("\nLoading financial transactions...")

    with sqlite3.connect(DB_PATH) as conn:

        df = pd.read_sql_query(
            "SELECT * FROM transactions",
            conn
        )

    print(f"Transactions loaded: {len(df):,}")

    return df


def classify_risk(scores, threshold):

    return np.select(
        [
            scores >= max(0.75, threshold),
            scores >= threshold,
            scores >= min(0.10, threshold)
        ],
        [
            "Critical",
            "High",
            "Moderate"
        ],
        default="Low"
    )


def generate_risk_scores(df, model, metadata):

    print("\nGenerating transaction risk scores...")

    features = metadata["features"]
    threshold = metadata["threshold"]

    missing_features = [
        feature for feature in features
        if feature not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing model features: {missing_features}"
        )

    X = df[features]

    scores = model.predict_proba(X)[:, 1]

    risk_df = pd.DataFrame({

        "transaction_id": df["transaction_id"],

        "transaction_amount": df["Amount"],

        "elapsed_hour": df["elapsed_hour"],

        "actual_class": df["Class"],

        "model_score": scores,

        "risk_score": scores * 100,

        "predicted_class": (
            scores >= threshold
        ).astype(int),

        "risk_level": classify_risk(
            scores,
            threshold
        )
    })

    risk_df["risk_score"] = (
        risk_df["risk_score"].round(4)
    )

    risk_df["investigation_priority"] = (
        risk_df["risk_level"].map({

            "Critical": "Priority 1",
            "High": "Priority 2",
            "Moderate": "Priority 3",
            "Low": "Priority 4"
        })
    )

    risk_df["recommended_action"] = (
        risk_df["risk_level"].map({

            "Critical": "Urgent investigation",
            "High": "Prioritized manual review",
            "Moderate": "Additional monitoring",
            "Low": "Routine monitoring"
        })
    )

    risk_df["alert_status"] = np.where(

        risk_df["predicted_class"] == 1,

        "Review Required",

        "Monitoring"
    )

    return risk_df


def generate_risk_summary(risk_df):

    print("\nRISK DISTRIBUTION")
    print("-" * 60)

    summary = (
        risk_df.groupby("risk_level")
        .agg(

            transaction_count=(
                "transaction_id", "count"
            ),

            total_transaction_value=(
                "transaction_amount", "sum"
            ),

            average_risk_score=(
                "risk_score", "mean"
            ),

            known_fraud_transactions=(
                "actual_class", "sum"
            )

        )
        .reindex(
            ["Critical", "High", "Moderate", "Low"]
        )
        .fillna(0)
        .reset_index()
    )

    summary["transaction_percentage"] = (

        summary["transaction_count"]
        / len(risk_df)
        * 100
    )

    summary = summary.round(4)

    print(summary.to_string(index=False))

    summary.to_csv(

        REPORT_DIR / "risk_summary.csv",

        index=False
    )

    return summary


def generate_alerts(risk_df):

    alerts = risk_df[

        risk_df["predicted_class"] == 1

    ].copy()

    alerts = alerts.sort_values(

        ["model_score", "transaction_amount"],

        ascending=[False, False]
    )

    alerts.to_csv(

        REPORT_DIR / "fraud_alerts.csv",

        index=False
    )

    print("\nFRAUD ALERT SUMMARY")
    print("-" * 60)

    print(f"Total alerts: {len(alerts):,}")

    print(
        f"Critical risk alerts: "
        f"{(alerts['risk_level'] == 'Critical').sum():,}"
    )

    print(
        f"High risk alerts: "
        f"{(alerts['risk_level'] == 'High').sum():,}"
    )

    print(
        f"Flagged transaction value: "
        f"{alerts['transaction_amount'].sum():,.2f}"
    )

    print("\nTOP 10 PRIORITIZED ALERTS")

    print(

        alerts[[
            "transaction_id",
            "transaction_amount",
            "risk_score",
            "risk_level",
            "investigation_priority"
        ]].head(10).to_string(index=False)
    )

    return alerts


def save_to_database(risk_df):

    print("\nSaving risk intelligence to SQLite...")

    with sqlite3.connect(DB_PATH) as conn:

        risk_df.to_sql(

            "risk_scores",

            conn,

            if_exists="replace",

            index=False,

            chunksize=5000
        )

        conn.execute("""
            CREATE UNIQUE INDEX IF NOT EXISTS
            idx_risk_transaction_id
            ON risk_scores(transaction_id)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_risk_level
            ON risk_scores(risk_level)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_risk_score
            ON risk_scores(risk_score)
        """)

        conn.commit()

    print("Risk scores saved successfully.")


def save_risk_metrics(risk_df, alerts, metadata):

    metrics = {

        "model": metadata["best_model"],

        "detection_threshold": metadata["threshold"],

        "evaluation_scope": "Historical full-dataset scoring",

        "total_scored_transactions": int(len(risk_df)),

        "total_alerts": int(len(alerts)),

        "critical_risk_transactions": int(
            (risk_df["risk_level"] == "Critical").sum()
        ),

        "high_risk_transactions": int(
            (risk_df["risk_level"] == "High").sum()
        ),

        "moderate_risk_transactions": int(
            (risk_df["risk_level"] == "Moderate").sum()
        ),

        "low_risk_transactions": int(
            (risk_df["risk_level"] == "Low").sum()
        ),

        "flagged_transaction_value": float(
            alerts["transaction_amount"].sum()
        ),

        "average_risk_score": float(
            risk_df["risk_score"].mean()
        ),

        "alert_rate": float(
            len(alerts) / len(risk_df) * 100
        )
    }

    with open(

        REPORT_DIR / "risk_metrics.json",

        "w"

    ) as file:

        json.dump(metrics, file, indent=4)

    return metrics


def main():

    print("=" * 60)
    print("NEKURA RISK INTELLIGENCE")
    print("Automated Financial Risk Scoring Engine")
    print("=" * 60)

    model, metadata = load_model()

    df = load_transactions()

    risk_df = generate_risk_scores(
        df,
        model,
        metadata
    )

    risk_df.to_csv(

        REPORT_DIR / "transaction_risk_scores.csv",

        index=False
    )

    generate_risk_summary(risk_df)

    alerts = generate_alerts(risk_df)

    save_to_database(risk_df)

    metrics = save_risk_metrics(
        risk_df,
        alerts,
        metadata
    )

    print("\nFINAL RISK INTELLIGENCE METRICS")
    print("-" * 60)

    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("\nRisk scoring completed successfully.")

    print("Reports saved to:", REPORT_DIR)


if __name__ == "__main__":

    main()
