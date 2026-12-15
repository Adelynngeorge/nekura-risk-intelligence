
from pathlib import Path
import json
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
    average_precision_score,
    roc_auc_score
)


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports/model_performance"
OUTPUT_DIR = REPORT_DIR / "visualizations"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Nekura brand palette
PRIMARY = "#8BA6A0"
BACKGROUND = "#FAF9F6"
TEXT = "#414B50"
BLUE = "#B7C9DB"
LAVENDER = "#D8CDE3"
ROSE = "#C68F91"
EUCALYPTUS = "#DCE5E1"

sns.set_theme(
    style="whitegrid",
    rc={
        "figure.facecolor": BACKGROUND,
        "axes.facecolor": BACKGROUND,
        "axes.labelcolor": TEXT,
        "text.color": TEXT
    }
)


def load_results():

    comparison = pd.read_csv(
        REPORT_DIR / "model_comparison.csv"
    )

    predictions = pd.read_csv(
        REPORT_DIR / "test_predictions.csv"
    )

    with open(
        MODEL_DIR / "model_metadata.json"
    ) as file:
        metadata = json.load(file)

    return comparison, predictions, metadata


def plot_model_comparison(comparison):

    metrics = [
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
        "average_precision"
    ]

    fig, ax = plt.subplots(figsize=(13, 7))

    comparison.set_index("model")[metrics].plot(
        kind="bar",
        color=[
            PRIMARY,
            BLUE,
            LAVENDER,
            ROSE,
            EUCALYPTUS
        ],
        ax=ax
    )

    ax.set_title(
        "Machine Learning Model Comparison - Validation"
    )

    ax.set_ylabel("Performance Score")
    ax.set_xlabel("")
    ax.set_ylim(0, 1.05)

    plt.xticks(rotation=0)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "model_comparison.png",
        dpi=200
    )

    plt.close(fig)


def plot_confusion_matrix(predictions):

    matrix = confusion_matrix(
        predictions["actual_class"],
        predictions["predicted_class"],
        labels=[0, 1]
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    sns.heatmap(
        matrix,
        annot=True,
        fmt=",d",
        cmap=sns.light_palette(
            PRIMARY,
            as_cmap=True
        ),
        cbar=False,
        xticklabels=[
            "Legitimate",
            "Fraudulent"
        ],
        yticklabels=[
            "Legitimate",
            "Fraudulent"
        ],
        ax=ax
    )

    ax.set_title("Fraud Detection Confusion Matrix")
    ax.set_xlabel("Predicted Classification")
    ax.set_ylabel("Actual Classification")

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "confusion_matrix.png",
        dpi=200
    )

    plt.close(fig)


def plot_precision_recall(predictions):

    y_true = predictions["actual_class"]
    scores = predictions["model_score"]

    precision, recall, _ = precision_recall_curve(
        y_true,
        scores
    )

    ap = average_precision_score(
        y_true,
        scores
    )

    baseline = y_true.mean()

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.plot(
        recall,
        precision,
        color=PRIMARY,
        linewidth=2.5,
        label=f"Average Precision = {ap:.4f}"
    )

    ax.axhline(
        baseline,
        color=ROSE,
        linestyle="--",
        label=f"Baseline = {baseline:.4f}"
    )

    ax.set_title("Precision-Recall Curve")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "precision_recall_curve.png",
        dpi=200
    )

    plt.close(fig)


def plot_roc_curve(predictions):

    y_true = predictions["actual_class"]
    scores = predictions["model_score"]

    fpr, tpr, _ = roc_curve(
        y_true,
        scores
    )

    auc = roc_auc_score(
        y_true,
        scores
    )

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.plot(
        fpr,
        tpr,
        color=PRIMARY,
        linewidth=2.5,
        label=f"ROC-AUC = {auc:.4f}"
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color=ROSE,
        label="Random Classifier"
    )

    ax.set_title("Receiver Operating Characteristic")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "roc_curve.png",
        dpi=200
    )

    plt.close(fig)


def analyze_financial_exposure(predictions):

    detected = predictions[
        (predictions["actual_class"] == 1) &
        (predictions["predicted_class"] == 1)
    ]

    missed = predictions[
        (predictions["actual_class"] == 1) &
        (predictions["predicted_class"] == 0)
    ]

    false_alerts = predictions[
        (predictions["actual_class"] == 0) &
        (predictions["predicted_class"] == 1)
    ]

    detected_amount = float(
        detected["Amount"].sum()
    )

    missed_amount = float(
        missed["Amount"].sum()
    )

    false_alert_amount = float(
        false_alerts["Amount"].sum()
    )

    total_fraud_amount = (
        detected_amount + missed_amount
    )

    exposure_detection_rate = (
        detected_amount / total_fraud_amount * 100
        if total_fraud_amount > 0
        else 0
    )

    summary = {
        "detected_fraud_transactions": len(detected),
        "missed_fraud_transactions": len(missed),
        "false_alerts": len(false_alerts),
        "detected_fraud_amount": detected_amount,
        "missed_fraud_amount": missed_amount,
        "false_alert_amount": false_alert_amount,
        "total_fraud_amount": total_fraud_amount,
        "exposure_detection_rate": exposure_detection_rate
    }

    with open(
        REPORT_DIR / "financial_exposure.json",
        "w"
    ) as file:
        json.dump(summary, file, indent=4)

    pd.DataFrame([summary]).to_csv(
        REPORT_DIR / "financial_exposure.csv",
        index=False
    )

    fig, ax = plt.subplots(figsize=(9, 6))

    bars = ax.bar(
        ["Detected Fraud", "Missed Fraud"],
        [detected_amount, missed_amount],
        color=[PRIMARY, ROSE]
    )

    ax.bar_label(
        bars,
        labels=[
            f"{detected_amount:,.2f}",
            f"{missed_amount:,.2f}"
        ],
        padding=5
    )

    ax.set_title("Fraudulent Transaction Value Analysis")
    ax.set_ylabel("Transaction Amount")
    ax.margins(y=0.15)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "financial_exposure.png",
        dpi=200
    )

    plt.close(fig)

    print("\nFINANCIAL EXPOSURE ANALYSIS")
    print("-" * 60)

    print(
        f"Detected fraud transactions: "
        f"{len(detected):,}"
    )

    print(
        f"Missed fraud transactions: "
        f"{len(missed):,}"
    )

    print(
        f"Detected fraud amount: "
        f"{detected_amount:,.2f}"
    )

    print(
        f"Missed fraud amount: "
        f"{missed_amount:,.2f}"
    )

    print(
        f"False alert amount: "
        f"{false_alert_amount:,.2f}"
    )

    print(
        f"Fraud exposure detection rate: "
        f"{exposure_detection_rate:.2f}%"
    )

    return summary


def main():

    print("=" * 60)
    print("NEKURA RISK INTELLIGENCE")
    print("Model Evaluation and Financial Risk Analysis")
    print("=" * 60)

    comparison, predictions, metadata = load_results()

    print(
        "\nSelected model:",
        metadata["best_model"]
    )

    print(
        "Detection threshold:",
        metadata["threshold"]
    )

    print("\nGenerating model comparison...")
    plot_model_comparison(comparison)

    print("Generating confusion matrix...")
    plot_confusion_matrix(predictions)

    print("Generating precision-recall curve...")
    plot_precision_recall(predictions)

    print("Generating ROC curve...")
    plot_roc_curve(predictions)

    print("Analyzing financial exposure...")
    analyze_financial_exposure(predictions)

    print("\nModel evaluation completed successfully.")
    print("Visualizations saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
