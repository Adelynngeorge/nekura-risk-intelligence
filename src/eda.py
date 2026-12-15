
from pathlib import Path
import sqlite3
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "database/risk_intelligence.db"
REPORT_DIR = BASE_DIR / "reports/eda"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Nekura brand colors
PRIMARY = "#8BA6A0"
BACKGROUND = "#FAF9F6"
TEXT = "#414B50"
FRAUD = "#C68F91"

sns.set_theme(
    style="whitegrid",
    rc={
        "figure.facecolor": BACKGROUND,
        "axes.facecolor": BACKGROUND,
        "axes.labelcolor": TEXT,
        "text.color": TEXT
    }
)


def load_data():
    print("Loading financial database...")

    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query(
            "SELECT * FROM transactions",
            conn
        )

    return df


def financial_summary(df):
    print("\nFINANCIAL RISK SUMMARY")
    print("-" * 60)

    fraud = df[df["Class"] == 1]
    legitimate = df[df["Class"] == 0]

    print(f"Total transactions: {len(df):,}")
    print(f"Legitimate transactions: {len(legitimate):,}")
    print(f"Fraudulent transactions: {len(fraud):,}")
    print(f"Fraud rate: {df['Class'].mean() * 100:.4f}%")

    print(f"\nTotal transaction value: ${df['Amount'].sum():,.2f}")
    print(f"Fraud exposure: ${fraud['Amount'].sum():,.2f}")
    print(f"Average fraud amount: ${fraud['Amount'].mean():,.2f}")
    print(f"Average legitimate amount: ${legitimate['Amount'].mean():,.2f}")

    print(f"Maximum fraudulent transaction: ${fraud['Amount'].max():,.2f}")

    exposure_rate = (
        fraud["Amount"].sum() /
        df["Amount"].sum()
    ) * 100

    print(f"Fraud exposure percentage: {exposure_rate:.4f}%")


def class_distribution(df):
    counts = df["Class"].value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(
        ["Legitimate", "Fraudulent"],
        counts.values,
        color=[PRIMARY, FRAUD]
    )

    ax.set_yscale("log")
    ax.set_title("Transaction Classification")
    ax.set_ylabel("Transaction Count (Log Scale)")

    for i, value in enumerate(counts.values):
        ax.text(
            i,
            value * 1.1,
            f"{value:,}",
            ha="center"
        )

    fig.tight_layout()
    fig.savefig(
        REPORT_DIR / "class_distribution.png",
        dpi=200
    )
    plt.close(fig)


def amount_distribution(df):
    fig, ax = plt.subplots(figsize=(10, 6))

    sns.boxplot(
        data=df,
        x="transaction_status",
        y="Amount",
        hue="transaction_status",
        palette={
            "Legitimate": PRIMARY,
            "Fraudulent": FRAUD
        },
        showfliers=False,
        legend=False,
        ax=ax
    )

    ax.set_title("Transaction Amount Comparison")
    ax.set_xlabel("Transaction Classification")
    ax.set_ylabel("Transaction Amount ($)")

    fig.tight_layout()
    fig.savefig(
        REPORT_DIR / "amount_distribution.png",
        dpi=200
    )
    plt.close(fig)


def fraud_over_time(df):
    hourly = (
        df.groupby("hour_bucket")
        .agg(
            total_transactions=("Class", "size"),
            fraud_transactions=("Class", "sum")
        )
        .reset_index()
    )

    hourly["fraud_rate"] = (
        hourly["fraud_transactions"] /
        hourly["total_transactions"]
    ) * 100

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(
        hourly["hour_bucket"],
        hourly["fraud_transactions"],
        color=FRAUD,
        linewidth=2
    )

    ax.fill_between(
        hourly["hour_bucket"],
        hourly["fraud_transactions"],
        color=FRAUD,
        alpha=0.2
    )

    ax.set_title("Fraudulent Transactions Over Time")
    ax.set_xlabel("Elapsed Hour")
    ax.set_ylabel("Fraudulent Transactions")

    fig.tight_layout()
    fig.savefig(
        REPORT_DIR / "fraud_over_time.png",
        dpi=200
    )
    plt.close(fig)

    hourly.to_csv(
        REPORT_DIR / "hourly_fraud_analysis.csv",
        index=False
    )


def feature_correlation(df):
    features = [
        "Time",
        "Amount",
        *[f"V{i}" for i in range(1, 29)],
        "Class"
    ]

    correlations = (
        df[features]
        .corr()["Class"]
        .drop("Class")
    )

    strongest = (
        correlations
        .abs()
        .nlargest(15)
        .index
    )

    selected = correlations.loc[strongest].sort_values()

    fig, ax = plt.subplots(figsize=(10, 7))

    colors = [
        FRAUD if value < 0 else PRIMARY
        for value in selected
    ]

    ax.barh(
        selected.index,
        selected.values,
        color=colors
    )

    ax.set_title("Top Feature Correlations with Fraud")
    ax.set_xlabel("Pearson Correlation")

    fig.tight_layout()
    fig.savefig(
        REPORT_DIR / "feature_correlation.png",
        dpi=200
    )
    plt.close(fig)

    correlations.to_csv(
        REPORT_DIR / "feature_correlations.csv"
    )

    print("\nTOP FEATURES ASSOCIATED WITH FRAUD")
    print(selected.to_string())


def fraud_exposure_analysis(df):
    fraud = df[df["Class"] == 1].copy()

    top_transactions = fraud.nlargest(
        20,
        "Amount"
    )

    top_transactions[
        [
            "transaction_id",
            "Amount",
            "elapsed_hour",
            "transaction_status"
        ]
    ].to_csv(
        REPORT_DIR / "top_fraud_transactions.csv",
        index=False
    )

    print("\nTOP FIVE FRAUDULENT TRANSACTIONS")

    print(
        top_transactions[
            ["transaction_id", "Amount"]
        ].head().to_string(index=False)
    )


def main():
    print("=" * 60)
    print("NEKURA RISK INTELLIGENCE")
    print("Exploratory Data Analysis")
    print("=" * 60)

    df = load_data()

    financial_summary(df)

    print("\nGenerating analytical reports...")

    class_distribution(df)
    amount_distribution(df)
    fraud_over_time(df)
    feature_correlation(df)
    fraud_exposure_analysis(df)

    print("\nEDA completed successfully.")
    print("Reports saved to:", REPORT_DIR)


if __name__ == "__main__":
    main()
