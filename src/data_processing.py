
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DATA = BASE_DIR / "data/raw/creditcard.csv"
PROCESSED_DATA = BASE_DIR / "data/processed/transactions.csv"


def load_data():
    print("Loading financial transactions...")
    return pd.read_csv(RAW_DATA)


def inspect_data(df):
    print("=" * 60)
    print("NEKURA RISK INTELLIGENCE")
    print("Financial Data Processing Pipeline")
    print("=" * 60)

    print("\nDataset dimensions:", df.shape)
    print("Missing values:", df.isnull().sum().sum())
    print("Duplicate records:", df.duplicated().sum())

    print("\nTransaction classification:")
    print(df["Class"].value_counts())

    print(f"\nFraud rate: {df['Class'].mean() * 100:.4f}%")
    print(f"Total transaction value: {df['Amount'].sum():,.2f}")
    print(f"Average transaction value: {df['Amount'].mean():,.2f}")


def clean_data(df):
    df = df.copy()

    if df.isnull().any().any():
        raise ValueError("Missing values detected.")

    if not df["Class"].isin([0, 1]).all():
        raise ValueError("Invalid transaction classification.")

    if (df["Amount"] < 0).any():
        raise ValueError("Invalid transaction amount.")

    # Identify duplicate transactions
    df["is_duplicate"] = df.duplicated(keep=False)

    # Create unique transaction IDs
    df.insert(0, "transaction_id", range(1, len(df) + 1))

    # Feature engineering
    df["elapsed_hour"] = df["Time"] / 3600
    df["hour_bucket"] = (df["Time"] // 3600).astype(int)

    df["transaction_status"] = df["Class"].map({
        0: "Legitimate",
        1: "Fraudulent"
    })

    return df


def save_data(df):
    PROCESSED_DATA.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(PROCESSED_DATA, index=False)

    print("\nProcessed dataset saved successfully.")
    print("File:", PROCESSED_DATA)
    print("Final dimensions:", df.shape)


def main():
    df = load_data()
    inspect_data(df)
    df = clean_data(df)
    save_data(df)

    print("\nData processing completed successfully.")


if __name__ == "__main__":
    main()
