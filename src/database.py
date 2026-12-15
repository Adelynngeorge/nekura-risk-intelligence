
from pathlib import Path
import sqlite3
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data/processed/transactions.csv"
DB_PATH = BASE_DIR / "database/risk_intelligence.db"


def build_database():

    print("=" * 60)
    print("NEKURA RISK INTELLIGENCE")
    print("Financial Database Engineering")
    print("=" * 60)

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("\nLoading processed transactions...")
    df = pd.read_csv(DATA_PATH)

    print("Creating SQLite database...")

    with sqlite3.connect(DB_PATH) as conn:

        df.to_sql(
            "transactions",
            conn,
            if_exists="replace",
            index=False,
            chunksize=5000
        )

        print("Creating database indexes...")

        conn.execute("""
            CREATE UNIQUE INDEX IF NOT EXISTS idx_transaction_id
            ON transactions(transaction_id)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_fraud_class
            ON transactions(Class)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_transaction_time
            ON transactions(Time)
        """)

        query = """
        SELECT
            COUNT(*) AS total_transactions,
            ROUND(SUM(Amount), 2) AS total_transaction_value,
            SUM(Class) AS fraud_transactions,
            ROUND(AVG(Class) * 100, 4) AS fraud_rate,
            ROUND(AVG(Amount), 2) AS average_transaction,
            ROUND(SUM(
                CASE WHEN Class = 1
                THEN Amount ELSE 0 END
            ), 2) AS fraud_exposure
        FROM transactions
        """

        summary = pd.read_sql_query(query, conn)

        print("\nFINANCIAL DATABASE SUMMARY")
        print("-" * 60)

        for column in summary.columns:
            print(f"{column}: {summary[column].iloc[0]:,.4f}")

        conn.commit()

    print("\nDatabase created successfully.")
    print("Database location:", DB_PATH)


if __name__ == "__main__":
    build_database()
