
from pathlib import Path
import sqlite3

BASE_DIR = Path(__file__).resolve().parent.parent

SOURCE_DB = BASE_DIR / "database/risk_intelligence.db"
DEPLOY_DB = BASE_DIR / "database/risk_deployment.db"

if not SOURCE_DB.exists():
    raise FileNotFoundError(
        f"Source database not found: {SOURCE_DB}"
    )

if DEPLOY_DB.exists():
    DEPLOY_DB.unlink()

print("=" * 60)
print("NEKURA RISK INTELLIGENCE")
print("Deployment Database Optimization")
print("=" * 60)

with sqlite3.connect(DEPLOY_DB) as conn:

    conn.execute(
        "ATTACH DATABASE ? AS source",
        (str(SOURCE_DB),)
    )

    print("\nCreating optimized transactions table...")

    conn.execute("""
        CREATE TABLE transactions AS
        SELECT
            transaction_id,
            Time,
            Amount,
            Class,
            elapsed_hour
        FROM source.transactions
    """)

    print("Copying transaction risk scores...")

    conn.execute("""
        CREATE TABLE risk_scores AS
        SELECT *
        FROM source.risk_scores
    """)

    print("Creating database indexes...")

    conn.execute("""
        CREATE UNIQUE INDEX idx_transaction_id
        ON transactions(transaction_id)
    """)

    conn.execute("""
        CREATE INDEX idx_transaction_class
        ON transactions(Class)
    """)

    conn.execute("""
        CREATE UNIQUE INDEX idx_risk_transaction_id
        ON risk_scores(transaction_id)
    """)

    conn.execute("""
        CREATE INDEX idx_risk_level
        ON risk_scores(risk_level)
    """)

    conn.execute("""
        CREATE INDEX idx_predicted_class
        ON risk_scores(predicted_class)
    """)

    for table in ["transactions", "risk_scores"]:

        original_count = conn.execute(
            f"SELECT COUNT(*) FROM source.{table}"
        ).fetchone()[0]

        deployment_count = conn.execute(
            f"SELECT COUNT(*) FROM main.{table}"
        ).fetchone()[0]

        if original_count != deployment_count:
            raise ValueError(
                f"Record count mismatch: {table}"
            )

    conn.commit()

    conn.execute("DETACH DATABASE source")

    print("Optimizing database storage...")

    conn.execute("VACUUM")

    transactions = conn.execute("""
        SELECT COUNT(*) FROM transactions
    """).fetchone()[0]

    risk_scores = conn.execute("""
        SELECT COUNT(*) FROM risk_scores
    """).fetchone()[0]

    alerts = conn.execute("""
        SELECT COUNT(*)
        FROM risk_scores
        WHERE predicted_class = 1
    """).fetchone()[0]

    integrity = conn.execute(
        "PRAGMA integrity_check"
    ).fetchone()[0]

original_size = SOURCE_DB.stat().st_size / (1024 ** 2)
deployment_size = DEPLOY_DB.stat().st_size / (1024 ** 2)

reduction = (
    (original_size - deployment_size)
    / original_size
    * 100
)

print("\n" + "=" * 60)
print("DEPLOYMENT DATABASE SUMMARY")
print("=" * 60)

print(f"Original database: {original_size:.2f} MiB")
print(f"Deployment database: {deployment_size:.2f} MiB")
print(f"Storage reduction: {reduction:.2f}%")

print(f"\nTotal transactions: {transactions:,}")
print(f"Total risk scores: {risk_scores:,}")
print(f"Fraud alerts: {alerts:,}")
print(f"Database integrity: {integrity}")

print(f"\nDatabase location: {DEPLOY_DB}")

if deployment_size < 100 and integrity == "ok":
    print("\nSUCCESS: Database meets GitHub file size limit.")
else:
    print("\nWARNING: Additional checks required.")

print("=" * 60)
