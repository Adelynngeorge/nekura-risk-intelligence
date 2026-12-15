
from pathlib import Path
from io import BytesIO
from datetime import datetime
import sqlite3
import json

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent

DB_PATH = BASE_DIR / "database/risk_deployment.db"

MODEL_DIR = BASE_DIR / "models"

PERFORMANCE_DIR = BASE_DIR / "reports/model_performance"

RISK_DIR = BASE_DIR / "reports/risk_analysis"

SHAP_DIR = BASE_DIR / "reports/explainability"


# Nekura brand colors

PRIMARY = "#8BA6A0"
BACKGROUND = "#FAF9F6"
TEXT = "#414B50"
ACCENT = "#526C65"
SIDEBAR = "#DCE5E1"
ROSE = "#C68F91"
BLUE = "#B7C9DB"
CHAMPAGNE = "#D5C8AA"


# ============================================================
# DATA LOADING
# ============================================================

def load_json(path):

    with open(path, encoding="utf-8") as file:
        return json.load(file)


def query_database(query):

    with sqlite3.connect(
        f"{DB_PATH.as_uri()}?mode=ro",
        uri=True
    ) as conn:

        return pd.read_sql_query(query, conn)


# ============================================================
# REPORT DATA COLLECTION
# ============================================================

def collect_report_data():

    metadata = load_json(
        MODEL_DIR / "model_metadata.json"
    )

    exposure = load_json(
        PERFORMANCE_DIR / "financial_exposure.json"
    )

    comparison = pd.read_csv(
        PERFORMANCE_DIR / "model_comparison.csv"
    )

    shap_importance = pd.read_csv(
        SHAP_DIR / "shap_feature_importance.csv"
    )

    summary = query_database("""
        SELECT
            COUNT(*) AS total_transactions,
            SUM(Amount) AS total_transaction_value,
            SUM(Class) AS known_fraud_cases,
            AVG(Amount) AS average_transaction_amount,
            SUM(
                CASE WHEN Class = 1
                THEN Amount ELSE 0 END
            ) AS known_fraud_value
        FROM transactions
    """).iloc[0]

    risk_distribution = query_database("""
        SELECT
            risk_level,
            COUNT(*) AS transaction_count,
            SUM(transaction_amount) AS total_value,
            AVG(risk_score) AS average_risk_score,
            SUM(actual_class) AS known_fraud_cases
        FROM risk_scores
        GROUP BY risk_level
        ORDER BY CASE risk_level
            WHEN 'Critical' THEN 1
            WHEN 'High' THEN 2
            WHEN 'Moderate' THEN 3
            ELSE 4
        END
    """)

    alerts = query_database("""
        SELECT
            transaction_id,
            transaction_amount,
            risk_score,
            risk_level,
            investigation_priority,
            recommended_action,
            alert_status
        FROM risk_scores
        WHERE predicted_class = 1
        ORDER BY model_score DESC,
                 transaction_amount DESC
    """)

    fraud_analysis = query_database("""
        SELECT
            CAST(elapsed_hour AS INTEGER)
                AS elapsed_hour,
            COUNT(*) AS transaction_count,
            SUM(Class) AS fraud_cases,
            SUM(Amount) AS total_value,
            SUM(
                CASE WHEN Class = 1
                THEN Amount ELSE 0 END
            ) AS fraud_value
        FROM transactions
        GROUP BY CAST(elapsed_hour AS INTEGER)
        ORDER BY elapsed_hour
    """)

    fraud_analysis["fraud_rate"] = (
        fraud_analysis["fraud_cases"]
        / fraud_analysis["transaction_count"]
    )

    executive = pd.DataFrame({

        "Metric": [

            "Report Generated",
            "Total Historical Transactions",
            "Total Transaction Value",
            "Known Fraud Cases",
            "Historical Fraud Rate",
            "Known Fraud Value",
            "Historical Risk Alerts",
            "Critical Risk Transactions",
            "Flagged Transaction Value",
            "Selected Model",
            "Test Precision",
            "Test Recall",
            "Test ROC-AUC",
            "Test Average Precision",
            "Detected Test Fraud Value",
            "Missed Test Fraud Value"

        ],

        "Value": [

            datetime.now().strftime("%Y-%m-%d %H:%M"),

            int(summary["total_transactions"]),

            round(summary["total_transaction_value"], 2),

            int(summary["known_fraud_cases"]),

            f"{summary['known_fraud_cases'] / summary['total_transactions']:.4%}",

            round(summary["known_fraud_value"], 2),

            len(alerts),

            int(
                (alerts["risk_level"] == "Critical").sum()
            ),

            round(alerts["transaction_amount"].sum(), 2),

            metadata["best_model"],

            f"{metadata['test_metrics']['precision']:.2%}",

            f"{metadata['test_metrics']['recall']:.2%}",

            round(metadata["test_metrics"]["roc_auc"], 4),

            round(
                metadata["test_metrics"]["average_precision"],
                4
            ),

            exposure["detected_fraud_amount"],

            exposure["missed_fraud_amount"]

        ]

    })

    test_performance = pd.DataFrame(

        list(metadata["test_metrics"].items()),

        columns=["Metric", "Value"]

    )

    financial_exposure = pd.DataFrame(

        list(exposure.items()),

        columns=["Metric", "Value"]

    )

    methodology = pd.DataFrame({

        "Topic": [

            "Dataset",
            "Historical Risk Scores",
            "Model Evaluation",
            "Risk Score Interpretation",
            "Financial Exposure",
            "SHAP Interpretation",
            "Transaction Time",
            "Currency",
            "Investigation Decisions"

        ],

        "Description": [

            "Historical anonymized credit card fraud dataset.",

            "Historical scoring includes training transactions "
            "and is not independent test performance.",

            "Models selected using validation Average Precision "
            "and evaluated on a held-out random test split.",

            "Risk scores are uncalibrated model scores. "
            "Risk bands are illustrative.",

            "Detected fraud value does not represent "
            "actual financial savings.",

            "V1-V28 are anonymized PCA components. "
            "SHAP explains model behavior, not causality.",

            "Elapsed hours are relative to the first transaction.",

            "Amounts are reported in original dataset units.",

            "Flagged transactions require human review."

        ]

    })

    return {

        "Executive Summary": executive,

        "Fraud Analysis": fraud_analysis,

        "Risk Distribution": risk_distribution,

        "Investigation Queue": alerts,

        "Model Comparison": comparison,

        "Test Performance": test_performance,

        "Financial Exposure": financial_exposure,

        "SHAP Analysis": shap_importance,

        "Methodology": methodology

    }


# ============================================================
# EXCEL REPORT GENERATION
# ============================================================

def generate_excel_report():

    report_data = collect_report_data()

    output = BytesIO()

    with pd.ExcelWriter(

        output,

        engine="xlsxwriter",

        engine_kwargs={
            "options": {
                "strings_to_formulas": False,
                "strings_to_urls": False
            }
        }

    ) as writer:

        workbook = writer.book

        title_format = workbook.add_format({

            "bold": True,
            "font_size": 20,
            "font_color": TEXT,
            "bg_color": SIDEBAR,
            "valign": "vcenter"

        })

        subtitle_format = workbook.add_format({

            "italic": True,
            "font_color": ACCENT,
            "font_size": 11

        })

        header_format = workbook.add_format({

            "bold": True,
            "font_color": "#FFFFFF",
            "bg_color": ACCENT,
            "border": 1,
            "border_color": ACCENT,
            "text_wrap": True,
            "valign": "vcenter"

        })

        number_format = workbook.add_format({

            "num_format": "#,##0.00",
            "font_color": TEXT

        })

        percent_format = workbook.add_format({

            "num_format": "0.00%"

        })

        critical_format = workbook.add_format({

            "bg_color": "#EAD3D4",
            "font_color": "#92585C"

        })

        high_format = workbook.add_format({

            "bg_color": "#E8D4BD",
            "font_color": TEXT

        })

        moderate_format = workbook.add_format({

            "bg_color": CHAMPAGNE,
            "font_color": TEXT

        })

        low_format = workbook.add_format({

            "bg_color": SIDEBAR,
            "font_color": ACCENT

        })

        for sheet_name, dataframe in report_data.items():

            dataframe.to_excel(

                writer,

                sheet_name=sheet_name,

                startrow=4,

                index=False

            )

            worksheet = writer.sheets[sheet_name]

            worksheet.hide_gridlines(2)

            worksheet.set_tab_color(PRIMARY)

            worksheet.set_row(0, 35)

            worksheet.merge_range(

                0, 0, 0,

                max(len(dataframe.columns) - 1, 1),

                f"NEKURA | {sheet_name.upper()}",

                title_format

            )

            worksheet.write(

                2, 0,

                "Nekura Risk Intelligence | Financial Analytics",

                subtitle_format

            )

            worksheet.set_row(4, 30)

            for col_index, column in enumerate(
                dataframe.columns
            ):

                worksheet.write(

                    4,

                    col_index,

                    column.replace("_", " ").title(),

                    header_format

                )

                max_length = max(

                    len(str(column)),

                    dataframe[column]
                    .astype(str)
                    .map(len)
                    .max()
                    if not dataframe.empty
                    else 0

                )

                width = min(
                    max(max_length + 3, 16),
                    55
                )

                worksheet.set_column(

                    col_index,

                    col_index,

                    width

                )

                if (
                    "amount" in column.lower()
                    or "value" in column.lower()
                ) and pd.api.types.is_numeric_dtype(
                    dataframe[column]
                ):

                    worksheet.set_column(

                        col_index,
                        col_index,
                        width,
                        number_format

                    )

                if column == "fraud_rate":

                    worksheet.set_column(

                        col_index,
                        col_index,
                        width,
                        percent_format

                    )

            worksheet.freeze_panes(5, 0)

            if not dataframe.empty:

                worksheet.autofilter(

                    4, 0,

                    4 + len(dataframe),

                    len(dataframe.columns) - 1

                )

            if (
                "risk_level" in dataframe.columns
                and not dataframe.empty
            ):

                risk_column = dataframe.columns.get_loc(
                    "risk_level"
                )

                for level, formatting in [

                    ("Critical", critical_format),

                    ("High", high_format),

                    ("Moderate", moderate_format),

                    ("Low", low_format)

                ]:

                    worksheet.conditional_format(

                        5,

                        risk_column,

                        4 + len(dataframe),

                        risk_column,

                        {

                            "type": "text",

                            "criteria": "containing",

                            "value": level,

                            "format": formatting

                        }

                    )

        # ====================================================
        # RISK DISTRIBUTION CHART
        # ====================================================

        risk_sheet = writer.sheets["Risk Distribution"]

        risk_count = len(
            report_data["Risk Distribution"]
        )

        risk_chart = workbook.add_chart({

            "type": "column"

        })

        risk_chart.add_series({

            "name": "Risk Distribution",

            "categories": [
                "Risk Distribution", 5, 0,
                4 + risk_count, 0
            ],

            "values": [
                "Risk Distribution", 5, 1,
                4 + risk_count, 1
            ],

            "fill": {"color": PRIMARY},

            "border": {"none": True}

        })

        risk_chart.set_title({

            "name": "Transaction Risk Distribution"

        })

        risk_chart.set_y_axis({

            "name": "Transactions",
            "log_base": 10

        })

        risk_chart.set_legend({"none": True})

        risk_sheet.insert_chart("H6", risk_chart)

        # ====================================================
        # MODEL COMPARISON CHART
        # ====================================================

        comparison = report_data["Model Comparison"]

        model_chart = workbook.add_chart({

            "type": "column"

        })

        model_col = comparison.columns.get_loc("model")

        for metric, color in [

            ("precision", PRIMARY),

            ("recall", BLUE),

            ("average_precision", ROSE)

        ]:

            metric_col = comparison.columns.get_loc(
                metric
            )

            model_chart.add_series({

                "name": metric.replace("_", " ").title(),

                "categories": [
                    "Model Comparison", 5, model_col,
                    4 + len(comparison), model_col
                ],

                "values": [
                    "Model Comparison", 5, metric_col,
                    4 + len(comparison), metric_col
                ],

                "fill": {"color": color},

                "border": {"none": True}

            })

        model_chart.set_title({

            "name": "Validation Model Performance"

        })

        model_chart.set_y_axis({

            "min": 0,
            "max": 1

        })

        model_chart.set_legend({

            "position": "bottom"

        })

        writer.sheets["Model Comparison"].insert_chart(

            "B12",

            model_chart

        )

        # ====================================================
        # SHAP FEATURE IMPORTANCE CHART
        # ====================================================

        shap_chart = workbook.add_chart({

            "type": "bar"

        })

        shap_count = min(

            10,

            len(report_data["SHAP Analysis"])

        )

        shap_chart.add_series({

            "name": "Mean Absolute SHAP",

            "categories": [
                "SHAP Analysis", 5, 0,
                4 + shap_count, 0
            ],

            "values": [
                "SHAP Analysis", 5, 1,
                4 + shap_count, 1
            ],

            "fill": {"color": PRIMARY},

            "border": {"none": True}

        })

        shap_chart.set_title({

            "name": "Top 10 Model Features"

        })

        shap_chart.set_y_axis({

            "reverse": True

        })

        shap_chart.set_legend({"none": True})

        writer.sheets["SHAP Analysis"].insert_chart(

            "E6",

            shap_chart

        )

        workbook.set_properties({

            "title": "Nekura Risk Intelligence Report",

            "subject": "Financial Risk and Fraud Analytics",

            "author": "Nekura Risk Intelligence",

            "comments": "Historical analytics demonstration"

        })

    output.seek(0)

    return output.getvalue()


# ============================================================
# STANDALONE REPORT GENERATION
# ============================================================

if __name__ == "__main__":

    print("=" * 60)

    print("NEKURA RISK INTELLIGENCE")

    print("Enterprise Excel Reporting Engine")

    print("=" * 60)

    output_directory = (

        BASE_DIR / "reports/executive_reports"

    )

    output_directory.mkdir(

        parents=True,

        exist_ok=True

    )

    report_path = (

        output_directory /

        "Nekura_Risk_Intelligence_Report.xlsx"

    )

    report_path.write_bytes(

        generate_excel_report()

    )

    print("Excel report generated successfully.")

    print(f"Report location: {report_path}")

    print(
        f"File size: {report_path.stat().st_size:,} bytes"
    )
