
from pathlib import Path
import sqlite3
import json

import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from src.ai_copilot import generate_risk_response
from src.reporting import generate_excel_report

from src.styles import (
    apply_styles,
    configure_chart_theme,
    PRIMARY,
    BACKGROUND,
    TEXT,
    SIDEBAR,
    BLUE,
    LAVENDER,
    ROSE,
    CHAMPAGNE,
    ACCENT,
    RISK_COLORS
)


#configure Streamlit page

st.set_page_config(
    page_title="Nekura Risk Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded"
)

apply_styles()
configure_chart_theme()

BASE_DIR = Path(__file__).resolve().parent

DB_PATH = BASE_DIR / "database/risk_deployment.db"
MODEL_DIR = BASE_DIR / "models"
PERFORMANCE_DIR = BASE_DIR / "reports/model_performance"
RISK_DIR = BASE_DIR / "reports/risk_analysis"
SHAP_DIR = BASE_DIR / "reports/explainability"
VISUAL_DIR = PERFORMANCE_DIR / "visualizations"

RISK_ORDER = [
    "Critical",
    "High",
    "Moderate",
    "Low"
]


#loading the database and model
@st.cache_data
def query_database(query, params=()):

    with sqlite3.connect(
        f"{DB_PATH.as_uri()}?mode=ro",
        uri=True
    ) as conn:

        return pd.read_sql_query(
            query,
            conn,
            params=params
        )


@st.cache_data
def load_json(path):

    with open(path, encoding="utf-8") as file:

        return json.load(file)


@st.cache_data
def load_csv(path):

    return pd.read_csv(path)


def load_risk_data():

    return query_database(
        "SELECT * FROM risk_scores"
    )


def load_transactions():

    return query_database("""
        SELECT
            transaction_id,
            Time,
            Amount,
            Class,
            elapsed_hour
        FROM transactions
    """)


def load_alerts():

    return query_database("""
        SELECT *
        FROM risk_scores
        WHERE predicted_class = 1
        ORDER BY model_score DESC,
                 transaction_amount DESC
    """)


#dashboard components thats reusbale 

def render_chart(fig):

    fig.update_layout(
        template="nekura_risk",
        height=380
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        theme=None
    )


def page_header(title, description):

    st.title(title)

    st.markdown(
        f'<p class="section-description">'
        f'{description}</p>',
        unsafe_allow_html=True
    )


def display_image(path):

    if path.exists():

        st.image(
            str(path),
            use_container_width=True
        )

    else:

        st.info(
            f"Visualization not found: {path.name}"
        )


def download_csv(label, dataframe, filename):

    st.download_button(
        label=label,
        data=dataframe.to_csv(index=False),
        file_name=filename,
        mime="text/csv",
        use_container_width=True
    )


#executive overview section of the dashboard
def executive_overview():

    page_header(
        "Executive Risk Overview",
        "Financial risk monitoring, fraud intelligence "
        "and machine learning insights."
    )

    risk = load_risk_data()
    alerts = load_alerts()

    metadata = load_json(
        MODEL_DIR / "model_metadata.json"
    )

    exposure = load_json(
        PERFORMANCE_DIR / "financial_exposure.json"
    )

    test = metadata["test_metrics"]

    critical_count = int(
        (risk["risk_level"] == "Critical").sum()
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Transactions Scored",
        f"{len(risk):,}"
    )

    c2.metric(
        "Fraud Alerts",
        f"{len(alerts):,}"
    )

    c3.metric(
        "Critical Risk",
        f"{critical_count:,}"
    )

    c4.metric(
        "Flagged Transaction Value",
        f"{alerts['transaction_amount'].sum():,.2f}"
    )

    st.caption(
        "Historical scoring demonstration. "
        "Includes transactions used during model training."
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Fraud Alert Distribution")

        alert_distribution = (
            alerts.groupby("risk_level")
            .size()
            .reset_index(name="Transactions")
        )

        fig = px.pie(
            alert_distribution,
            names="risk_level",
            values="Transactions",
            hole=0.65,
            color="risk_level",
            color_discrete_map=RISK_COLORS
        )

        fig.add_annotation(
            text=f"{len(alerts):,}<br>Alerts",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(
                size=19,
                color=TEXT
            )
        )

        render_chart(fig)

    with right:

        st.subheader("Held-Out Test Performance")

        performance = pd.DataFrame({

            "Metric": [
                "Precision",
                "Recall",
                "F1 Score",
                "ROC-AUC",
                "Average Precision"
            ],

            "Score": [
                test["precision"],
                test["recall"],
                test["f1_score"],
                test["roc_auc"],
                test["average_precision"]
            ]

        })

        fig = px.bar(
            performance,
            x="Score",
            y="Metric",
            orientation="h",
            text_auto=".3f",
            color_discrete_sequence=[PRIMARY]
        )

        fig.update_xaxes(
            range=[0, 1.1]
        )

        fig.update_yaxes(
            autorange="reversed"
        )

        render_chart(fig)

    st.divider()

    st.subheader("Financial Exposure Analysis")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Detected Fraud Value",
        f"{exposure['detected_fraud_amount']:,.2f}"
    )

    c2.metric(
        "Missed Fraud Value",
        f"{exposure['missed_fraud_amount']:,.2f}"
    )

    c3.metric(
        "Value Detection Rate",
        f"{exposure['exposure_detection_rate']:.2f}%"
    )

    st.caption(
        "Financial exposure metrics are calculated "
        "from the held-out test dataset. "
        "Detected value does not represent money saved."
    )

    st.subheader("Priority Investigation Queue")

    st.dataframe(
        alerts[[
            "transaction_id",
            "transaction_amount",
            "risk_score",
            "risk_level",
            "investigation_priority"
        ]].head(10),
        use_container_width=True,
        hide_index=True
    )


#fraud intelligence section of the dashboard

def fraud_intelligence():

    page_header(
        "Fraud Intelligence",
        "Explore historical fraudulent transactions, "
        "financial exposure and transaction patterns."
    )

    df = load_transactions()

    if df.empty:

        st.warning("No transaction data available.")

        return

    fraud = df[df["Class"] == 1]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Transactions",
        f"{len(df):,}"
    )

    c2.metric(
        "Known Fraud Cases",
        f"{len(fraud):,}"
    )

    c3.metric(
        "Historical Fraud Rate",
        f"{len(fraud) / len(df) * 100:.4f}%"
    )

    c4.metric(
        "Known Fraud Value",
        f"{fraud['Amount'].sum():,.2f}"
    )

    hourly = (
        df.assign(
            hour=df["elapsed_hour"].astype(int)
        )
        .groupby("hour")
        .agg(
            transactions=("transaction_id", "count"),
            fraud_cases=("Class", "sum"),
            transaction_value=("Amount", "sum")
        )
        .reset_index()
    )

    hourly["fraud_rate"] = (
        hourly["fraud_cases"]
        / hourly["transactions"]
        * 100
    )

    st.subheader("Fraud Activity Over Elapsed Time")

    fig = px.line(
        hourly,
        x="hour",
        y="fraud_cases",
        markers=True,
        color_discrete_sequence=[ROSE],
        labels={
            "hour": "Elapsed Hour",
            "fraud_cases": "Fraudulent Cases"
        }
    )

    render_chart(fig)

    st.caption(
        "Elapsed hours represent time since the first "
        "recorded transaction, not actual clock hours."
    )

    left, right = st.columns(2)

    with left:

        st.subheader("Transaction Class Distribution")

        class_distribution = pd.DataFrame({

            "Class": [
                "Legitimate",
                "Fraudulent"
            ],

            "Transactions": [
                int((df["Class"] == 0).sum()),
                int((df["Class"] == 1).sum())
            ]

        })

        fig = px.bar(
            class_distribution,
            x="Class",
            y="Transactions",
            color="Class",
            log_y=True,
            text_auto=True,
            color_discrete_map={
                "Legitimate": PRIMARY,
                "Fraudulent": ROSE
            }
        )

        fig.update_layout(
            showlegend=False
        )

        render_chart(fig)

    with right:

        st.subheader("Fraud Transaction Amounts")

        fig = px.histogram(
            fraud,
            x="Amount",
            nbins=40,
            color_discrete_sequence=[ROSE],
            labels={
                "Amount": "Transaction Amount"
            }
        )

        render_chart(fig)

    st.subheader("Hourly Fraud Rate")

    fig = px.bar(
        hourly,
        x="hour",
        y="fraud_rate",
        color_discrete_sequence=[BLUE],
        labels={
            "hour": "Elapsed Hour",
            "fraud_rate": "Fraud Rate (%)"
        }
    )

    render_chart(fig)

    st.subheader("Largest Known Fraud Transactions")

    st.dataframe(
        fraud.sort_values(
            "Amount",
            ascending=False
        ).head(20),
        use_container_width=True,
        hide_index=True
    )

    download_csv(
        "Download Historical Fraud Analysis",
        fraud,
        "nekura_historical_fraud.csv"
    )


# ============================================================
# RISK MONITORING
# ============================================================

def risk_monitoring():

    page_header(
        "Risk Monitoring",
        "Monitor historical model scores and "
        "transaction risk classifications."
    )

    risk = load_risk_data()

    metadata = load_json(
        MODEL_DIR / "model_metadata.json"
    )

    columns = st.columns(4)

    for column, level in zip(columns, RISK_ORDER):

        count = int(
            (risk["risk_level"] == level).sum()
        )

        column.metric(
            f"{level} Risk",
            f"{count:,}"
        )

    st.caption(
        "Risk scores are uncalibrated model scores, "
        "not verified probabilities of fraud."
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Risk Level Distribution")

        distribution = (
            risk.groupby("risk_level")
            .size()
            .reindex(
                RISK_ORDER,
                fill_value=0
            )
            .reset_index(name="Transactions")
        )

        fig = px.bar(
            distribution,
            x="risk_level",
            y="Transactions",
            color="risk_level",
            color_discrete_map=RISK_COLORS,
            log_y=True,
            text_auto=True
        )

        fig.update_layout(
            showlegend=False
        )

        render_chart(fig)

    with right:

        st.subheader("Flagged Transaction Values")

        flagged = risk[
            risk["predicted_class"] == 1
        ]

        values = (
            flagged.groupby("risk_level")[
                "transaction_amount"
            ]
            .sum()
            .reset_index()
        )

        fig = px.bar(
            values,
            x="risk_level",
            y="transaction_amount",
            color="risk_level",
            color_discrete_map=RISK_COLORS
        )

        fig.update_layout(
            showlegend=False
        )

        render_chart(fig)

    st.subheader("Risk Score Distribution")

    fig = px.histogram(
        risk,
        x="risk_score",
        nbins=50,
        log_y=True,
        color_discrete_sequence=[PRIMARY]
    )

    fig.add_vline(
        x=metadata["threshold"] * 100,
        line_dash="dash",
        line_color=ROSE,
        annotation_text="Alert threshold"
    )

    render_chart(fig)

    st.subheader("Transaction Risk Explorer")

    selected_levels = st.multiselect(
        "Filter risk levels",
        RISK_ORDER,
        default=["Critical", "High"]
    )

    minimum_score = st.slider(
        "Minimum risk score",
        min_value=0.0,
        max_value=100.0,
        value=0.0
    )

    filtered = risk[
        risk["risk_level"].isin(selected_levels)
        & (risk["risk_score"] >= minimum_score)
    ]

    st.write(
        f"Matching transactions: {len(filtered):,}"
    )

    st.dataframe(
        filtered.sort_values(
            "model_score",
            ascending=False
        ).head(1000),
        use_container_width=True,
        hide_index=True
    )

    download_csv(
        "Download Filtered Risk Transactions",
        filtered,
        "nekura_filtered_risk.csv"
    )


#investagtion center section of the dashboard

def investigation_center():

    page_header(
        "Fraud Investigation Center",
        "Review prioritized alerts and "
        "investigate suspicious transactions."
    )

    alerts = load_alerts()

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Total Alerts",
        f"{len(alerts):,}"
    )

    c2.metric(
        "Priority 1 Alerts",
        f"{(alerts['risk_level'] == 'Critical').sum():,}"
    )

    c3.metric(
        "Flagged Value",
        f"{alerts['transaction_amount'].sum():,.2f}"
    )

    left, right = st.columns(2)

    with left:

        levels = st.multiselect(
            "Risk classification",
            ["Critical", "High"],
            default=["Critical", "High"]
        )

    with right:

        minimum_amount = st.number_input(
            "Minimum transaction amount",
            min_value=0.0,
            value=0.0
        )

    filtered = alerts[
        alerts["risk_level"].isin(levels)
        & (
            alerts["transaction_amount"]
            >= minimum_amount
        )
    ]

    search = st.text_input(
        "Search transaction ID"
    )

    if search.strip():

        filtered = filtered[
            filtered["transaction_id"]
            .astype(str)
            .str.contains(
                search.strip(),
                regex=False
            )
        ]

    st.dataframe(
        filtered[[
            "transaction_id",
            "transaction_amount",
            "risk_score",
            "risk_level",
            "investigation_priority",
            "recommended_action"
        ]],
        use_container_width=True,
        hide_index=True
    )

    if filtered.empty:

        st.info("No matching alerts.")

        return

    st.divider()

    st.subheader(
        "Individual Transaction Investigation"
    )

    selected_id = st.selectbox(
        "Select a transaction",
        filtered["transaction_id"].tolist()
    )

    transaction = filtered[
        filtered["transaction_id"] == selected_id
    ].iloc[0]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Transaction Amount",
        f"{transaction['transaction_amount']:,.2f}"
    )

    c2.metric(
        "Risk Score",
        f"{transaction['risk_score']:.4f}/100"
    )

    c3.metric(
        "Risk Classification",
        transaction["risk_level"]
    )

    threshold = load_json(
        MODEL_DIR / "model_metadata.json"
    )["threshold"] * 100

    fig = go.Figure(

        go.Indicator(

            mode="gauge+number",

            value=float(
                transaction["risk_score"]
            ),

            title={
                "text": "Transaction Risk Score"
            },

            gauge={

                "axis": {
                    "range": [0, 100]
                },

                "bar": {
                    "color": ACCENT
                },

                "steps": [

                    {
                        "range": [0, 10],
                        "color": RISK_COLORS["Low"]
                    },

                    {
                        "range": [10, threshold],
                        "color": RISK_COLORS["Moderate"]
                    },

                    {
                        "range": [threshold, 75],
                        "color": RISK_COLORS["High"]
                    },

                    {
                        "range": [75, 100],
                        "color": RISK_COLORS["Critical"]
                    }

                ],

                "threshold": {

                    "line": {
                        "color": TEXT,
                        "width": 3
                    },

                    "value": threshold

                }

            }

        )

    )

    render_chart(fig)

    st.write(
        "**Investigation Priority:**",
        transaction["investigation_priority"]
    )

    st.write(
        "**Recommended Action:**",
        transaction["recommended_action"]
    )

    explanation_path = (
        SHAP_DIR /
        f"transaction_{selected_id}_shap.csv"
    )

    if explanation_path.exists():

        st.subheader("SHAP Feature Contributions")

        contributions = load_csv(
            explanation_path
        ).head(10).copy()

        contributions["Direction"] = (
            contributions["shap_value"].apply(
                lambda value:
                "Increases score"
                if value > 0
                else "Decreases score"
                if value < 0
                else "Neutral"
            )
        )

        fig = px.bar(
            contributions,
            x="shap_value",
            y="feature",
            orientation="h",
            color="Direction",
            color_discrete_map={
                "Increases score": ROSE,
                "Decreases score": PRIMARY,
                "Neutral": BLUE
            }
        )

        fig.update_yaxes(
            autorange="reversed"
        )

        render_chart(fig)

    else:

        st.info(
            "A precomputed SHAP explanation is "
            "not available for this transaction."
        )

    st.caption(
        "Flagged transactions require human review. "
        "A high model score is not confirmation of fraud."
    )

    download_csv(
        "Download Investigation Queue",
        filtered,
        "nekura_investigation_queue.csv"
    )



# Peformace model 
 

def model_performance():

    page_header(
        "Machine Learning Performance",
        "Compare fraud detection models and evaluate "
        "the selected model on held-out test data."
    )

    metadata = load_json(
        MODEL_DIR / "model_metadata.json"
    )

    comparison = load_csv(
        PERFORMANCE_DIR / "model_comparison.csv"
    )

    test = metadata["test_metrics"]

    st.success(
        f"Selected Model: {metadata['best_model']}"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Test Precision",
        f"{test['precision'] * 100:.2f}%"
    )

    c2.metric(
        "Test Recall",
        f"{test['recall'] * 100:.2f}%"
    )

    c3.metric(
        "Test ROC-AUC",
        f"{test['roc_auc']:.4f}"
    )

    c4.metric(
        "Test Average Precision",
        f"{test['average_precision']:.4f}"
    )

    st.subheader("Validation Model Comparison")

    metrics = [
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
        "average_precision"
    ]

    chart_data = comparison.melt(
        id_vars="model",
        value_vars=metrics,
        var_name="Metric",
        value_name="Score"
    )

    fig = px.bar(
        chart_data,
        x="model",
        y="Score",
        color="Metric",
        barmode="group",
        color_discrete_sequence=[
            PRIMARY,
            BLUE,
            LAVENDER,
            ROSE,
            CHAMPAGNE
        ]
    )

    fig.update_yaxes(
        range=[0, 1.05]
    )

    render_chart(fig)

    st.dataframe(
        comparison[["model", *metrics]],
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Held-Out Test Confusion Matrix")

    matrix = [

        [
            test["true_negatives"],
            test["false_positives"]
        ],

        [
            test["false_negatives"],
            test["true_positives"]
        ]

    ]

    fig = px.imshow(
        matrix,
        text_auto=True,
        x=["Legitimate", "Fraudulent"],
        y=["Legitimate", "Fraudulent"],
        color_continuous_scale=[
            BACKGROUND,
            PRIMARY,
            ACCENT
        ],
        labels={
            "x": "Predicted Classification",
            "y": "Actual Classification"
        }
    )

    render_chart(fig)

    left, right = st.columns(2)

    with left:

        st.subheader("Precision-Recall Curve")

        display_image(
            VISUAL_DIR /
            "precision_recall_curve.png"
        )

    with right:

        st.subheader("ROC Curve")

        display_image(
            VISUAL_DIR /
            "roc_curve.png"
        )

    st.subheader("Financial Exposure Detection")

    display_image(
        VISUAL_DIR /
        "financial_exposure.png"
    )

    st.caption(
        "Models were selected using validation "
        "Average Precision. Final test metrics "
        "represent retrospective random-split "
        "evaluation, not production performance."
    )

    download_csv(
        "Download Model Comparison",
        comparison,
        "nekura_model_comparison.csv"
    )


#explainable AI section of the dashboard

def explainable_ai():

    page_header(
        "Explainable Artificial Intelligence",
        "Understand the numerical features that "
        "contribute to fraud detection predictions."
    )

    metrics = load_json(
        SHAP_DIR /
        "explainability_metrics.json"
    )

    importance = load_csv(
        SHAP_DIR /
        "shap_feature_importance.csv"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Most Influential Feature",
        metrics["top_feature"]
    )

    c2.metric(
        "Global Sample Size",
        metrics["global_sample_size"]
    )

    c3.metric(
        "Transactions Explained",
        metrics["transactions_explained"]
    )

    st.subheader("Global SHAP Feature Importance")

    fig = px.bar(
        importance.head(15),
        x="mean_absolute_shap",
        y="feature",
        orientation="h",
        color_discrete_sequence=[PRIMARY],
        labels={
            "mean_absolute_shap":
                "Mean Absolute SHAP Value",
            "feature":
                "Model Feature"
        }
    )

    fig.update_yaxes(
        autorange="reversed"
    )

    render_chart(fig)

    st.subheader("SHAP Summary Analysis")

    display_image(
        SHAP_DIR / "shap_summary.png"
    )

    st.divider()

    st.subheader(
        "Individual Transaction Explanations"
    )

    reports = load_json(
        SHAP_DIR /
        "investigation_explanations.json"
    )

    if not reports:

        st.info("No explanations available.")

        return

    report_lookup = {

        report["transaction_id"]: report

        for report in reports

    }

    selected_id = st.selectbox(
        "Select an explained transaction",
        list(report_lookup.keys())
    )

    report = report_lookup[selected_id]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Risk Score",
        f"{report['risk_score']:.4f}/100"
    )

    c2.metric(
        "Risk Level",
        report["risk_level"]
    )

    c3.metric(
        "Transaction Amount",
        f"{report['transaction_amount']:,.2f}"
    )

    contributions = pd.DataFrame(
        report["top_contributing_features"]
    )

    st.dataframe(
        contributions,
        use_container_width=True,
        hide_index=True
    )

    contributions["Direction"] = (
        contributions["shap_value"].apply(
            lambda value:
            "Increases score"
            if value > 0
            else "Decreases score"
            if value < 0
            else "Neutral"
        )
    )

    fig = px.bar(
        contributions,
        x="shap_value",
        y="feature",
        color="Direction",
        orientation="h",
        color_discrete_map={
            "Increases score": ROSE,
            "Decreases score": PRIMARY,
            "Neutral": BLUE
        }
    )

    fig.update_yaxes(
        autorange="reversed"
    )

    render_chart(fig)

    waterfall = (
        SHAP_DIR /
        f"transaction_{selected_id}_waterfall.png"
    )

    if waterfall.exists():

        st.subheader("SHAP Waterfall Explanation")

        display_image(waterfall)

    st.info(
        "V1–V28 are anonymized PCA components. "
        "SHAP values explain model behavior, "
        "not the causal reasons a transaction "
        "is fraudulent."
    )

    download_csv(
        "Download SHAP Feature Importance",
        importance,
        "nekura_shap_importance.csv"
    )

#Ai risk copiolt section of the dashboard

def ai_risk_copilot():

    page_header(
        "Nekura AI Risk Copilot",
        "Intelligent financial risk analysis, "
        "fraud investigation support and "
        "executive decision intelligence."
    )

    st.caption(
        "Powered by Gemini AI and Nekura's "
        "financial risk analytics engine."
    )

    try:

        api_key = st.secrets["GEMINI_API_KEY"]

        model_name = st.secrets.get(
            "GEMINI_MODEL",
            "gemini-3.5-flash-lite"
        )

    except Exception:

        st.warning(
            "Configure your Gemini API key in "
            ".streamlit/secrets.toml."
        )

        return

    if not api_key or api_key.startswith("YOUR_"):

        st.warning(
            "Please configure a valid Gemini API key."
        )

        return

    metadata = load_json(
        MODEL_DIR / "model_metadata.json"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "AI Engine",
        "Gemini"
    )

    c2.metric(
        "Risk Model",
        metadata["best_model"]
    )

    c3.metric(
        "Explainability",
        "SHAP"
    )

    st.divider()

    st.subheader("Analysis Workspace")

    alerts = load_alerts()

    transaction_options = [
        "Overall portfolio analysis"
    ] + alerts["transaction_id"].astype(str).tolist()

    selected_transaction = st.selectbox(
        "Analysis scope",
        transaction_options
    )

    transaction_id = (

        None

        if selected_transaction ==
        "Overall portfolio analysis"

        else int(selected_transaction)

    )

    if "risk_chat_history" not in st.session_state:

        st.session_state.risk_chat_history = []

    st.subheader("Suggested Questions")

    suggestions = [

        "Generate an executive financial risk summary.",

        "Which transactions should be investigated first?",

        "Why was Random Forest selected as the best model?",

        "Explain the SHAP feature importance results.",

        "Analyze detected and missed fraud exposure.",

        "What are the limitations of this fraud detection model?"

    ]

    columns = st.columns(2)

    selected_question = None

    for index, suggestion in enumerate(suggestions):

        with columns[index % 2]:

            if st.button(
                suggestion,
                key=f"risk_suggestion_{index}",
                use_container_width=True
            ):

                selected_question = suggestion

    st.divider()

    left, right = st.columns([4, 1])

    with left:

        st.subheader("AI Risk Assistant")

    with right:

        if st.button("Clear Chat"):

            st.session_state.risk_chat_history = []

            st.rerun()

    st.caption(
        "Questions and analytical summaries are sent "
        "to Gemini. Do not enter confidential information."
    )

    for message in st.session_state.risk_chat_history:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

    question = st.chat_input(
        "Ask Nekura about financial risk..."
    )

    if selected_question:

        question = selected_question

    if question:

        scoped_question = question

        if transaction_id is not None:

            scoped_question = (
                f"Transaction {transaction_id}: "
                f"{question}"
            )

        st.session_state.risk_chat_history.append({

            "role": "user",
            "content": scoped_question

        })

        with st.chat_message("user"):

            st.markdown(scoped_question)

        with st.chat_message("assistant"):

            with st.spinner(
                "Analyzing financial risk data..."
            ):

                try:

                    response = generate_risk_response(

                        question=question,

                        api_key=api_key,

                        model_name=model_name,

                        transaction_id=transaction_id

                    )

                    st.markdown(response)

                    st.session_state.risk_chat_history.append({

                        "role": "assistant",

                        "content": response

                    })

                except Exception as error:

                    st.error(
                        "Unable to generate an AI response. "
                        f"Error type: {type(error).__name__}. "
                        "Check your API configuration, "
                        "model availability and quota."
                    )

    st.caption(
        "AI-generated insights are intended for "
        "analytical demonstration and human review. "
        "Each question is analyzed independently."
    )


#enterprise business reports section of the dashboard

def business_reports():

    page_header(
        "Enterprise Business Reports",
        "Generate and download professional "
        "financial risk intelligence reports."
    )

    alerts = load_alerts()

    metadata = load_json(
        MODEL_DIR / "model_metadata.json"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Excel Worksheets",
        "9"
    )

    c2.metric(
        "Investigation Alerts",
        f"{len(alerts):,}"
    )

    c3.metric(
        "Selected Model",
        metadata["best_model"]
    )

    st.divider()

    st.subheader("Executive Excel Report")

    st.write(
        "Download a comprehensive Excel workbook "
        "containing financial risk analytics, "
        "fraud investigation alerts, machine learning "
        "performance and  AI results."
    )

    report_sections = pd.DataFrame({

        "Worksheet": [

            "Executive Summary",
            "Fraud Analysis",
            "Risk Distribution",
            "Investigation Queue",
            "Model Comparison",
            "Test Performance",
            "Financial Exposure",
            "SHAP Analysis",
            "Methodology"

        ],

        "Description": [

            "Executive financial and risk KPIs",
            "Historical fraud patterns and trends",
            "Transaction risk classifications",
            "Prioritized fraud investigation alerts",
            "Validation model comparison",
            "Held-out machine learning evaluation",
            "Detected and missed fraud value",
            "Explainable AI feature importance",
            "Analytical definitions and limitations"

        ]

    })

    st.dataframe(
        report_sections,
        use_container_width=True,
        hide_index=True
    )

    if st.button(
        "Generate Enterprise Excel Report",
        type="primary",
        use_container_width=True
    ):

        with st.spinner(
            "Preparing your financial intelligence report..."
        ):

            try:

                st.session_state.nekura_excel_report = (
                    generate_excel_report()
                )

                st.success(
                    "Your enterprise Excel report is ready."
                )

            except Exception as error:

                st.session_state.pop(
                    "nekura_excel_report",
                    None
                )

                st.error(
                    f"Report generation failed: {error}"
                )

    if "nekura_excel_report" in st.session_state:

        st.download_button(

            label="Download Excel Report",

            data=st.session_state.nekura_excel_report,

            file_name="Nekura_Risk_Intelligence_Report.xlsx",

            mime=(
                "application/vnd.openxmlformats-"
                "officedocument.spreadsheetml.sheet"
            ),

            use_container_width=True

        )

    st.divider()

    st.subheader("Individual Analytical Reports")

    st.write(
        "Download individual datasets for further "
        "financial analysis and investigation."
    )

    comparison = load_csv(
        PERFORMANCE_DIR / "model_comparison.csv"
    )

    importance = load_csv(
        SHAP_DIR / "shap_feature_importance.csv"
    )

    risk_summary = query_database("""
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

    financial_exposure = load_json(
        PERFORMANCE_DIR / "financial_exposure.json"
    )

    exposure_df = pd.DataFrame(
        list(financial_exposure.items()),
        columns=["Metric", "Value"]
    )

    test_metrics = pd.DataFrame(
        list(metadata["test_metrics"].items()),
        columns=["Metric", "Value"]
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        st.markdown("**Fraud Investigation**")

        st.caption(
            "Prioritized suspicious transactions."
        )

        download_csv(
            "Download Fraud Alerts",
            alerts,
            "nekura_fraud_alerts.csv"
        )

    with c2:

        st.markdown("**Model Performance**")

        st.caption(
            "Validation model comparison results."
        )

        download_csv(
            "Download Model Comparison",
            comparison,
            "nekura_model_comparison.csv"
        )

    with c3:

        st.markdown("**Explainable AI**")

        st.caption(
            "SHAP model feature importance."
        )

        download_csv(
            "Download SHAP Analysis",
            importance,
            "nekura_shap_analysis.csv"
        )

    c4, c5, c6 = st.columns(3)

    with c4:

        st.markdown("**Risk Distribution**")

        st.caption(
            "Historical transaction risk classifications."
        )

        download_csv(
            "Download Risk Summary",
            risk_summary,
            "nekura_risk_summary.csv"
        )

    with c5:

        st.markdown("**Financial Exposure**")

        st.caption(
            "Detected and missed test fraud value."
        )

        download_csv(
            "Download Financial Exposure",
            exposure_df,
            "nekura_financial_exposure.csv"
        )

    with c6:

        st.markdown("**Test Performance**")

        st.caption(
            "Held-out model evaluation."
        )

        download_csv(
            "Download Test Metrics",
            test_metrics,
            "nekura_test_metrics.csv"
        )

    st.divider()

    with st.expander(
        "Reporting Methodology and Limitations"
    ):

        st.markdown("""
        - Historical risk scores include training transactions.
        - Model test performance uses held-out transactions.
        - Risk scores are not calibrated fraud probabilities.
        - Flagged transactions require human investigation.
        - Detected fraud value does not represent money saved.
        - SHAP explains model behavior, not causality.
        - Financial amounts use original dataset units.
        """)

    st.caption(
        "Nekura Risk Intelligence | Enterprise Reporting "
        "| Financial Analytics and Explainable AI"
    )


#require all necessary project files are present
required_files = [

    DB_PATH,

    MODEL_DIR / "model_metadata.json",

    RISK_DIR / "risk_metrics.json",

    PERFORMANCE_DIR / "financial_exposure.json",

    PERFORMANCE_DIR / "model_comparison.csv",

    SHAP_DIR / "explainability_metrics.json",

    SHAP_DIR / "shap_feature_importance.csv",

    SHAP_DIR / "investigation_explanations.json"

]

missing_files = [

    path for path in required_files

    if not path.exists()

]

if missing_files:

    st.error(
        "Required project files are missing."
    )

    for path in missing_files:

        st.write(str(path))

    st.stop()


#sidebar navigation and branding
with st.sidebar:

    st.markdown(

        '<div class="nekura-brand">NEKURA</div>',

        unsafe_allow_html=True

    )

    st.markdown(

        '<div class="nekura-subtitle">'
        'RISK INTELLIGENCE</div>',

        unsafe_allow_html=True

    )

    st.caption("ANALYTICS WORKSPACE")

    page = st.radio(

        "Navigation",

        [

            "Executive Overview",

            "Fraud Intelligence",

            "Risk Monitoring",

            "Investigation Center",

            "Model Performance",

            "Explainable AI",

            "AI Risk Copilot",

            "Business Reports"

        ],

        label_visibility="collapsed"

    )

    st.divider()

    st.caption("MODEL INFORMATION")

    sidebar_metadata = load_json(
        MODEL_DIR / "model_metadata.json"
    )

    st.write(
        f"**{sidebar_metadata['best_model']}**"
    )

    st.caption(
        "Machine learning fraud detection"
    )

    st.divider()

    if st.button(
        "Refresh Data",
        use_container_width=True
    ):

        st.cache_data.clear()

        st.session_state.pop(
            "nekura_excel_report",
            None
        )

        st.rerun()

    st.caption(
        "Nekura Risk Intelligence | v1.0"
    )

    st.caption(
        "Historical analytics demonstration"
    )


#routing of the application pages based on sidebar selection
PAGES = {

    "Executive Overview": executive_overview,

    "Fraud Intelligence": fraud_intelligence,

    "Risk Monitoring": risk_monitoring,

    "Investigation Center": investigation_center,

    "Model Performance": model_performance,

    "Explainable AI": explainable_ai,

    "AI Risk Copilot": ai_risk_copilot,

    "Business Reports": business_reports

}

PAGES[page]()
