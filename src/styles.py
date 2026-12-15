
import streamlit as st
import plotly.io as pio
import plotly.graph_objects as go


# Nekura enterprise color palette

PRIMARY = "#8BA6A0"
BACKGROUND = "#FAF9F6"
TEXT = "#414B50"
SIDEBAR = "#DCE5E1"
ACCENT = "#526C65"
CARD = "#FFFFFF"
BORDER = "#E2E5E1"
SECONDARY_TEXT = "#697570"

BLUE = "#B7C9DB"
LAVENDER = "#D8CDE3"
BLUSH = "#E5C9BE"
CHAMPAGNE = "#D5C8AA"
ROSE = "#C68F91"

CHART_COLORS = [
    PRIMARY,
    BLUE,
    LAVENDER,
    BLUSH,
    CHAMPAGNE,
    ROSE,
    ACCENT
]

RISK_COLORS = {
    "Low": PRIMARY,
    "Moderate": CHAMPAGNE,
    "High": "#D6AA85",
    "Critical": ROSE
}


def apply_styles():

    st.markdown(
        """
        <style>

        .stApp {
            background-color: #FAF9F6;
            color: #414B50;
        }

        [data-testid="stSidebar"] {
            background-color: #DCE5E1;
            border-right: 1px solid #E2E5E1;
        }

        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1500px;
        }

        h1, h2, h3, h4 {
            color: #414B50 !important;
            font-weight: 600 !important;
        }

        [data-testid="stMetric"] {
            background-color: #FFFFFF;
            padding: 20px;
            border: 1px solid #E2E5E1;
            border-radius: 12px;
            box-shadow: 0 2px 8px
                rgba(65, 75, 80, 0.04);
        }

        [data-testid="stMetricLabel"] {
            color: #697570;
        }

        [data-testid="stMetricValue"] {
            color: #414B50;
            font-weight: 600;
        }

        .stButton > button {
            background-color: #8BA6A0;
            color: #263C35;
            border: 1px solid #8BA6A0;
            border-radius: 8px;
            font-weight: 600;
        }

        .stButton > button:hover {
            background-color: #526C65;
            color: #FFFFFF;
            border-color: #526C65;
        }

        [data-testid="stDataFrame"] {
            border: 1px solid #E2E5E1;
            border-radius: 10px;
        }

        .nekura-brand {
            font-size: 30px;
            font-weight: 700;
            letter-spacing: 3px;
            color: #414B50;
        }

        .nekura-subtitle {
            font-size: 11px;
            letter-spacing: 2px;
            color: #526C65;
            margin-bottom: 25px;
        }

        .section-description {
            color: #697570;
            font-size: 14px;
            margin-bottom: 20px;
        }

        </style>
        """,
        unsafe_allow_html=True
    )


def configure_chart_theme():

    pio.templates["nekura_risk"] = go.layout.Template(

        layout=go.Layout(

            paper_bgcolor=BACKGROUND,
            plot_bgcolor=BACKGROUND,

            colorway=CHART_COLORS,

            font=dict(
                family="Arial",
                size=12,
                color=TEXT
            ),

            title=dict(
                font=dict(
                    size=18,
                    color=TEXT
                )
            ),

            xaxis=dict(
                gridcolor=BORDER,
                zerolinecolor=BORDER,
                linecolor=BORDER
            ),

            yaxis=dict(
                gridcolor=BORDER,
                zerolinecolor=BORDER,
                linecolor=BORDER
            ),

            legend=dict(
                bgcolor="rgba(0,0,0,0)"
            ),

            hoverlabel=dict(
                bgcolor=CARD,
                font_color=TEXT,
                bordercolor=BORDER
            ),

            margin=dict(
                l=40,
                r=30,
                t=60,
                b=40
            )
        )
    )

    pio.templates.default = "nekura_risk"
