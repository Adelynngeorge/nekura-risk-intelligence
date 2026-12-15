# Nekura Risk Intelligence

**AI-Powered Financial Risk & Fraud Detection Platform**

## Overview

After building Nekura BI, I wanted to explore how data analytics and machine learning could solve problems in the financial industry.

I built Nekura Risk Intelligence to detect fraudulent transactions, assess financial exposure, explain model predictions, and support investigation decisions through an interactive dashboard.

## Key Features

- **Executive Dashboard:** Financial KPIs and fraud exposure analysis.
- **Fraud Intelligence:** Historical transaction and fraud pattern analysis.
- **Risk Monitoring:** Automated risk scoring and alert prioritization.
- **Investigation Center:** Transaction-level risk assessments.
- **Model Performance:** Comparison of three machine learning models.
- **Explainable AI:** SHAP-based model interpretation.
- **AI Risk Copilot:** Gemini-powered financial risk analysis.
- **Business Reports:** Automated Excel reporting.

## Project Results

| Metric | Result |
|---|---:|
| Transactions analyzed | 284,807 |
| Fraudulent transactions | 492 |
| Historical risk alerts | 482 |
| Selected model | Random Forest |
| Test precision | 88.71% |
| Test recall | 77.46% |
| Test F1-score | 82.71% |
| Test ROC-AUC | 94.70% |
| Fraud exposure detection | 62.35% |
| Database storage reduction | 65.1% |

## Technology Stack

- **Programming & Database:** Python, SQL, SQLite
- **Data Analytics:** Pandas, NumPy
- **Machine Learning:** Scikit-learn, XGBoost
- **Explainable AI:** SHAP
- **Generative AI:** Google Gemini API
- **Visualization:** Streamlit, Plotly, Matplotlib
- **Reporting:** Excel, XlsxWriter

## What I Learned

Building this project helped me develop a deeper understanding of imbalanced datasets, financial risk modeling, model evaluation, explainable AI, database optimization, and integrating generative AI into analytical applications.

It also taught me how to translate machine learning results into actionable business insights rather than focusing solely on model accuracy.

## Run Locally

```bash
git clone https://github.com/Adelynngeorge/nekura-risk-intelligence.git
cd nekura-risk-intelligence
pip install -r requirements.txt
python -m streamlit run app.py
```

Configure your Gemini API key in `.streamlit/secrets.toml` to enable the AI Copilot.

## Dataset

[Credit Card Fraud Detection — Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

This is an educational portfolio project using historical anonymized transactions. Model scores are not calibrated fraud probabilities, and detected financial exposure does not represent actual financial savings.

## Author

**Adelynn George**

Business & Information Technology | Data Analytics | Business Intelligence | Artificial Intelligence

[GitHub](https://github.com/Adelynngeorge) · [LinkedIn](https://www.linkedin.com/in/adelynn-neha-george-9683a720b)

---

*Part of the Nekura Analytics Portfolio — transforming data into meaningful business intelligence.*

