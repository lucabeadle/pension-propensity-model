# Pension Redemption Propensity Model

Predicting which pension customers are likely to redeem (withdraw) their savings early — enabling proactive retention strategies.

## Business Context

Private pension products (PGBL/VGBL) are the core revenue driver for insurance companies. Early redemptions reduce Assets Under Management (AUM), trigger tax penalties for customers, and represent significant revenue loss.

This project builds a **machine learning model** to score each customer's redemption likelihood, allowing the commercial team to prioritize outreach and retention actions before the withdrawal happens.

> **Inspired by real-world work:** a similar model was applied at a large insurance group, contributing to significant pension revenue growth through data-driven retention strategies. All data is **100% synthetic and anonymized**.

---

## Project Structure

```
01_pension_propensity_model/
├── pension_model.py    # Full ML pipeline: EDA → Feature Engineering → Training → Insights
├── dashboard.py        # Interactive Streamlit dashboard
├── requirements.txt    # Dependencies
└── README.md
```

---

## Features (22 variables)

| Category | Variables |
|---|---|
| **Demographics** | Age, Gender, Income Bracket (SM tiers), Credit Score |
| **Contract** | Plan Type (PGBL/VGBL), Tax Regime, Fund Type, Relationship Duration |
| **Financial** | Pension Balance, Monthly Return, 12m Return, Return vs CDI |
| **Behavioral** | Contributions last 12m, Redemptions last 12m, Service Contacts, Missed Payments |
| **Engineered** | Balance/Month, Contribution Ratio, CDI Gap, Behavioral Risk Score |

---

## ML Pipeline (`pension_model.py`)

| Step | Description |
|---|---|
| **1. Data Generation** | 5,000 synthetic customers via `np.random.default_rng` with realistic distributions |
| **2. Feature Engineering** | Single `engineer_features()` function — encodes and creates all derived features, shared between training and scoring (no duplication) |
| **3. EDA** | Business-focused visualizations: demographics, contract, financial, behavioral, correlation heatmap |
| **4. Model Comparison** | Logistic Regression, Random Forest, Gradient Boosting evaluated on AUC-ROC |
| **5. Evaluation** | ROC curves, confusion matrix, top-15 feature importances |
| **6. Segmentation** | Low / Medium / High risk tiers with balance at risk and recommended actions |

---

## Dashboard (`dashboard.py`)

Interactive Streamlit dashboard with:

- **Executive summary** — business context visible at a glance
- **Sidebar filters** — Plan Type, Tax Regime, Fund Type, Risk Segment, Gender, Age, Credit Score
- **3 KPI rows** — Total Portfolio / Redemptions / Active Customers, each broken down by risk tier
- **4 charts** — Active distribution, Model hit rate (count + R$), Confusion matrix, Balance risk matrix
- **Concept glossary** — collapsible expander explaining AUC-ROC, Precision, Recall, Risk Tiers, Confusion Matrix
- **Top 100 table** — highest-risk customers with all features, color-coded by tier, CSV export
- **Variable glossary** — collapsible expander above the table explaining every column

```bash
streamlit run dashboard.py
```

---

## Model Performance

| Model | AUC-ROC |
|---|---|
| Logistic Regression | ~0.84 |
| Random Forest | ~0.93 |
| **Gradient Boosting** | **~0.86** |

> The dashboard uses Gradient Boosting with `n_estimators=150`. AUC varies slightly per run due to data generation randomness; the model is retrained on each session start.

---

## Business Output Example

```
Risk Segmentation Summary:
Segment        Customers    Avg Balance    Total (R$M)    Avg Score    Rend 12m    Avg Prob
Low Risk           1,820     R$48,500         R$88.3M          710        9.1%       18.2%
Medium Risk        2,100     R$41,200         R$86.5M          680        8.3%       44.7%
High Risk          1,080     R$31,800         R$34.3M          630        6.9%       76.9%

High Risk: 1,080 customers — R$34.3M at risk
Recommended Actions:
  HIGH RISK   → Priority call, retention offer, fee review, fund migration
  MEDIUM RISK → Monthly check-in, performance report, upsell products
  LOW RISK    → Automated touchpoints, cross-sell complementary products
```

---

## How to Run

```bash
pip install -r requirements.txt

# Full ML pipeline (EDA + training + business insights)
python pension_model.py

# Interactive dashboard
streamlit run dashboard.py
```

---

## Tech Stack

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![Pandas](https://img.shields.io/badge/Pandas-2.0+-green)
![Scikit--learn](https://img.shields.io/badge/Scikit--learn-1.3+-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-red)

---

## Author

**Luca Schneider Beadle**
[LinkedIn](https://www.linkedin.com/in/luca-beadle-36b320150/) | lucabeadle97@gmail.com
