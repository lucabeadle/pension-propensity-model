"""
Pension Redemption Propensity — Dashboard
==========================================
Interactive Streamlit dashboard for customer risk segmentation,
model evaluation, and scored dataset exploration.

Run:
    streamlit run dashboard.py

Author: Luca Schneider Beadle
LinkedIn: linkedin.com/in/luca-beadle-36b320150
"""

# =============================================================================
# IMPORTS
# All imports centralized at the top to avoid repeated runtime imports.
# =============================================================================

import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    roc_auc_score,
    recall_score,
    precision_score,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split

plt.style.use("seaborn-v0_8-whitegrid")

# =============================================================================
# CONSTANTS
# Shared across charts to keep colors and ordering consistent.
# =============================================================================

TIER_ORDER  = ["High Risk", "Medium Risk", "Low Risk"]
TIER_COLORS = ["#d32f2f", "#f57c00", "#388e3c"]
TIER_LABELS = ["High\n(≥60%)", "Medium\n(30–60%)", "Low\n(<30%)"]

# =============================================================================
# PAGE CONFIG & GLOBAL CSS
# Sets layout, title, and dark-card styling for KPI metrics.
# =============================================================================

st.set_page_config(
    page_title="Pension Propensity Dashboard",
    page_icon="📊",
    layout="wide",
)

st.markdown(
    """
    <style>
        h1 { color: #1a237e; }

        /* Dark card style for all KPI metric blocks */
        [data-testid="stMetric"] {
            background-color: #1e1e2e;
            border-radius: 10px;
            padding: 12px 16px;
            border: 1px solid #3a3a5c;
        }
        [data-testid="stMetricLabel"] {
            color: #a0aec0 !important;
            font-size: 13px !important;
            font-weight: 600 !important;
        }
        [data-testid="stMetricValue"] {
            color: #ffffff !important;
            font-size: 22px !important;
            font-weight: 700 !important;
        }
        [data-testid="stMetricDelta"] {
            color: #68d391 !important;
            font-size: 12px !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# =============================================================================
# DATA GENERATION
# Generates 5,000 synthetic pension customers with realistic distributions.
# Cached so the data is only generated once per session.
# =============================================================================

@st.cache_data
def load_data(n: int = 5_000) -> pd.DataFrame:
    rng = np.random.default_rng(42)

    # --- Demographics ---
    idade       = rng.normal(45, 12, n).clip(25, 70).astype(int)
    sexo        = rng.choice(["M", "F"], n, p=[0.52, 0.48])
    faixa_renda = rng.choice(
        ["Ate_3SM", "3-5SM", "5-10SM", "10-20SM", "Acima_20SM"],
        n, p=[0.20, 0.25, 0.30, 0.15, 0.10],
    )
    score_credito = rng.normal(680, 120, n).clip(300, 900).astype(int)

    # --- Contract ---
    tipo_plano  = rng.choice(["PGBL", "VGBL"], n, p=[0.40, 0.60])
    tipo_regime = rng.choice(["Progressivo", "Regressivo"], n, p=[0.45, 0.55])
    tipo_fundo  = rng.choice(
        ["Conservador", "Moderado", "Dinamico", "Arrojado"],
        n, p=[0.30, 0.35, 0.20, 0.15],
    )
    tempo_relacionamento = rng.exponential(60, n).clip(1, 300).astype(int)

    # --- Financial ---
    monthly_contribution = rng.lognormal(7.5, 0.8, n).clip(100, 50_000)
    saldo_previdencia = (
        monthly_contribution * tempo_relacionamento * rng.uniform(0.8, 1.5, n)
    ).round(2)

    # Fund volatility scales with risk profile
    vol_map    = {"Conservador": 1.0, "Moderado": 2.0, "Dinamico": 3.0, "Arrojado": 4.5}
    volatility = np.array([vol_map[f] for f in tipo_fundo])

    rendimento_fundo_12m = rng.normal(8.5, volatility * 1.2, n).clip(-15, 35).round(2)
    rendimento_fundo_mes = (
        rendimento_fundo_12m / 12 + rng.normal(0, volatility * 0.3, n)
    ).round(2)
    cdi_rate            = rng.uniform(10, 14, n).round(2)
    return_vs_benchmark = (rendimento_fundo_12m - cdi_rate).round(2)

    # --- Behavioral ---
    contribuicao_12m          = rng.binomial(1, 0.72, n)
    resgate_12m               = rng.binomial(1, 0.18, n)
    customer_service_contacts = rng.poisson(2, n)
    missed_contributions      = rng.poisson(1.5, n).clip(0, 12)

    # --- Target variable (redemption = 1) ---
    # Logistic-style score combining all risk signals
    regime_risk   = np.where(tipo_regime == "Progressivo", 0.5, -0.3)
    fundo_risk    = np.array([{"Conservador": -0.2, "Moderado": 0.0, "Dinamico": 0.2, "Arrojado": 0.4}[f] for f in tipo_fundo])
    renda_risk    = np.array([{"Ate_3SM": 0.5, "3-5SM": 0.3, "5-10SM": 0.0, "10-20SM": -0.2, "Acima_20SM": -0.4}[r] for r in faixa_renda])

    score = (
        -0.015 * idade
        - 0.004 * tempo_relacionamento
        - 0.003 * (score_credito / 100)
        + 0.30  * customer_service_contacts
        + 0.35  * missed_contributions
        + 0.80  * resgate_12m
        - 0.50  * contribuicao_12m
        - 0.10  * return_vs_benchmark
        + 0.06  * (cdi_rate - rendimento_fundo_12m)
        + regime_risk + fundo_risk + renda_risk
        + rng.normal(0, 1.0, n)
    )
    # Top 28% are labelled as redeemers to reflect realistic base rate
    will_redeem = (score > np.percentile(score, 72)).astype(int)

    return pd.DataFrame({
        "idade": idade, "sexo": sexo,
        "faixa_renda": faixa_renda, "score_credito": score_credito,
        "tipo_plano": tipo_plano, "tipo_regime": tipo_regime,
        "tipo_fundo": tipo_fundo, "tempo_relacionamento": tempo_relacionamento,
        "monthly_contribution": monthly_contribution.round(2),
        "saldo_previdencia": saldo_previdencia,
        "rendimento_fundo_mes": rendimento_fundo_mes,
        "rendimento_fundo_12m": rendimento_fundo_12m,
        "return_vs_benchmark": return_vs_benchmark,
        "cdi_rate": cdi_rate,
        "contribuicao_12m": contribuicao_12m,
        "resgate_12m": resgate_12m,
        "customer_service_contacts": customer_service_contacts,
        "missed_contributions": missed_contributions,
        "will_redeem": will_redeem,
    })


# =============================================================================
# MODEL TRAINING & SCORING
# Encodes features, trains a Gradient Boosting classifier, computes all
# evaluation metrics, and scores the entire dataset with probabilities.
# Cached as a resource so the model is trained only once per session.
# =============================================================================

@st.cache_resource
def train_model(df: pd.DataFrame):
    df2 = df.copy()

    # --- Feature encoding ---
    df2["sexo_enc"]        = (df2["sexo"] == "M").astype(int)
    df2["regime_enc"]      = (df2["tipo_regime"] == "Progressivo").astype(int)
    df2["tipo_plano_enc"]  = (df2["tipo_plano"] == "PGBL").astype(int)
    df2["faixa_renda_enc"] = df2["faixa_renda"].map({"Ate_3SM": 1, "3-5SM": 2, "5-10SM": 3, "10-20SM": 4, "Acima_20SM": 5})
    df2["tipo_fundo_enc"]  = df2["tipo_fundo"].map({"Conservador": 1, "Moderado": 2, "Dinamico": 3, "Arrojado": 4})

    # --- Engineered features ---
    df2["saldo_per_month"]    = df2["saldo_previdencia"] / df2["tempo_relacionamento"]
    df2["contribution_ratio"] = df2["monthly_contribution"] / df2["saldo_previdencia"]
    df2["rendimento_gap_cdi"] = df2["cdi_rate"] - df2["rendimento_fundo_12m"]
    # Behavioral risk score: weighted sum of contact frequency, missed payments, and prior redemptions
    df2["behavioral_risk"]    = (
        df2["customer_service_contacts"] * 0.25
        + df2["missed_contributions"]    * 0.35
        + df2["resgate_12m"]             * 0.40
    )

    features = [
        "idade", "sexo_enc", "faixa_renda_enc", "score_credito",
        "tipo_plano_enc", "regime_enc", "tipo_fundo_enc", "tempo_relacionamento",
        "monthly_contribution", "saldo_previdencia",
        "rendimento_fundo_mes", "rendimento_fundo_12m",
        "return_vs_benchmark", "cdi_rate",
        "contribuicao_12m", "resgate_12m",
        "customer_service_contacts", "missed_contributions",
        "saldo_per_month", "contribution_ratio",
        "rendimento_gap_cdi", "behavioral_risk",
    ]

    X, y = df2[features], df2["will_redeem"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = GradientBoostingClassifier(n_estimators=150, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # --- Overall metrics ---
    auc               = roc_auc_score(y_test, y_prob)
    recall_overall    = recall_score(y_test, y_pred)
    precision_overall = precision_score(y_test, y_pred)

    # --- Tier masks based on predicted probability thresholds ---
    high_mask   = y_prob >= 0.60
    medium_mask = (y_prob >= 0.30) & (y_prob < 0.60)
    low_mask    = y_prob < 0.30

    # Hit rate per tier: of customers labeled each tier, what % actually redeemed?
    precision_high   = y_test[high_mask].mean()   if high_mask.sum()   > 0 else 0.0
    precision_medium = y_test[medium_mask].mean()  if medium_mask.sum() > 0 else 0.0
    precision_low    = y_test[low_mask].mean()     if low_mask.sum()    > 0 else 0.0

    # Recall per tier: of all actual redeemers, what % did the model capture in each tier?
    n_positives   = y_test.sum()
    recall_high   = ((y_prob >= 0.60) & (y_test == 1)).sum() / n_positives
    recall_medium = ((y_prob >= 0.30) & (y_prob < 0.60) & (y_test == 1)).sum() / n_positives
    recall_low    = ((y_prob < 0.30)  & (y_test == 1)).sum() / n_positives

    metrics = {
        "auc"               : auc,
        "recall_overall"    : recall_overall,
        "precision_overall" : precision_overall,
        "precision_high"    : precision_high,
        "precision_medium"  : precision_medium,
        "precision_low"     : precision_low,
        "recall_high"       : recall_high,
        "recall_medium"     : recall_medium,
        "recall_low"        : recall_low,
        "y_test"            : y_test.values,
        "y_pred"            : y_pred,
    }

    # Score entire dataset and assign risk tier labels
    df2["redemption_prob"] = model.predict_proba(X)[:, 1]
    df2["risk_segment"]    = pd.cut(
        df2["redemption_prob"],
        bins=[0, 0.30, 0.60, 1.0],
        labels=["Low Risk", "Medium Risk", "High Risk"],
    )

    return df2, metrics


# =============================================================================
# LOAD & SCORE DATA
# =============================================================================

df_raw            = load_data(5_000)
df_scored, metrics = train_model(df_raw)

# =============================================================================
# HEADER
# =============================================================================

st.title("📊 Pension Redemption Propensity Dashboard")
st.caption(
    "Insurance Analytics — Business Intelligence  |  "
    "Author: Luca Schneider Beadle  |  "
    "All data is synthetic and anonymized."
)

# =============================================================================
# EXECUTIVE SUMMARY
# Short context block to orient any stakeholder opening the dashboard.
# =============================================================================

st.info(
    """
    **What this dashboard does:** A Gradient Boosting model scores each pension customer's likelihood of early redemption (withdrawal). \
Customers are grouped into three risk tiers — High, Medium, and Low — based on their predicted probability.

    **How to use it:** Use the sidebar filters to focus on a specific customer segment (plan type, fund, age range, etc.). \
All charts and the Top 100 table update automatically. Model performance metrics in the sidebar reflect the full held-out test set and do not change with filters.

    **Why it matters:** Early redemptions reduce Assets Under Management (AUM) and trigger tax penalties for customers. \
Identifying high-risk customers in advance allows the commercial team to act before the withdrawal happens.
    """,
    icon="ℹ️",
)

st.divider()

# =============================================================================
# SIDEBAR — FILTERS
# Filters apply to the entire dashboard.
# =============================================================================

st.sidebar.header("🔎 Filters")

tipo_plano_filter  = st.sidebar.multiselect("Plan Type",    ["PGBL", "VGBL"],                                  default=["PGBL", "VGBL"])
tipo_regime_filter = st.sidebar.multiselect("Tax Regime",   ["Progressivo", "Regressivo"],                      default=["Progressivo", "Regressivo"])
tipo_fundo_filter  = st.sidebar.multiselect("Fund Type",    ["Conservador", "Moderado", "Dinamico", "Arrojado"], default=["Conservador", "Moderado", "Dinamico", "Arrojado"])
risk_filter        = st.sidebar.multiselect("Risk Segment", TIER_ORDER,                                         default=TIER_ORDER)
sexo_filter        = st.sidebar.multiselect("Gender",       ["M", "F"],                                         default=["M", "F"])
idade_range        = st.sidebar.slider("Age Range",          25, 70,  (25, 70))
score_range        = st.sidebar.slider("Credit Score Range", 300, 900, (300, 900))

# Apply all filters at once using boolean mask
df_view = df_scored[
    df_scored["tipo_plano"].isin(tipo_plano_filter)  &
    df_scored["tipo_regime"].isin(tipo_regime_filter) &
    df_scored["tipo_fundo"].isin(tipo_fundo_filter)   &
    df_scored["risk_segment"].isin(risk_filter)       &
    df_scored["sexo"].isin(sexo_filter)               &
    df_scored["idade"].between(*idade_range)          &
    df_scored["score_credito"].between(*score_range)
].copy()

st.sidebar.markdown(f"**Filtered customers:** {len(df_view):,}")

# =============================================================================
# KPI CARDS
# Three rows: total portfolio, redemptions, active customers.
# =============================================================================

# Split into active and redeemed sub-frames
df_active   = df_view[df_view["will_redeem"] == 0]
df_redeemed = df_view[df_view["will_redeem"] == 1]


def _bal_by_tier(frame: pd.DataFrame) -> pd.Series:
    """Returns pension balance (R$M) grouped by risk tier, reindexed to TIER_ORDER."""
    return (
        frame.groupby("risk_segment", observed=True)["saldo_previdencia"]
        .sum().reindex(TIER_ORDER, fill_value=0) / 1e6
    )


active_tier   = _bal_by_tier(df_active)
redeemed_tier = _bal_by_tier(df_redeemed)
total_tier    = active_tier + redeemed_tier  # derived — no extra groupby needed

# Row 1 — Total portfolio (active + redeemed)
st.caption("**Total Portfolio (Active + Redeemed)**")
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total Customers",          f"{len(df_view):,}")
k2.metric("Total Balance",            f"R${total_tier.sum():.1f}M")
k3.metric("🔴 Balance — High Risk",   f"R${total_tier['High Risk']:.1f}M")
k4.metric("🟠 Balance — Medium Risk", f"R${total_tier['Medium Risk']:.1f}M")
k5.metric("🟢 Balance — Low Risk",    f"R${total_tier['Low Risk']:.1f}M")

# Row 2 — Customers who redeemed (last 12 months)
st.caption("**Redemptions — Last 12 months**")
k6, k7, k8, k9, k10 = st.columns(5)
k6.metric("Redeemed Customers",        f"{len(df_redeemed):,}")
k7.metric("Redeemed Balance",          f"R${redeemed_tier.sum():.1f}M")
k8.metric("🔴 Redeemed — High Risk",   f"R${redeemed_tier['High Risk']:.1f}M")
k9.metric("🟠 Redeemed — Medium Risk", f"R${redeemed_tier['Medium Risk']:.1f}M")
k10.metric("🟢 Redeemed — Low Risk",   f"R${redeemed_tier['Low Risk']:.1f}M")

# Row 3 — Active customers (did not redeem)
st.caption("**Active Customers — No Redemption**")
k11, k12, k13, k14, k15 = st.columns(5)
k11.metric("Active Customers",         f"{len(df_active):,}")
k12.metric("Total Balance",            f"R${active_tier.sum():.1f}M")
k13.metric("🔴 Balance — High Risk",   f"R${active_tier['High Risk']:.1f}M")
k14.metric("🟠 Balance — Medium Risk", f"R${active_tier['Medium Risk']:.1f}M")
k15.metric("🟢 Balance — Low Risk",    f"R${active_tier['Low Risk']:.1f}M")

st.divider()

# =============================================================================
# CONCEPT NOTES
# Collapsible glossary for stakeholders unfamiliar with ML terminology.
# =============================================================================

with st.expander("📖 Understanding the Metrics — click to expand"):
    col_a, col_b, col_c = st.columns(3)

    with col_a:
        st.markdown("#### AUC-ROC")
        st.markdown(
            f"""
            **What it is:** Area Under the ROC Curve — the model's overall ability to separate redeemers from non-redeemers.

            **How to read it:**
            - **1.0** → perfect model (never wrong)
            - **0.5** → random guess (coin flip)
            - **0.9+** → excellent discrimination

            **This model: {metrics['auc']:.3f}** — meaning {metrics['auc']:.0%} of the time, when the model compares a random redeemer with a random non-redeemer, it correctly ranks the redeemer higher.
            """
        )
        st.markdown("#### Confusion Matrix")
        st.markdown(
            """
            A 2×2 table showing how the model's predictions compare to reality:

            | | Predicted: No | Predicted: Yes |
            |---|---|---|
            | **Actual: No** | ✅ True Negative | ❌ False Positive |
            | **Actual: Yes** | ❌ False Negative | ✅ True Positive |

            - **False Negative** = a redeemer the model missed (most costly operationally)
            - **False Positive** = a non-redeemer flagged by mistake (wastes retention effort)
            """
        )

    with col_b:
        st.markdown("#### Precision (Hit Rate)")
        st.markdown(
            """
            **Question it answers:** "Of the customers the model flagged as High Risk, how many actually redeemed?"

            **Formula:** True Positives ÷ (True Positives + False Positives)

            **Example:** If the model labels 100 customers as High Risk and 75 of them actually redeem → Precision = 75%.

            **Business meaning:** High precision = fewer wasted calls. The commercial team contacts fewer customers who wouldn't have redeemed anyway.
            """
        )
        st.markdown("#### Risk Tiers")
        st.markdown(
            """
            Customers are assigned to tiers based on their predicted redemption probability:

            | Tier | Probability | Action |
            |---|---|---|
            | 🔴 High Risk | ≥ 60% | Priority outreach |
            | 🟠 Medium Risk | 30–60% | Monitor & nurture |
            | 🟢 Low Risk | < 30% | Standard retention |

            Thresholds can be adjusted based on the team's capacity and risk appetite.
            """
        )

    with col_c:
        st.markdown("#### Recall (Capture Rate)")
        st.markdown(
            """
            **Question it answers:** "Of all customers who actually redeemed, how many did the model find?"

            **Formula:** True Positives ÷ (True Positives + False Negatives)

            **Example:** If 200 customers actually redeem and the model flagged 160 of them → Recall = 80%.

            **Business meaning:** High recall = fewer redeemers slipping through unnoticed. Critical when the cost of a missed redemption (lost AUM) is high.
            """
        )
        st.markdown("#### Balance at Risk (R$M)")
        st.markdown(
            """
            Total pension balance held by customers classified as **High Risk**.

            This is the AUM exposure the business faces if no retention action is taken — the primary financial KPI driving prioritization decisions.

            Even a 10–15% retention rate on this amount translates directly into preserved revenue and avoided tax penalties for the customer.
            """
        )

st.divider()

# =============================================================================
# SECTION 1 — RISK SEGMENTATION
# Four charts: active customer distribution, model hit rate,
# confusion matrix, and balance risk matrix.
# =============================================================================

st.subheader("📌 Risk Segmentation")

row1_col1, row1_col2 = st.columns(2)

# ── Chart 1: Active customer distribution by risk tier (count and balance) ───
with row1_col1:
    seg_counts = df_active["risk_segment"].value_counts().reindex(TIER_ORDER)
    seg_bal    = _bal_by_tier(df_active)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4))
    fig.suptitle("Active Customer Distribution by Risk Segment", fontsize=11, fontweight="bold")

    # Left: number of active customers per tier
    bars = ax1.bar(TIER_LABELS, seg_counts.values, color=TIER_COLORS, edgecolor="white")
    ax1.set_ylabel("Customers")
    ax1.set_title("By Customer Count", fontsize=9)
    ax1.set_ylim(0, seg_counts.max() * 1.2)
    for bar, v in zip(bars, seg_counts.values):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 10, f"{v:,}",
                 ha="center", fontsize=10, fontweight="bold")

    # Right: total pension balance (R$M) per tier
    bars = ax2.bar(TIER_LABELS, seg_bal.values, color=TIER_COLORS, edgecolor="white")
    ax2.set_ylabel("Balance (R$ millions)")
    ax2.set_title("By Pension Balance (R$)", fontsize=9)
    ax2.set_ylim(0, seg_bal.max() * 1.2)
    for bar, v in zip(bars, seg_bal.values):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.3, f"R${v:.1f}M",
                 ha="center", fontsize=10, fontweight="bold")

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# ── Chart 2: Model hit rate per tier — by count and by balance ───────────────
with row1_col2:
    # Vectorized: hit rate and redeemer count per tier in one groupby
    tier_stats    = df_view.groupby("risk_segment", observed=True)["will_redeem"].agg(["mean", "sum"]).reindex(TIER_ORDER)
    hit_count     = (tier_stats["mean"] * 100).tolist()
    redeemed_count = tier_stats["sum"].astype(int).tolist()

    # Hit rate by balance: % of tier's total balance belonging to actual redeemers
    tier_totals    = df_view.groupby("risk_segment", observed=True)["saldo_previdencia"].sum().reindex(TIER_ORDER)
    redeemed_bal_t = df_redeemed.groupby("risk_segment", observed=True)["saldo_previdencia"].sum().reindex(TIER_ORDER, fill_value=0)
    hit_value      = (redeemed_bal_t / tier_totals.replace(0, np.nan) * 100).fillna(0).tolist()
    redeemed_bal_m = (redeemed_bal_t / 1e6).tolist()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4))
    fig.suptitle("Model Hit Rate by Risk Tier", fontsize=11, fontweight="bold")

    # Left: % on top, raw customer count inside bar
    bars = ax1.bar(TIER_LABELS, hit_count, color=TIER_COLORS, edgecolor="white")
    ax1.set_ylabel("% That Actually Redeemed")
    ax1.set_title("By Customer Count", fontsize=9)
    ax1.set_ylim(0, max(hit_count) * 1.35)
    for bar, pct, raw in zip(bars, hit_count, redeemed_count):
        cx = bar.get_x() + bar.get_width() / 2
        ax1.text(cx, pct + 0.5, f"{pct:.1f}%", ha="center", fontsize=10, fontweight="bold")
        ax1.text(cx, bar.get_height() / 2, f"{raw:,} customers",
                 ha="center", va="center", fontsize=8, color="white", fontweight="bold")

    # Right: % on top, raw R$M value inside bar
    bars = ax2.bar(TIER_LABELS, hit_value, color=TIER_COLORS, edgecolor="white")
    ax2.set_ylabel("% of Tier Balance")
    ax2.set_title("By Pension Balance (R$)", fontsize=9)
    ax2.set_ylim(0, max(hit_value) * 1.35)
    for bar, pct, raw in zip(bars, hit_value, redeemed_bal_m):
        cx = bar.get_x() + bar.get_width() / 2
        ax2.text(cx, pct + 0.5, f"{pct:.1f}%", ha="center", fontsize=10, fontweight="bold")
        ax2.text(cx, bar.get_height() / 2, f"R${raw:.1f}M",
                 ha="center", va="center", fontsize=8, color="white", fontweight="bold")

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

row2_col1, row2_col2 = st.columns(2)

# ── Chart 3: Confusion matrix — model predictions vs actual redemptions ──────
with row2_col1:
    # Use full filtered dataset: predict redeem if prob >= 0.5
    y_true_full = df_view["will_redeem"]
    y_pred_full = (df_view["redemption_prob"] >= 0.5).astype(int)

    cm = confusion_matrix(y_true_full, y_pred_full)
    cm_df = pd.DataFrame(
        cm,
        index  =["Actual: No Redemption", "Actual: Redeemed"],
        columns=["Predicted: No Redemption", "Predicted: Redeemed"],
    )

    prec_full = precision_score(y_true_full, y_pred_full)
    rec_full  = recall_score(y_true_full, y_pred_full)

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.heatmap(
        cm_df, annot=True, fmt="d", cmap="Blues", ax=ax,
        linewidths=1, linecolor="white", annot_kws={"size": 14, "weight": "bold"},
    )
    ax.set_title("Confusion Matrix — Full Portfolio", fontsize=11, fontweight="bold")
    ax.set_ylabel("Actual", fontsize=10)
    ax.set_xlabel("Predicted", fontsize=10)
    ax.text(
        0.5, -0.12,
        f"Precision: {prec_full:.1%}  |  Recall: {rec_full:.1%}  |  Threshold: prob ≥ 0.5",
        transform=ax.transAxes, ha="center", fontsize=9, color="#555",
    )
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption(f"Based on all {len(df_view):,} customers in the current filter.")

    with st.expander("📋 How to read this matrix & how to improve Recall"):
        st.markdown(
            f"""
            **Each quadrant explained:**

            | | Predicted: No | Predicted: Yes |
            |---|---|---|
            | **Actual: No Redemption** | ✅ **True Negative** — correctly ignored, no action needed | ❌ **False Positive** — flagged by mistake, wastes retention effort |
            | **Actual: Redeemed** | ❌ **False Negative** — missed redeemer, AUM lost silently | ✅ **True Positive** — caught before redemption, retention possible |

            The most costly error is the **False Negative**: a customer who redeemed without being approached.

            ---

            **Current Recall: {rec_full:.1%}** — of all customers who actually redeemed, the model found this share. Ways to improve:

            1. **Lower the threshold** *(fastest)* — today predictions use prob ≥ 0.5. Dropping to 0.35–0.40 captures more redeemers at the cost of more false positives.
            2. **Class weight balancing** — train with `class_weight='balanced'` to penalise missed redeemers more heavily.
            3. **Resampling** — SMOTE (synthetic minority oversampling) or undersampling to balance the training set.
            4. **Switch to XGBoost / LightGBM** — typically outperform sklearn's GBM on tabular data.
            5. **Hyperparameter tuning** — `GridSearchCV` with `scoring='recall'` can gain 3–5 pp with no new data.
            6. **Add stronger features** — balance trend (3/6m), contact reason, seasonality, competitor return comparison.
            """
        )

# ── Chart 4: Balance risk matrix — pension balance at risk by tier ────────────
with row2_col2:
    # Pivot: rows = risk tier, columns = redeemed (0/1), values = total balance in R$M
    risk_matrix = (
        df_view.groupby(["risk_segment", "will_redeem"], observed=True)["saldo_previdencia"]
        .sum()
        .unstack(fill_value=0)
        .reindex(TIER_ORDER)
        / 1e6
    )
    risk_matrix.columns = ["Not Redeemed (R$M)", "Redeemed (R$M)"]

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.heatmap(
        risk_matrix, annot=True, fmt=".1f", cmap="RdYlGn_r",
        ax=ax, linewidths=1, linecolor="white",
        annot_kws={"size": 13, "weight": "bold"},
    )
    ax.set_title("Balance Risk Matrix (R$ millions)", fontsize=11, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Risk Segment", fontsize=10)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

st.divider()

# =============================================================================
# SECTION 2 — TOP 100 HIGHEST RISK CUSTOMERS
# Shows the 100 customers with the highest predicted redemption probability,
# formatted for readability with color-coded risk segment and CSV export.
# =============================================================================

st.subheader("🏆 Top 100 Highest Redemption Risk Customers")

with st.expander("📖 Variable Glossary — click to expand"):
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Demographics**")
        st.markdown("""
        | Variable | Description |
        |---|---|
        | **Age** | Customer age (25–70) |
        | **Gender** | M = Male, F = Female |
        | **Income Bracket** | Monthly income in minimum wages (SM): Ate_3SM / 3-5SM / 5-10SM / 10-20SM / Acima_20SM |
        | **Credit Score** | Credit bureau score (300–900) |
        """)
        st.markdown("**Model Output**")
        st.markdown("""
        | Variable | Description |
        |---|---|
        | **Redemption Prob** | Model's predicted probability of early redemption (0–100%) |
        | **Risk Segment** | Tier assigned by model: High (≥60%) / Medium (30–60%) / Low (<30%) |
        | **Redeemed?** | Actual outcome — Yes = customer redeemed in the period |
        """)
    with c2:
        st.markdown("**Contract**")
        st.markdown("""
        | Variable | Description |
        |---|---|
        | **Plan Type** | PGBL = tax-deductible contributions; VGBL = insurance-based, no deduction |
        | **Tax Regime** | Progressivo = standard income tax table; Regressivo = reduces tax rate over time (rewards long-term) |
        | **Fund Type** | Investment risk profile: Conservador → Moderado → Dinamico → Arrojado |
        | **Relationship (m)** | Months since the customer opened the pension account |
        """)
    with c3:
        st.markdown("**Financial**")
        st.markdown("""
        | Variable | Description |
        |---|---|
        | **Pension Balance** | Current total balance in the pension fund (R$) |
        | **Return (Month)** | Fund return in the most recent month (%) |
        | **Return (12m)** | Cumulative fund return over the last 12 months (%) |
        | **Return vs CDI** | Fund 12m return minus CDI benchmark — negative means underperforming the risk-free rate |
        """)
        st.markdown("**Behavioral**")
        st.markdown("""
        | Variable | Description |
        |---|---|
        | **Contributed 12m** | Whether the customer made any contribution in the last 12 months |
        | **Redeemed 12m** | Whether the customer made any partial redemption in the last 12 months |
        | **Service Contacts** | Number of times the customer contacted support |
        | **Missed Contributions** | Number of months without a scheduled contribution |
        """)

DISPLAY_COLS = [
    "idade", "sexo", "faixa_renda", "score_credito",
    "tipo_plano", "tipo_regime", "tipo_fundo", "tempo_relacionamento",
    "saldo_previdencia", "rendimento_fundo_mes", "rendimento_fundo_12m",
    "return_vs_benchmark", "contribuicao_12m", "resgate_12m",
    "customer_service_contacts", "missed_contributions",
    "redemption_prob", "risk_segment", "will_redeem",
]

# Sort once; reuse for both table display and CSV export
top100_raw = (
    df_view[DISPLAY_COLS]
    .sort_values("redemption_prob", ascending=False)
    .head(100)
    .reset_index(drop=True)
)
top100_raw.index += 1  # 1-based rank

# Format a display copy (avoids mutating raw data used for CSV)
top100 = top100_raw.copy()
top100["saldo_previdencia"]    = top100["saldo_previdencia"].map("R${:,.0f}".format)
top100["rendimento_fundo_mes"] = top100["rendimento_fundo_mes"].map("{:.2f}%".format)
top100["rendimento_fundo_12m"] = top100["rendimento_fundo_12m"].map("{:.2f}%".format)
top100["return_vs_benchmark"]  = top100["return_vs_benchmark"].map("{:.2f}%".format)
top100["redemption_prob"]      = top100["redemption_prob"].map("{:.1%}".format)
top100["contribuicao_12m"]     = top100["contribuicao_12m"].map({1: "✅ Yes", 0: "❌ No"})
top100["resgate_12m"]          = top100["resgate_12m"].map({1: "⚠️ Yes", 0: "No"})
top100["will_redeem"]          = top100["will_redeem"].map({1: "Yes", 0: "No"})

top100.columns = [
    "Age", "Gender", "Income Bracket", "Credit Score",
    "Plan Type", "Tax Regime", "Fund Type", "Relationship (m)",
    "Pension Balance", "Return (Month)", "Return (12m)",
    "Return vs CDI", "Contributed 12m", "Redeemed 12m",
    "Service Contacts", "Missed Contributions",
    "Redemption Prob", "Risk Segment", "Redeemed?",
]

def _color_risk(val: str) -> str:
    """Returns inline CSS string for risk tier cell coloring."""
    styles = {
        "High Risk":   "background-color: #ffebee; color: #d32f2f; font-weight: bold",
        "Medium Risk": "background-color: #fff3e0; color: #f57c00; font-weight: bold",
        "Low Risk":    "background-color: #e8f5e9; color: #388e3c; font-weight: bold",
    }
    return styles.get(val, "")

st.dataframe(
    top100.style.map(_color_risk, subset=["Risk Segment"]),
    use_container_width=True,
    height=440,
)

# CSV export uses unformatted raw data for analytical use
st.download_button(
    label="⬇️ Download Top 100 as CSV",
    data=top100_raw.to_csv(index=False),
    file_name="top100_highest_risk_customers.csv",
    mime="text/csv",
)

# =============================================================================
# FOOTER
# =============================================================================

st.divider()
st.caption(
    "Pension Redemption Propensity Model  |  "
    "Luca Schneider Beadle  |  "
    "linkedin.com/in/luca-beadle-36b320150  |  "
    "All data is synthetic and anonymized for portfolio purposes."
)
