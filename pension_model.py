"""
Pension Redemption Propensity Model
=====================================
Predicts the likelihood of a pension customer redeeming (withdrawing) their
savings early, enabling proactive commercial retention strategies.

Context:
    Private pension products (PGBL/VGBL) are the core revenue driver for
    insurance companies. Early redemptions reduce AUM and trigger tax penalties
    for customers. This model scores each customer's redemption risk so the
    retention team can act before the withdrawal happens.

    Note: All data is synthetic and anonymized for portfolio purposes.

Run:
    python pension_model.py

Author: Luca Schneider Beadle
LinkedIn: linkedin.com/in/luca-beadle-36b320150
"""

# =============================================================================
# IMPORTS
# =============================================================================

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

plt.style.use("seaborn-v0_8-whitegrid")

# =============================================================================
# CONSTANTS
# Encoding maps and feature list defined once and reused across functions.
# =============================================================================

RENDA_MAP = {"Ate_3SM": 1, "3-5SM": 2, "5-10SM": 3, "10-20SM": 4, "Acima_20SM": 5}
FUNDO_MAP = {"Conservador": 1, "Moderado": 2, "Dinamico": 3, "Arrojado": 4}

FEATURES = [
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


# =============================================================================
# 1. DATA GENERATION
# Generates 5,000 synthetic pension customers with realistic distributions
# and a logistic-style target variable (~28% redemption rate).
# =============================================================================

def generate_pension_data(n: int = 5_000) -> pd.DataFrame:
    rng = np.random.default_rng(42)

    # --- Demographics ---
    idade         = rng.normal(45, 12, n).clip(25, 70).astype(int)
    sexo          = rng.choice(["M", "F"], n, p=[0.52, 0.48])
    faixa_renda   = rng.choice(list(RENDA_MAP), n, p=[0.20, 0.25, 0.30, 0.15, 0.10])
    score_credito = rng.normal(680, 120, n).clip(300, 900).astype(int)

    # --- Contract ---
    tipo_plano           = rng.choice(["PGBL", "VGBL"], n, p=[0.40, 0.60])
    tipo_regime          = rng.choice(["Progressivo", "Regressivo"], n, p=[0.45, 0.55])
    tipo_fundo           = rng.choice(list(FUNDO_MAP), n, p=[0.30, 0.35, 0.20, 0.15])
    tempo_relacionamento = rng.exponential(60, n).clip(1, 300).astype(int)

    # --- Financial ---
    monthly_contribution = rng.lognormal(7.5, 0.8, n).clip(100, 50_000)
    saldo_previdencia    = (
        monthly_contribution * tempo_relacionamento * rng.uniform(0.8, 1.5, n)
    ).round(2)

    # Fund volatility scales with risk profile
    vol_map    = {"Conservador": 1.0, "Moderado": 2.0, "Dinamico": 3.0, "Arrojado": 4.5}
    volatility = pd.Series(tipo_fundo).map(vol_map).to_numpy()

    rendimento_fundo_12m = rng.normal(8.5, volatility * 1.2, n).clip(-15, 35).round(2)
    rendimento_fundo_mes = (rendimento_fundo_12m / 12 + rng.normal(0, volatility * 0.3, n)).round(2)
    cdi_rate             = rng.uniform(10, 14, n).round(2)
    return_vs_benchmark  = (rendimento_fundo_12m - cdi_rate).round(2)

    # --- Behavioral ---
    contribuicao_12m          = rng.binomial(1, 0.72, n)   # 72% made contributions
    resgate_12m               = rng.binomial(1, 0.18, n)   # 18% made a prior redemption
    customer_service_contacts = rng.poisson(2, n)
    missed_contributions      = rng.poisson(1.5, n).clip(0, 12)

    # --- Target variable ---
    # Risk increases with: low credit score, short tenure, prior redemptions,
    # poor CDI-relative returns, progressivo regime, lower income, service contacts.
    regime_risk = np.where(tipo_regime == "Progressivo", 0.5, -0.3)
    fundo_risk  = pd.Series(tipo_fundo).map({"Conservador": -0.2, "Moderado": 0.0, "Dinamico": 0.2, "Arrojado": 0.4}).to_numpy()
    renda_risk  = pd.Series(faixa_renda).map({"Ate_3SM": 0.5, "3-5SM": 0.3, "5-10SM": 0.0, "10-20SM": -0.2, "Acima_20SM": -0.4}).to_numpy()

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
    will_redeem = (score > np.percentile(score, 72)).astype(int)  # ~28% redemption rate

    return pd.DataFrame({
        "idade": idade, "sexo": sexo, "faixa_renda": faixa_renda, "score_credito": score_credito,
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
# 2. FEATURE ENGINEERING
# Shared encoding + engineering function used by both preprocess() and scoring.
# Centralizing here eliminates duplication between training and inference.
# =============================================================================

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Encode categoricals and create engineered features. Returns enriched DataFrame."""
    out = df.copy()

    # Binary encodings
    out["sexo_enc"]       = (out["sexo"] == "M").astype(int)
    out["regime_enc"]     = (out["tipo_regime"] == "Progressivo").astype(int)
    out["tipo_plano_enc"] = (out["tipo_plano"] == "PGBL").astype(int)

    # Ordinal encodings (risk-ordered)
    out["faixa_renda_enc"] = out["faixa_renda"].map(RENDA_MAP)
    out["tipo_fundo_enc"]  = out["tipo_fundo"].map(FUNDO_MAP)

    # Ratio features
    out["saldo_per_month"]    = out["saldo_previdencia"] / out["tempo_relacionamento"]
    out["contribution_ratio"] = out["monthly_contribution"] / out["saldo_previdencia"]
    out["rendimento_gap_cdi"] = out["cdi_rate"] - out["rendimento_fundo_12m"]

    # Composite behavioral risk score
    out["behavioral_risk"] = (
        out["customer_service_contacts"] * 0.25
        + out["missed_contributions"]    * 0.35
        + out["resgate_12m"]             * 0.40
    )
    return out


# =============================================================================
# 3. EXPLORATORY DATA ANALYSIS
# Business-focused visualizations across demographics, contract, financial,
# and behavioral variable groups.
# =============================================================================

def run_eda(df: pd.DataFrame) -> None:
    print("=" * 65)
    print("  PENSION REDEMPTION PROPENSITY MODEL — EDA")
    print("=" * 65)
    print(f"\n  Customers : {len(df):,}")
    print(f"  Redeemed  : {df['will_redeem'].sum():,} ({df['will_redeem'].mean():.1%})\n")

    pct_fmt = plt.FuncFormatter(lambda y, _: f"{y:.0%}")
    colors  = ["#2196F3", "#FF5722"]

    # ── Chart 1: Demographics & Contract ─────────────────────────────────────
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle("EDA — Demographics & Contract Variables", fontsize=14, fontweight="bold")

    for ax, col, order, title, palette in [
        (axes[0, 0], "tipo_plano",  None,                                       "Redemption Rate by Plan Type",   ["#2196F3", "#FF5722"]),
        (axes[0, 1], "tipo_regime", None,                                       "Redemption Rate by Tax Regime",  ["#4CAF50", "#FF9800"]),
        (axes[0, 2], "tipo_fundo",  ["Conservador","Moderado","Dinamico","Arrojado"], "Redemption Rate by Fund Type", ["#4CAF50","#2196F3","#FF9800","#FF5722"]),
        (axes[1, 0], "faixa_renda", list(RENDA_MAP),                            "Redemption Rate by Income",      ["#9C27B0"]*5),
    ]:
        rates = df.groupby(col)["will_redeem"].mean()
        if order:
            rates = rates.reindex(order)
        ax.bar(range(len(rates)), rates.values, color=palette, edgecolor="white")
        ax.set_xticks(range(len(rates)))
        ax.set_xticklabels(rates.index, rotation=15, ha="right", fontsize=8)
        ax.set_title(title)
        ax.yaxis.set_major_formatter(pct_fmt)
        for i, v in enumerate(rates.values):
            ax.text(i, v + 0.005, f"{v:.1%}", ha="center", fontweight="bold", fontsize=8)

    # Credit score distribution
    for label, val, color in [("No Redemption", 0, colors[0]), ("Redemption", 1, colors[1])]:
        df.loc[df["will_redeem"] == val, "score_credito"].hist(
            alpha=0.6, bins=30, ax=axes[1, 1], label=label, color=color)
    axes[1, 1].set_title("Credit Score by Redemption Status")
    axes[1, 1].legend()

    # Age distribution
    for label, val, color in [("No Redemption", 0, colors[0]), ("Redemption", 1, colors[1])]:
        df.loc[df["will_redeem"] == val, "idade"].hist(
            alpha=0.6, bins=30, ax=axes[1, 2], label=label, color=color)
    axes[1, 2].set_title("Age by Redemption Status")
    axes[1, 2].legend()

    plt.tight_layout()
    plt.savefig("eda_demographics.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("  [Saved] eda_demographics.png")

    # ── Chart 2: Financial & Behavioral ──────────────────────────────────────
    fig2, axes2 = plt.subplots(2, 3, figsize=(16, 10))
    fig2.suptitle("EDA — Financial & Behavioral Variables", fontsize=14, fontweight="bold")

    # Boxplots for financial variables
    for ax, col, ylabel, title in [
        (axes2[0, 0], "rendimento_fundo_12m", "Return (%)",     "Fund 12m Return by Redemption"),
        (axes2[0, 1], "return_vs_benchmark",  "Return-CDI (%)", "Return vs CDI Benchmark"),
        (axes2[0, 2], "saldo_previdencia",    "Balance (R$k)",  "Pension Balance by Redemption"),
    ]:
        scale = 1000 if col == "saldo_previdencia" else 1
        ax.boxplot(
            [df.loc[df["will_redeem"] == v, col] / scale for v in [0, 1]],
            labels=["No Redemption", "Redemption"], patch_artist=True,
            boxprops=dict(facecolor="lightblue"),
        )
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        if col != "saldo_previdencia":
            ax.axhline(0, color="red", linestyle="--", alpha=0.5)

    # Behavioral bar charts
    for ax, col, labels, title in [
        (axes2[1, 0], "contribuicao_12m", ["No Contribution", "Contributed"], "Redemption Rate — Contribution 12m"),
        (axes2[1, 1], "resgate_12m",      ["No Redemption",   "Redeemed"],    "Redemption Rate — Prior Redemption"),
    ]:
        rates = df.groupby(col)["will_redeem"].mean()
        ax.bar(labels, rates.values, color=[colors[1], colors[0]], edgecolor="white")
        ax.set_title(title)
        ax.yaxis.set_major_formatter(pct_fmt)
        for i, v in enumerate(rates.values):
            ax.text(i, v + 0.005, f"{v:.1%}", ha="center", fontweight="bold")

    # Correlation heatmap
    num_cols = [
        "idade", "score_credito", "tempo_relacionamento", "saldo_previdencia",
        "rendimento_fundo_12m", "return_vs_benchmark",
        "contribuicao_12m", "resgate_12m",
        "customer_service_contacts", "missed_contributions", "will_redeem",
    ]
    sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f", cmap="RdYlGn",
                ax=axes2[1, 2], center=0, vmin=-1, vmax=1,
                linewidths=0.5, annot_kws={"size": 7})
    axes2[1, 2].set_title("Feature Correlation Matrix")

    plt.tight_layout()
    plt.savefig("eda_financial_behavioral.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("  [Saved] eda_financial_behavioral.png")


# =============================================================================
# 4. PREPROCESSING
# Applies engineer_features(), splits train/test, and scales for Logistic Regression.
# =============================================================================

def preprocess(df: pd.DataFrame):
    df_enc = engineer_features(df)
    X, y   = df_enc[FEATURES], df_enc["will_redeem"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scaling only needed for Logistic Regression (tree models are scale-invariant)
    scaler     = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    return X_train, X_test, X_train_sc, X_test_sc, y_train, y_test, scaler


# =============================================================================
# 5. MODEL TRAINING & EVALUATION
# Trains Logistic Regression, Random Forest, and Gradient Boosting.
# Compares via AUC-ROC, confusion matrix, and feature importance.
# =============================================================================

def train_and_evaluate(X_train, X_test, X_train_sc, X_test_sc, y_train, y_test) -> tuple:
    models = {
        "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
        "Random Forest":       RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1),
        "Gradient Boosting":   GradientBoostingClassifier(n_estimators=150, random_state=42),
    }

    print("\n" + "=" * 65)
    print("  MODEL PERFORMANCE COMPARISON")
    print("=" * 65)

    results = {}
    for name, model in models.items():
        # Logistic Regression requires scaled inputs; tree models do not
        X_tr = X_train_sc if name == "Logistic Regression" else X_train
        X_te = X_test_sc  if name == "Logistic Regression" else X_test

        model.fit(X_tr, y_train)
        y_pred = model.predict(X_te)
        y_prob = model.predict_proba(X_te)[:, 1]
        auc    = roc_auc_score(y_test, y_prob)

        results[name] = {"model": model, "y_pred": y_pred, "y_prob": y_prob, "auc": auc}
        print(f"\n  {name} — AUC-ROC: {auc:.4f}")
        print(classification_report(y_test, y_pred,
              target_names=["No Redemption", "Redemption"], digits=3))

    best_name = max(results, key=lambda k: results[k]["auc"])

    # ── Visualizations ────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Model Evaluation — Pension Redemption Propensity", fontsize=13, fontweight="bold")
    palette = ["#2196F3", "#FF5722", "#4CAF50"]

    # ROC curves for all models
    for (name, res), color in zip(results.items(), palette):
        fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
        axes[0].plot(fpr, tpr, color=color, lw=2, label=f"{name} (AUC={res['auc']:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[0].set_title("ROC Curve — All Models")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right")

    # Confusion matrix for best model
    cm = confusion_matrix(y_test, results[best_name]["y_pred"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[1],
                xticklabels=["No Redemption", "Redemption"],
                yticklabels=["No Redemption", "Redemption"], linewidths=0.5)
    axes[1].set_title(f"Confusion Matrix — {best_name}")
    axes[1].set_ylabel("Actual")
    axes[1].set_xlabel("Predicted")

    # Feature importance from Random Forest
    imp_df = (
        pd.DataFrame({"feature": FEATURES, "importance": results["Random Forest"]["model"].feature_importances_})
        .sort_values("importance")
        .tail(15)
    )
    axes[2].barh(imp_df["feature"], imp_df["importance"], color="#2196F3", edgecolor="white")
    axes[2].set_title("Top 15 Feature Importances — Random Forest")
    axes[2].set_xlabel("Importance Score")

    plt.tight_layout()
    plt.savefig("model_evaluation.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("  [Saved] model_evaluation.png")

    return results, best_name


# =============================================================================
# 6. BUSINESS INSIGHTS & SEGMENTATION
# Scores all customers, segments by risk tier, and prints actionable summary.
# Reuses engineer_features() — no encoding logic duplication.
# =============================================================================

def business_insights(df: pd.DataFrame, results: dict, best_name: str) -> pd.DataFrame:
    print("\n" + "=" * 65)
    print("  BUSINESS INSIGHTS & RISK SEGMENTATION")
    print("=" * 65)

    # Score entire dataset using shared feature engineering
    df_out    = engineer_features(df)
    model     = results[best_name]["model"]
    df_out["redemption_prob"] = model.predict_proba(df_out[FEATURES])[:, 1]
    df_out["risk_segment"]    = pd.cut(
        df_out["redemption_prob"],
        bins=[0, 0.30, 0.60, 1.0],
        labels=["Low Risk", "Medium Risk", "High Risk"],
    )

    # Summary table
    summary = (
        df_out.groupby("risk_segment", observed=True)
        .agg(
            customers          =("idade", "count"),
            avg_saldo          =("saldo_previdencia", "mean"),
            total_saldo        =("saldo_previdencia", "sum"),
            avg_score_credito  =("score_credito", "mean"),
            avg_rendimento_12m =("rendimento_fundo_12m", "mean"),
            avg_prob           =("redemption_prob", "mean"),
        )
    )
    summary["saldo_MM"] = (summary["total_saldo"] / 1_000_000).round(1)

    print(f"\n{'Segment':<14} {'Customers':>10} {'Avg Balance':>14} {'Total (R$M)':>12} {'Avg Score':>10} {'Rend 12m':>10} {'Avg Prob':>9}")
    print("-" * 80)
    for seg, row in summary.iterrows():
        print(
            f"{str(seg):<14} {int(row['customers']):>10,} "
            f"R${row['avg_saldo']:>10,.0f} "
            f"R${row['saldo_MM']:>7.1f}M "
            f"{int(row['avg_score_credito']):>10} "
            f"{row['avg_rendimento_12m']:>8.1f}% "
            f"{row['avg_prob']:>8.1%}"
        )

    high = df_out[df_out["risk_segment"] == "High Risk"]
    print(f"\n  High Risk : {len(high):,} customers — R${high['saldo_previdencia'].sum() / 1e6:.1f}M at risk")
    print(f"  Avg Score : {high['score_credito'].mean():.0f} | Avg Return 12m: {high['rendimento_fundo_12m'].mean():.1f}%")
    print("\n  Recommended Actions:")
    print("  HIGH RISK   → Priority call, retention offer, fee review, fund migration")
    print("  MEDIUM RISK → Monthly check-in, performance report, upsell products")
    print("  LOW RISK    → Automated touchpoints, cross-sell complementary products")

    return df_out


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("\n  Generating synthetic pension dataset...")
    df = generate_pension_data(5_000)
    print(f"  Dataset   : {len(df):,} customers  |  {df['will_redeem'].mean():.1%} redemption rate  |  {len(df.columns) - 1} features\n")

    run_eda(df)

    X_train, X_test, X_train_sc, X_test_sc, y_train, y_test, scaler = preprocess(df)
    results, best_name = train_and_evaluate(X_train, X_test, X_train_sc, X_test_sc, y_train, y_test)
    df_scored = business_insights(df, results, best_name)

    print(f"\n  Best model : {best_name}  |  AUC-ROC: {results[best_name]['auc']:.4f}")
    print("  Model ready for production scoring.\n")
