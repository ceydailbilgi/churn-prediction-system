"""Train a customer-churn model (XGBoost + Optuna).

Usage:
    python train_model.py --source synthetic   # demo data, no database needed
    python train_model.py --source sql         # reads from SQL Server (see sql/schema.sql)

Outputs: churn_model.pkl, metrics.json, data_summary.csv
"""
import argparse
import json
import os

import joblib
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

SEED = 42
NUMERIC = ["tenure_months", "monthly_charges", "total_charges", "tech_support",
           "total_support_tickets", "avg_resolution_time"]
CATEGORICAL = ["contract_type", "internet_service"]
TARGET = "is_churned"

QUERY = """
SELECT
    c.customer_id,
    c.tenure_months,
    c.contract_type,
    s.monthly_charges,
    s.total_charges,
    s.internet_service,
    s.tech_support,
    COUNT(t.ticket_id) AS total_support_tickets,
    ISNULL(AVG(CAST(t.resolved_in_hours AS FLOAT)), 0) AS avg_resolution_time,
    s.is_churned
FROM customers c
JOIN subscriptions s ON c.customer_id = s.customer_id
LEFT JOIN support_tickets t ON c.customer_id = t.customer_id
GROUP BY c.customer_id, c.tenure_months, c.contract_type, s.monthly_charges,
         s.total_charges, s.internet_service, s.tech_support, s.is_churned
"""


def fetch_data_from_sql_server() -> pd.DataFrame:
    """Read customer data from SQL Server (connection settings via environment variables)."""
    import pyodbc  # imported here so synthetic mode works without an ODBC driver

    conn_str = (
        f"Driver={{{os.getenv('CHURN_DB_DRIVER', 'SQL Server')}}};"
        f"Server={os.getenv('CHURN_DB_SERVER', 'localhost')};"
        f"Database={os.getenv('CHURN_DB_NAME', 'ChurnDB')};"
        "Trusted_Connection=yes;"
    )
    with pyodbc.connect(conn_str) as conn:
        return pd.read_sql(QUERY, conn)


def generate_synthetic_data(n_samples: int = 2000) -> pd.DataFrame:
    """Create a noisy synthetic dataset for demo purposes (NOT real customer data)."""
    rng = np.random.default_rng(SEED)
    tenure = rng.integers(1, 72, n_samples)
    monthly = rng.uniform(20, 120, n_samples)
    contract = rng.choice(["Monthly", "OneYear", "TwoYear"], n_samples, p=[0.5, 0.3, 0.2])
    internet = rng.choice(["DSL", "Fiber", "No"], n_samples)
    tech_support = rng.integers(0, 2, n_samples)
    tickets = rng.integers(0, 10, n_samples)
    res_time = rng.uniform(0, 48, n_samples)

    contract_risk = pd.Series(contract).map({"Monthly": 0.8, "OneYear": -0.2, "TwoYear": -0.8}).to_numpy()
    logit = (-1.0 + contract_risk + 0.25 * tickets + 0.01 * res_time
             - 0.5 * tech_support - 0.02 * tenure + 0.4 * (internet == "Fiber"))
    churn = rng.binomial(1, 1 / (1 + np.exp(-logit)))

    return pd.DataFrame({
        "tenure_months": tenure, "contract_type": contract, "monthly_charges": monthly,
        "total_charges": tenure * monthly, "internet_service": internet,
        "tech_support": tech_support, "total_support_tickets": tickets,
        "avg_resolution_time": res_time, TARGET: churn,
    })


def build_pipeline(params: dict) -> Pipeline:
    preprocessor = ColumnTransformer([
        ("num", "passthrough", NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    clf = xgb.XGBClassifier(**params, eval_metric="logloss", random_state=SEED)
    return Pipeline([("preprocessor", preprocessor), ("classifier", clf)])


def train_and_optimize(source: str, n_trials: int) -> None:
    if source == "sql":
        print("Fetching data from SQL Server...")
        df = fetch_data_from_sql_server()
    else:
        print("Using synthetic demo data...")
        df = generate_synthetic_data()
    print(f"Rows: {len(df)} | churn rate: {df[TARGET].mean():.1%}")

    X, y = df[NUMERIC + CATEGORICAL], df[TARGET]

    # The test set is held out and used ONCE, at the very end.
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 300),
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        }
        # Preprocessing is re-fit inside each fold, so nothing leaks from the validation fold.
        return cross_val_score(build_pipeline(params), X_trainval, y_trainval,
                               cv=cv, scoring="roc_auc").mean()

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials)
    print(f"Best CV ROC-AUC: {study.best_value:.3f} | params: {study.best_params}")

    model = build_pipeline(study.best_params).fit(X_trainval, y_trainval)
    proba = model.predict_proba(X_test)[:, 1]
    preds = (proba >= 0.5).astype(int)
    metrics = {
        "data_source": source,
        "n_samples": int(len(df)),
        "cv_roc_auc": round(study.best_value, 4),
        "test_roc_auc": round(roc_auc_score(y_test, proba), 4),
        "test_accuracy": round(accuracy_score(y_test, preds), 4),
        "test_f1": round(f1_score(y_test, preds), 4),
        "best_params": study.best_params,
    }
    print(json.dumps(metrics, indent=2))

    # Refit on all data for the deployed model; reported metrics come from the held-out test set above.
    final_model = build_pipeline(study.best_params).fit(X, y)
    joblib.dump(final_model, "churn_model.pkl")

    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    summary = (df.groupby("contract_type")[TARGET]
                 .agg(customers="count", churn_rate_pct=lambda s: round(s.mean() * 100, 1))
                 .reset_index())
    summary.to_csv("data_summary.csv", index=False)
    print("Saved churn_model.pkl, metrics.json, data_summary.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["synthetic", "sql"], default="synthetic")
    parser.add_argument("--trials", type=int, default=30)
    args = parser.parse_args()
    train_and_optimize(args.source, args.trials)
