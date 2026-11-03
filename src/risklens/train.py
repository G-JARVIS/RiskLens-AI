import json
import joblib
import mlflow
import numpy as np
import optuna
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import classification_report, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

LABELS = ["low", "medium", "high"]
CAT = ["data_access_level", "country_risk", "industry"]
TARGET = "risk_level"

def build_preprocessor(num_cols):
    return ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
    ])

def main(n_trials: int = 30):
    df = pd.read_csv("data/vendors.csv")
    y = df[TARGET].map({l: i for i, l in enumerate(LABELS)})
    X = df.drop(columns=[TARGET])
    num_cols = [c for c in X.columns if c not in CAT]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    pre = build_preprocessor(num_cols)
    Xt_tr = pre.fit_transform(X_tr)
    Xt_te = pre.transform(X_te)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)

    def make(params):
        return XGBClassifier(objective="multi:softprob", eval_metric="mlogloss",
                             random_state=42, n_jobs=-1, **params)

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
        }
        return cross_val_score(make(params), Xt_tr, y_tr, cv=cv, scoring="f1_macro").mean()

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("risklens-vendor-risk")

    # baseline for comparison
    base = make({}).fit(Xt_tr, y_tr)
    base_f1 = f1_score(y_te, base.predict(Xt_te), average="macro")

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials)

    best = make(study.best_params).fit(Xt_tr, y_tr)
    proba = best.predict_proba(Xt_te)
    pred = proba.argmax(1)
    metrics = {
        "baseline_f1_macro": base_f1,
        "tuned_f1_macro": f1_score(y_te, pred, average="macro"),
        "roc_auc_ovr": roc_auc_score(y_te, proba, multi_class="ovr"),
        "cv_f1_macro_best": study.best_value,
    }

    with mlflow.start_run(run_name="xgb-optuna"):
        mlflow.log_params(study.best_params)
        mlflow.log_metrics(metrics)
        mlflow.log_dict(classification_report(y_te, pred, target_names=LABELS, output_dict=True),
                        "classification_report.json")

    joblib.dump({"pre": pre, "model": best, "labels": LABELS,
                 "raw_columns": list(X.columns)}, "models/risklens.joblib")
    with open("models/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))
    print(classification_report(y_te, pred, target_names=LABELS))

if __name__ == "__main__":
    main()