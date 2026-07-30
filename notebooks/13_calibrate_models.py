"""
calibrate_models.py

Calibrates each model's predicted probabilities using CalibratedClassifierCV,
then checks calibration quality (Brier score, reliability table) against
Bet365's implied probabilities on the 2024/25 holdout.

Why this matters for a betting application: accuracy tells you how often
the top prediction is right. Calibration tells you whether "I said 60%"
actually happens 60% of the time - which is what determines whether your
probabilities can be compared against bookmaker odds to find value bets.
An accurate-but-badly-calibrated model can still lose money; a
well-calibrated model is what a staking strategy needs.
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import log_loss, brier_score_loss
from xgboost import XGBClassifier

from load_elo import (
    load_premier_league, add_engineered_features, add_head_to_head_features,
    split_train_holdout, get_features_and_target, load_xg_rolling,
    merge_xg_features, FEATURE_COLS, XG_FEATURE_COLS, H2H_FEATURE_COLS,
)

TSCV = TimeSeriesSplit(n_splits=5)

# best params found by tune_models.py - update these if you re-tune with
# the new head-to-head features added
BEST_PARAMS = {
    "lr": {"C": 0.3, "penalty": "l1", "solver": "saga", "max_iter": 5000},
    "rf": {"n_estimators": 400, "min_samples_leaf": 40, "max_features": 0.5,
           "max_depth": 6, "random_state": 42},
    "xgb": {"subsample": 0.6, "n_estimators": 200, "min_child_weight": 5,
            "max_depth": 2, "learning_rate": 0.01, "colsample_bytree": 0.8,
            "eval_metric": "mlogloss", "random_state": 42},
}


def multiclass_brier(y_true_enc, proba, n_classes):
    """Brier score generalized to multiclass (one-hot vs predicted probs)."""
    one_hot = np.eye(n_classes)[y_true_enc]
    return np.mean(np.sum((proba - one_hot) ** 2, axis=1))


def reliability_table(y_true_enc, proba, class_idx, class_label, n_bins=5):
    """
    Bins predictions by predicted probability for one class and compares
    to the actual frequency of that class in each bin. A well-calibrated
    model has predicted ~= actual in every row.
    """
    p = proba[:, class_idx]
    actual = (y_true_enc == class_idx).astype(int)
    bins = pd.qcut(p, n_bins, duplicates="drop")
    df = pd.DataFrame({"bin": bins, "predicted": p, "actual": actual})
    table = df.groupby("bin", observed=True).agg(
        n=("actual", "size"),
        avg_predicted=("predicted", "mean"),
        actual_rate=("actual", "mean"),
    )
    print(f"\n  Reliability - {class_label}:")
    print(table.round(3).to_string())


def bet365_probs(df: pd.DataFrame):
    inv_home = 1 / df["OddHome"]
    inv_draw = 1 / df["OddDraw"]
    inv_away = 1 / df["OddAway"]
    overround = inv_home + inv_draw + inv_away
    return pd.DataFrame({
        "A": inv_away / overround, "D": inv_draw / overround, "H": inv_home / overround,
    }).values


if __name__ == "__main__":
    epl = load_premier_league()
    xg_rolling = load_xg_rolling()
    epl = merge_xg_features(epl, xg_rolling)
    epl = add_head_to_head_features(epl)
    epl = add_engineered_features(epl)

    train_df, holdout_df = split_train_holdout(epl)
    full_feature_cols = FEATURE_COLS + ["EloDiff", "FormDiff"] + XG_FEATURE_COLS + H2H_FEATURE_COLS

    X_train, y_train = get_features_and_target(train_df, feature_cols=full_feature_cols)
    X_holdout, y_holdout = get_features_and_target(holdout_df, feature_cols=full_feature_cols)

    le = LabelEncoder().fit(y_train)  # order: A, D, H
    y_train_enc = le.transform(y_train)
    y_holdout_enc = le.transform(y_holdout)
    n_classes = len(le.classes_)

    scaler = StandardScaler().fit(X_train)
    X_train_scaled = scaler.transform(X_train)
    X_holdout_scaled = scaler.transform(X_holdout)

    base_models = {
        "Logistic Regression": (LogisticRegression(**BEST_PARAMS["lr"]), True),
        "Random Forest": (RandomForestClassifier(**BEST_PARAMS["rf"]), False),
        "XGBoost": (XGBClassifier(**BEST_PARAMS["xgb"]), False),
    }

    results = []
    calibrated_proba = {}
    raw_proba_store = {}

    for name, (model, needs_scaling) in base_models.items():
        Xt = X_train_scaled if needs_scaling else X_train
        Xh = X_holdout_scaled if needs_scaling else X_holdout

        # uncalibrated
        model.fit(Xt, y_train_enc)
        raw_proba = model.predict_proba(Xh)
        raw_proba_store[name] = raw_proba

        # calibrated (isotonic, time-series CV so no leakage)
        calibrated = CalibratedClassifierCV(model, method="isotonic", cv=TSCV)
        calibrated.fit(Xt, y_train_enc)
        cal_proba = calibrated.predict_proba(Xh)
        calibrated_proba[name] = cal_proba

        results.append({
            "Model": f"{name} (raw)",
            "LogLoss": log_loss(y_holdout_enc, raw_proba),
            "Brier": multiclass_brier(y_holdout_enc, raw_proba, n_classes),
        })
        results.append({
            "Model": f"{name} (calibrated)",
            "LogLoss": log_loss(y_holdout_enc, cal_proba),
            "Brier": multiclass_brier(y_holdout_enc, cal_proba, n_classes),
        })

    # Bet365 benchmark on the same rows
    holdout_clean = holdout_df.dropna(subset=full_feature_cols + ["FTResult"])
    b365 = bet365_probs(holdout_clean)
    y_b365_enc = le.transform(holdout_clean["FTResult"])
    results.append({
        "Model": "Bet365 (implied prob.)",
        "LogLoss": log_loss(y_b365_enc, b365),
        "Brier": multiclass_brier(y_b365_enc, b365, n_classes),
    })

    print(f"\n{'Model':<32}{'Log Loss':<12}{'Brier':<12}")
    print("-" * 56)
    for r in results:
        print(f"{r['Model']:<32}{r['LogLoss']:<12.3f}{r['Brier']:<12.3f}")

    # reliability check for whichever proba set (raw or calibrated) actually
    # scored best - don't assume calibration helped, check
    all_proba = {f"{k} (raw)": v for k, v in raw_proba_store.items()}
    all_proba.update({f"{k} (calibrated)": v for k, v in calibrated_proba.items()})
    best_name = min(all_proba, key=lambda k: log_loss(y_holdout_enc, all_proba[k]))

    calibration_helped = "calibrated" in best_name
    print(f"\nBest probability set overall: {best_name}")
    if not calibration_helped:
        print(
            "Calibration did not improve on the raw model here - with only "
            f"~{len(X_train)} training matches, CalibratedClassifierCV's internal "
            "CV splits leave too little data per fold to fit a reliable correction. "
            "Raw probabilities are what to use for staking decisions unless you "
            "gather more training seasons."
        )

    print(f"\nReliability check for best model ({best_name}):")
    home_idx = list(le.classes_).index("H")
    reliability_table(y_holdout_enc, all_proba[best_name], home_idx, "Home Win", n_bins=5)