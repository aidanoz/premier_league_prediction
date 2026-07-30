"""
tune_models.py

Hyperparameter tuning for the three models using TimeSeriesSplit
cross-validation on the training set only (2020/21-2023/24). Football
data is sequential, so a normal random K-fold would let the model
"see" future matches during tuning - TimeSeriesSplit avoids that by
always validating on a later chunk than it trained on.

Evaluates the tuned models on the untouched 2024/25 holdout at the end.
"""

import warnings
warnings.filterwarnings("ignore")

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, log_loss
from xgboost import XGBClassifier

from load_elo import (
    load_premier_league, add_engineered_features, add_head_to_head_features,
    split_train_holdout, get_features_and_target, load_xg_rolling,
    merge_xg_features, FEATURE_COLS, XG_FEATURE_COLS, H2H_FEATURE_COLS,
)

TSCV = TimeSeriesSplit(n_splits=5)
N_ITER = 30  # randomized search iterations per model
RANDOM_STATE = 42


def tune_logistic_regression(X_train, y_train):
    param_dist = {
        "C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30],
        "penalty": ["l1", "l2"],
        "solver": ["saga"],  # supports l1, l2, and multiclass
    }
    search = RandomizedSearchCV(
        LogisticRegression(max_iter=5000),
        param_dist, n_iter=16, cv=TSCV, scoring="neg_log_loss",
        random_state=RANDOM_STATE, n_jobs=-1,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_, search.best_params_


def tune_random_forest(X_train, y_train):
    param_dist = {
        "n_estimators": [200, 300, 400, 600],
        "max_depth": [3, 4, 5, 6, 8, None],
        "min_samples_leaf": [1, 5, 10, 20, 40],
        "max_features": ["sqrt", "log2", 0.5, None],
    }
    search = RandomizedSearchCV(
        RandomForestClassifier(random_state=RANDOM_STATE),
        param_dist, n_iter=N_ITER, cv=TSCV, scoring="neg_log_loss",
        random_state=RANDOM_STATE, n_jobs=-1,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_, search.best_params_


def tune_xgboost(X_train, y_train):
    param_dist = {
        "n_estimators": [100, 200, 300, 500],
        "max_depth": [2, 3, 4, 5, 6],
        "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
        "subsample": [0.6, 0.8, 1.0],
        "colsample_bytree": [0.6, 0.8, 1.0],
        "min_child_weight": [1, 5, 10, 20],
    }
    search = RandomizedSearchCV(
        XGBClassifier(eval_metric="mlogloss", random_state=RANDOM_STATE),
        param_dist, n_iter=N_ITER, cv=TSCV, scoring="neg_log_loss",
        random_state=RANDOM_STATE, n_jobs=-1,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_, search.best_params_


def evaluate(model, X_holdout, y_holdout, scale=False, scaler=None):
    X_eval = scaler.transform(X_holdout) if scale else X_holdout
    preds = model.predict(X_eval)
    proba = model.predict_proba(X_eval)
    return {
        "accuracy": accuracy_score(y_holdout, preds),
        "log_loss": log_loss(y_holdout, proba),
    }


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

    le = LabelEncoder().fit(y_train)
    y_train_enc = le.transform(y_train)
    y_holdout_enc = le.transform(y_holdout)

    scaler = StandardScaler().fit(X_train)
    X_train_scaled = scaler.transform(X_train)

    print("Tuning Logistic Regression...")
    lr_best, lr_params = tune_logistic_regression(X_train_scaled, y_train_enc)
    print(f"  Best params: {lr_params}")

    print("Tuning Random Forest...")
    rf_best, rf_params = tune_random_forest(X_train, y_train_enc)
    print(f"  Best params: {rf_params}")

    print("Tuning XGBoost...")
    xgb_best, xgb_params = tune_xgboost(X_train, y_train_enc)
    print(f"  Best params: {xgb_params}")

    results = {
        "Logistic Regression (tuned)": evaluate(lr_best, X_holdout, y_holdout_enc, scale=True, scaler=scaler),
        "Random Forest (tuned)": evaluate(rf_best, X_holdout, y_holdout_enc),
        "XGBoost (tuned)": evaluate(xgb_best, X_holdout, y_holdout_enc),
    }

    print(f"\n{'Model':<30}{'Accuracy':<12}{'Log Loss':<12}")
    print("-" * 54)
    for name, metrics in results.items():
        print(f"{name:<30}{metrics['accuracy']:<12.3f}{metrics['log_loss']:<12.3f}")