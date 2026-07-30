"""
backtest.py

Tests whether the model's probabilities find genuine value against
Bet365's odds - i.e. whether betting only where the model disagrees
with the market in a specific direction would have been profitable
on the 2024/25 holdout season.

Approach:
- Train Random Forest (best raw model from calibrate_models.py) on
  2020/21-2023/24.
- For each holdout match, get the model's probability for H/D/A and
  compare to Bet365's implied probability (after removing the
  overround - the bookmaker's built-in margin).
- Expected value of a bet = (model_prob * odds) - 1. Positive EV means
  the model thinks the outcome is more likely than the price implies.
- Only bet where EV clears a threshold (to allow for model noise -
  betting on every tiny edge is a good way to bet on your own error).
- Simulate flat staking and compare ROI to just backing every home
  favourite (a naive baseline) and to level-staking on everything.

This is a backtest, not a guarantee - it tells you whether this
specific model would have made money on this one season. One season
(380 matches) is a small sample for judging a betting strategy; treat
the result as a signal to investigate further, not a verdict.
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

from load_elo import (
    load_premier_league, add_engineered_features, add_head_to_head_features,
    split_train_holdout, get_features_and_target, load_xg_rolling,
    merge_xg_features, FEATURE_COLS, XG_FEATURE_COLS, H2H_FEATURE_COLS,
)

RF_PARAMS = {
    "n_estimators": 400, "min_samples_leaf": 40, "max_features": 0.5,
    "max_depth": 6, "random_state": 42,
}

EV_THRESHOLDS = [0.0, 0.02, 0.05, 0.08]  # test a few, don't just pick the flattering one
STAKE = 10  # flat stake per bet, in whatever currency you're using


def implied_probs(row):
    inv_h, inv_d, inv_a = 1 / row["OddHome"], 1 / row["OddDraw"], 1 / row["OddAway"]
    overround = inv_h + inv_d + inv_a
    return inv_h / overround, inv_d / overround, inv_a / overround


def run_backtest(holdout_df: pd.DataFrame, proba: np.ndarray, classes: list, ev_threshold: float):
    """
    proba columns follow `classes` order (from LabelEncoder, e.g. A, D, H).
    Returns per-bet records and summary stats.
    """
    outcome_cols = {"H": "OddHome", "D": "OddDraw", "A": "OddAway"}
    records = []

    for i, (_, row) in enumerate(holdout_df.iterrows()):
        model_probs = dict(zip(classes, proba[i]))

        for outcome, odd_col in outcome_cols.items():
            odds = row[odd_col]
            model_p = model_probs[outcome]
            ev = model_p * odds - 1

            if ev > ev_threshold:
                won = row["FTResult"] == outcome
                profit = STAKE * (odds - 1) if won else -STAKE
                records.append({
                    "Date": row["MatchDate"], "Home": row["HomeTeam"], "Away": row["AwayTeam"],
                    "BetOn": outcome, "Odds": odds, "ModelProb": model_p, "EV": ev,
                    "Won": won, "Profit": profit,
                })

    bets = pd.DataFrame(records)
    if bets.empty:
        return bets, {"n_bets": 0}

    summary = {
        "n_bets": len(bets),
        "win_rate": bets["Won"].mean(),
        "total_staked": len(bets) * STAKE,
        "total_profit": bets["Profit"].sum(),
        "roi_pct": 100 * bets["Profit"].sum() / (len(bets) * STAKE),
    }
    return bets, summary


def naive_baseline(holdout_df: pd.DataFrame):
    """Backing the bookmaker's favourite in every single match, flat stake."""
    profit = 0
    n = 0
    wins = 0
    for _, row in holdout_df.iterrows():
        odds_map = {"H": row["OddHome"], "D": row["OddDraw"], "A": row["OddAway"]}
        fav = min(odds_map, key=odds_map.get)  # lowest odds = favourite
        won = row["FTResult"] == fav
        profit += STAKE * (odds_map[fav] - 1) if won else -STAKE
        n += 1
        wins += won
    return {"n_bets": n, "win_rate": wins / n, "total_staked": n * STAKE,
            "total_profit": profit, "roi_pct": 100 * profit / (n * STAKE)}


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
    classes = list(le.classes_)  # e.g. ['A', 'D', 'H']

    rf = RandomForestClassifier(**RF_PARAMS)
    rf.fit(X_train, y_train_enc)
    proba = rf.predict_proba(X_holdout)

    # align holdout rows with the X/y used (rows with missing features were dropped)
    holdout_clean = holdout_df.loc[X_holdout.index]

    print(f"Backtesting on {len(holdout_clean)} holdout matches, flat stake={STAKE}\n")

    print(f"{'EV threshold':<15}{'Bets':<8}{'Win rate':<12}{'Staked':<12}{'Profit':<12}{'ROI %':<10}")
    print("-" * 69)
    for thresh in EV_THRESHOLDS:
        bets, summary = run_backtest(holdout_clean, proba, classes, thresh)
        if summary["n_bets"] == 0:
            print(f"{thresh:<15}{'0':<8}(no bets cleared this threshold)")
            continue
        print(f"{thresh:<15}{summary['n_bets']:<8}{summary['win_rate']:<12.3f}"
              f"{summary['total_staked']:<12.0f}{summary['total_profit']:<12.2f}{summary['roi_pct']:<10.2f}")

    baseline = naive_baseline(holdout_clean)
    print(f"\nBaseline - backing the bookmaker's favourite every match:")
    print(f"  Bets: {baseline['n_bets']}, Win rate: {baseline['win_rate']:.3f}, "
          f"ROI: {baseline['roi_pct']:.2f}%")

    # show the actual bets at a mid threshold so you can eyeball whether they look sane
    bets, _ = run_backtest(holdout_clean, proba, classes, 0.05)
    if not bets.empty:
        print(f"\nSample of bets placed at EV > 0.05 threshold:")
        print(bets[["Date", "Home", "Away", "BetOn", "Odds", "ModelProb", "EV", "Won", "Profit"]]
              .head(10).to_string(index=False))