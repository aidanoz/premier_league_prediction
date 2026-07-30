"""
load_elo.py

Loads the Kaggle "Club Football Match Data" dataset, filters to the
Premier League, and prepares train/holdout splits with Elo, form, and
odds features ready for modelling.

Data source: Matches.csv (Football-Data.co.uk results + ClubElo ratings,
already joined). See: kaggle.com/datasets/adamgbor/club-football-match-data-2000-2025
"""

import pandas as pd

RAW_PATH = "data/raw/Matches.csv"  # adjust to wherever you put the file
XG_PATH = "data/raw/understat_xg_clean.csv"  # adjust to wherever you put the file

FEATURE_COLS = [
    "HomeElo", "AwayElo",
    "Form5Home", "Form5Away",
    "OddHome", "OddDraw", "OddAway",
]
TARGET_COL = "FTResult"

# Understat uses full club names; Matches.csv uses Football-Data.co.uk's
# shorter/abbreviated names. Map Understat -> Matches.csv naming.
XG_NAME_MAP = {
    "Manchester City": "Man City",
    "Manchester United": "Man United",
    "Newcastle United": "Newcastle",
    "Nottingham Forest": "Nott'm Forest",
    "West Bromwich Albion": "West Brom",
    "Wolverhampton Wanderers": "Wolves",
}

# Matches.csv itself is inconsistent for Forest across seasons.
MATCHES_NAME_FIX = {
    "Nottm Forest": "Nott'm Forest",
}


def load_premier_league(path: str = RAW_PATH) -> pd.DataFrame:
    """Load Matches.csv and filter to Premier League (Division == 'E0')."""
    df = pd.read_csv(path, low_memory=False)
    epl = df[df["Division"] == "E0"].copy()

    epl["MatchDate"] = pd.to_datetime(epl["MatchDate"])
    epl["HomeTeam"] = epl["HomeTeam"].replace(MATCHES_NAME_FIX)
    epl["AwayTeam"] = epl["AwayTeam"].replace(MATCHES_NAME_FIX)
    epl = epl.sort_values("MatchDate").reset_index(drop=True)

    return epl


def load_xg_rolling(path: str = XG_PATH, window: int = 5) -> pd.DataFrame:
    """
    Load Understat xG data and compute each team's rolling average
    xG-for and xG-against over their last `window` matches, as of
    just before each match date (no leakage - uses shift(1)).

    Returns a long dataframe: Date, Team, RollingXGFor, RollingXGAgainst
    ready to merge back onto Matches.csv twice (once for home, once for away).
    """
    xg = pd.read_csv(path)
    xg["Date"] = pd.to_datetime(xg["Date"])
    xg["HomeTeam"] = xg["HomeTeam"].replace(XG_NAME_MAP)
    xg["AwayTeam"] = xg["AwayTeam"].replace(XG_NAME_MAP)

    # reshape to one row per team per match (for + against)
    home_rows = xg[["Date", "HomeTeam", "xG_home", "xG_away"]].rename(
        columns={"HomeTeam": "Team", "xG_home": "xG_for", "xG_away": "xG_against"}
    )
    away_rows = xg[["Date", "AwayTeam", "xG_away", "xG_home"]].rename(
        columns={"AwayTeam": "Team", "xG_away": "xG_for", "xG_home": "xG_against"}
    )
    long_df = pd.concat([home_rows, away_rows]).sort_values(["Team", "Date"])

    # shift(1) before rolling so the current match's own xG isn't included
    long_df["RollingXGFor"] = (
        long_df.groupby("Team")["xG_for"]
        .apply(lambda s: s.shift(1).rolling(window, min_periods=1).mean())
        .reset_index(level=0, drop=True)
    )
    long_df["RollingXGAgainst"] = (
        long_df.groupby("Team")["xG_against"]
        .apply(lambda s: s.shift(1).rolling(window, min_periods=1).mean())
        .reset_index(level=0, drop=True)
    )

    return long_df[["Date", "Team", "RollingXGFor", "RollingXGAgainst"]]


def merge_xg_features(matches_df: pd.DataFrame, xg_rolling: pd.DataFrame) -> pd.DataFrame:
    """Merge rolling xG features onto matches for both home and away teams."""
    df = matches_df.merge(
        xg_rolling.rename(columns={
            "Team": "HomeTeam", "RollingXGFor": "HomeXGFor5", "RollingXGAgainst": "HomeXGAgainst5"
        }),
        left_on=["MatchDate", "HomeTeam"], right_on=["Date", "HomeTeam"], how="left",
    ).drop(columns=["Date"])

    df = df.merge(
        xg_rolling.rename(columns={
            "Team": "AwayTeam", "RollingXGFor": "AwayXGFor5", "RollingXGAgainst": "AwayXGAgainst5"
        }),
        left_on=["MatchDate", "AwayTeam"], right_on=["Date", "AwayTeam"], how="left",
    ).drop(columns=["Date"])

    return df


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features on top of the raw columns."""
    df = df.copy()
    df["EloDiff"] = df["HomeElo"] - df["AwayElo"]
    df["FormDiff"] = df["Form5Home"] - df["Form5Away"]

    if "HomeXGFor5" in df.columns:
        df["XGForDiff5"] = df["HomeXGFor5"] - df["AwayXGFor5"]
        df["XGAgainstDiff5"] = df["HomeXGAgainst5"] - df["AwayXGAgainst5"]
        # net xG (attack minus what they concede) is often more informative than either alone
        df["HomeXGNet5"] = df["HomeXGFor5"] - df["HomeXGAgainst5"]
        df["AwayXGNet5"] = df["AwayXGFor5"] - df["AwayXGAgainst5"]
        df["XGNetDiff5"] = df["HomeXGNet5"] - df["AwayXGNet5"]

    return df


def add_head_to_head_features(df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """
    For each match, compute the current home team's record against this
    exact opponent (any venue) over their last `window` meetings, using
    the full match history (not limited by the train/holdout split).

    Adds: H2HGoalDiff5 (avg goal diff from current home team's perspective),
    H2HWinRate5 (win rate), H2HMeetings (how many prior meetings found -
    low values mean the feature is less reliable, e.g. a newly promoted team).
    """
    df = df.copy()
    df["_pair_key"] = df.apply(lambda r: tuple(sorted([r["HomeTeam"], r["AwayTeam"]])), axis=1)
    df = df.sort_values("MatchDate").reset_index(drop=True)

    h2h_goal_diff = []
    h2h_win_rate = []
    h2h_meetings = []

    # history[pair_key] = list of (date, team_A_goals_diff_perspective, result_for_team_A)
    # stored consistently for whichever team is alphabetically first in the pair
    history = {}

    for _, row in df.iterrows():
        key = row["_pair_key"]
        home, away = row["HomeTeam"], row["AwayTeam"]
        team_a = key[0]  # alphabetically first team in the pair - fixed reference point

        past = history.get(key, [])[-window:]

        if past:
            # reorient each past meeting's goal diff to "current home team's perspective"
            if home == team_a:
                diffs = [d for d, _ in past]
                wins = [1 if r == "W" else 0.5 if r == "D" else 0 for _, r in past]
            else:
                diffs = [-d for d, _ in past]
                wins = [1 if r == "L" else 0.5 if r == "D" else 0 for _, r in past]
            h2h_goal_diff.append(sum(diffs) / len(diffs))
            h2h_win_rate.append(sum(wins) / len(wins))
            h2h_meetings.append(len(past))
        else:
            h2h_goal_diff.append(None)
            h2h_win_rate.append(None)
            h2h_meetings.append(0)

        # record this match from team_a's perspective for future lookups
        if pd.notna(row.get("FTHome")) and pd.notna(row.get("FTAway")):
            if home == team_a:
                diff = row["FTHome"] - row["FTAway"]
                result = "W" if diff > 0 else "L" if diff < 0 else "D"
            else:
                diff = row["FTAway"] - row["FTHome"]
                result = "W" if diff > 0 else "L" if diff < 0 else "D"
            history.setdefault(key, []).append((diff, result))

    df["H2HGoalDiff5"] = h2h_goal_diff
    df["H2HWinRate5"] = h2h_win_rate
    df["H2HMeetings"] = h2h_meetings

    # no prior meetings (e.g. newly promoted side) -> treat as neutral rather than drop
    df["H2HGoalDiff5"] = df["H2HGoalDiff5"].fillna(0)
    df["H2HWinRate5"] = df["H2HWinRate5"].fillna(1 / 3)

    return df.drop(columns=["_pair_key"])



def split_train_holdout(
    df: pd.DataFrame,
    train_start: str = "2020-08-01",
    train_end: str = "2024-08-01",
    holdout_end: str = "2025-08-01",
):
    """Split into training window and holdout season by date."""
    train = df[(df["MatchDate"] >= train_start) & (df["MatchDate"] < train_end)]
    holdout = df[(df["MatchDate"] >= train_end) & (df["MatchDate"] < holdout_end)]
    return train, holdout


def get_features_and_target(df: pd.DataFrame, feature_cols=None, target_col=TARGET_COL):
    """Split a dataframe into X (features) and y (target)."""
    if feature_cols is None:
        feature_cols = FEATURE_COLS + ["EloDiff", "FormDiff"]

    before = len(df)
    df = df.dropna(subset=feature_cols + [target_col])
    dropped = before - len(df)
    if dropped:
        print(f"Dropped {dropped} rows with missing values in features/target")

    X = df[feature_cols]
    y = df[target_col]
    return X, y


XG_FEATURE_COLS = ["XGForDiff5", "XGAgainstDiff5", "XGNetDiff5"]
H2H_FEATURE_COLS = ["H2HGoalDiff5", "H2HWinRate5"]


if __name__ == "__main__":
    epl = load_premier_league()

    xg_rolling = load_xg_rolling()
    epl = merge_xg_features(epl, xg_rolling)

    epl = add_head_to_head_features(epl)
    epl = add_engineered_features(epl)

    missing_xg = epl["HomeXGFor5"].isna().sum()
    print(f"Matches missing xG features (likely pre-2020/21 or name mismatch): {missing_xg} / {len(epl)}")
    print(f"Matches with zero prior head-to-head meetings: {(epl['H2HMeetings'] == 0).sum()} / {len(epl)}")

    train_df, holdout_df = split_train_holdout(epl)

    print(f"Total EPL matches: {len(epl)}")
    print(f"Train: {len(train_df)} matches ({train_df['MatchDate'].min()} to {train_df['MatchDate'].max()})")
    print(f"Holdout: {len(holdout_df)} matches ({holdout_df['MatchDate'].min()} to {holdout_df['MatchDate'].max()})")

    full_feature_cols = FEATURE_COLS + ["EloDiff", "FormDiff"] + XG_FEATURE_COLS + H2H_FEATURE_COLS
    X_train, y_train = get_features_and_target(train_df, feature_cols=full_feature_cols)
    X_holdout, y_holdout = get_features_and_target(holdout_df, feature_cols=full_feature_cols)

    print(f"X_train shape: {X_train.shape}")
    print(f"X_holdout shape: {X_holdout.shape}")
    print(X_train.head())