import pandas as pd
import numpy as np
import json
from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

# ── Load raw data ──────────────────────────────────────────────
df = pd.read_csv('data/processed/train_with_xg.csv')
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date').reset_index(drop=True)

# ── Points helper ──────────────────────────────────────────────
def get_points(result, is_home):
    if result == 'H':
        return 3 if is_home else 0
    elif result == 'A':
        return 0 if is_home else 3
    else:
        return 1

df['HomePoints'] = df.apply(lambda x: get_points(x['FTR'], True), axis=1)
df['AwayPoints'] = df.apply(lambda x: get_points(x['FTR'], False), axis=1)

# ── Rolling stats ──────────────────────────────────────────────
def rolling_team_stats(df, window=5):
    home = df[['Date', 'HomeTeam', 'FTHG', 'FTAG', 'HS', 'AS', 'HST', 'AST',
               'xG_home', 'xG_away', 'HomePoints']].rename(columns={
        'HomeTeam': 'Team', 'FTHG': 'GF', 'FTAG': 'GA',
        'HS': 'ShotF', 'AS': 'ShotA', 'HST': 'SHTF', 'AST': 'SHTA',
        'xG_home': 'xGF', 'xG_away': 'xGA', 'HomePoints': 'Points'
    })
    away = df[['Date', 'AwayTeam', 'FTAG', 'FTHG', 'AS', 'HS', 'AST', 'HST',
               'xG_away', 'xG_home', 'AwayPoints']].rename(columns={
        'AwayTeam': 'Team', 'FTAG': 'GF', 'FTHG': 'GA',
        'AS': 'ShotF', 'HS': 'ShotA', 'AST': 'SHTF', 'HST': 'SHTA',
        'xG_away': 'xGF', 'xG_home': 'xGA', 'AwayPoints': 'Points'
    })
    teams = pd.concat([home, away]).sort_values('Date')
    rolled = teams.groupby('Team')[['GF', 'GA', 'ShotF', 'ShotA',
                                    'SHTF', 'SHTA', 'xGF', 'xGA', 'Points']].transform(
        lambda x: x.shift(1).rolling(5, min_periods=1).mean()
    )
    return pd.concat([teams[['Date', 'Team']], rolled], axis=1)

stats = rolling_team_stats(df)

home_stats = stats.rename(columns={
    'Team': 'HomeTeam', 'GF': 'H_AvgGF', 'GA': 'H_AvgGA',
    'ShotF': 'H_AvgShotF', 'ShotA': 'H_AvgShotA',
    'SHTF': 'H_AvgSHTF', 'SHTA': 'H_AvgSHTA',
    'xGF': 'H_AvgxGF', 'xGA': 'H_AvgxGA', 'Points': 'H_AvgPts'
})
away_stats = stats.rename(columns={
    'Team': 'AwayTeam', 'GF': 'A_AvgGF', 'GA': 'A_AvgGA',
    'ShotF': 'A_AvgShotF', 'ShotA': 'A_AvgShotA',
    'SHTF': 'A_AvgSHTF', 'SHTA': 'A_AvgSHTA',
    'xGF': 'A_AvgxGF', 'xGA': 'A_AvgxGA', 'Points': 'A_AvgPts'
})

df = df.merge(home_stats, on=['Date', 'HomeTeam'], how='left')
df = df.merge(away_stats, on=['Date', 'AwayTeam'], how='left')
df = df.dropna(subset=['H_AvgxGF', 'A_AvgxGF'])

# ── Elo functions ──────────────────────────────────────────────
def expected_score(r_a, r_b):
    return 1 / (1 + 10 ** ((r_b - r_a) / 400))

def calculate_elo(df, k=32, home_advantage=65):
    elos = {}
    home_elos, away_elos = [], []
    for _, row in df.iterrows():
        h, a = row['HomeTeam'], row['AwayTeam']
        if h not in elos: elos[h] = 1500
        if a not in elos: elos[a] = 1500
        home_elos.append(elos[h])
        away_elos.append(elos[a])
        exp_h = expected_score(elos[h] + home_advantage, elos[a])
        if row['FTR'] == 'H':   act_h, act_a = 1, 0
        elif row['FTR'] == 'D': act_h, act_a = 0.5, 0.5
        else:                   act_h, act_a = 0, 1
        elos[h] = elos[h] + k * (act_h - exp_h)
        elos[a] = elos[a] + k * (act_a - (1 - exp_h))
    df = df.copy()
    df['H_Elo'] = home_elos
    df['A_Elo'] = away_elos
    return df, elos


# ── Grid search ────────────────────────────────────────────────
FEATURE_COLS = [
    'H_AvgGF_y', 'H_AvgGA_y', 'H_AvgxGF', 'H_AvgxGA', 'H_AvgPts_y',
    'A_AvgGF_y', 'A_AvgGA_y', 'A_AvgxGF', 'A_AvgxGA', 'A_AvgPts_y',
    'H_Elo', 'A_Elo', 'Elo_diff'
]

le = LabelEncoder()

def evaluate_elo_params(df, k, home_advantage):
    df_test, _ = calculate_elo(df.copy(), k=k, home_advantage=home_advantage)
    df_test['Elo_diff'] = df_test['H_Elo'] - df_test['A_Elo']
    df_test = df_test.dropna(subset=FEATURE_COLS)
    X = df_test[FEATURE_COLS]
    y = le.fit_transform(df_test['FTR'])
    tscv = TimeSeriesSplit(n_splits=3)
    scores = []
    for train_idx, val_idx in tscv.split(X):
        model = LogisticRegression(max_iter=1000, random_state=42)
        model.fit(X.iloc[train_idx], y[train_idx])
        scores.append(accuracy_score(y[val_idx], model.predict(X.iloc[val_idx])))
    return np.mean(scores)

k_values    = [24, 32, 40, 50]
ha_values   = [30, 50, 65, 80]
results     = []
best_score  = 0
best_params = {'k': 32, 'home_advantage': 65}

print("Searching Elo params...")
for k in k_values:
    for ha in ha_values:
        score = evaluate_elo_params(df, k, ha)
        results.append({'K': k, 'HomeAdvantage': ha, 'CV': round(score, 4)})
        print(f"K={k}, HA={ha} → {score:.4f}")
        if score > best_score:
            best_score = score
            best_params = {'k': k, 'home_advantage': ha}

print("\nResults grid:")
print(pd.DataFrame(results).pivot(index='K', columns='HomeAdvantage', values='CV'))
print(f"\nBest: K={best_params['k']}, HA={best_params['home_advantage']} → {best_score:.4f}")

with open('data/processed/best_elo_params.json', 'w') as f:
    json.dump(best_params, f)
print("Saved best_elo_params.json")