import pandas as pd
import os

df = pd.read_csv('data/processed/train_with_xg.csv')
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date').reset_index(drop=True)

# Points from result
def get_points(result, is_home):
    if result == 'H':
        return 3 if is_home else 0
    elif result == 'A':
        return 0 if is_home else 3
    else:
        return 1

df['HomePoints'] = df.apply(lambda x: get_points(x['FTR'], True), axis=1)
df['AwayPoints'] = df.apply(lambda x: get_points(x['FTR'], False), axis=1)

# Build per-team match records including xG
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
        lambda x: x.shift(1).rolling(window, min_periods=1).mean()
    )
    
    return pd.concat([teams[['Date', 'Team']], rolled], axis=1)

stats = rolling_team_stats(df)

# Merge home stats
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

# Drop rows with NaN rolling features (early season matches)
df = df.dropna(subset=['H_AvgxGF', 'A_AvgxGF'])

#ELO RATINGS
def expected_score(r_a, r_b):
    return 1 / (1 + 10 ** ((r_b - r_a) / 400))

def calculate_elo(df, k=32, home_advantage=65):
    

df.to_csv('data/processed/train_final.csv', index=False)
print(f"Saved {len(df)} rows with {df.shape[1]} columns")
print(df[['HomeTeam', 'AwayTeam', 'FTR', 'H_AvgxGF', 'A_AvgxGF']].head(10))