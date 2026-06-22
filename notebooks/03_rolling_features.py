import pandas as pd
import os

seasons = {
    '2020-21': '2020-2021.csv',
    '2021-22': '2021-2022.csv',
    '2022-23': '2022-2023.csv',
    '2023-24': '2023-2024.csv',
}

dfs = []
for season, filename in seasons.items():
    path = os.path.join('data', 'raw', filename)
    df = pd.read_csv(path)
    df['Season'] = season
    dfs.append(df)

df = pd.concat(dfs, ignore_index=True)
df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)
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

# Rolling 5-match averages per team
def rolling_team_stats(df, window=5):
    teams = pd.concat([
        df[['Date', 'HomeTeam', 'FTHG', 'FTAG', 'HS', 'AS', 'HST', 'AST', 'HomePoints']].rename(
            columns={'HomeTeam': 'Team', 'FTHG': 'GF', 'FTAG': 'GA',
                     'HS': 'ShotF', 'AS': 'ShotA', 'HST': 'SHTF', 'AST': 'SHTA', 'HomePoints': 'Points'}),
        df[['Date', 'AwayTeam', 'FTAG', 'FTHG', 'AS', 'HS', 'AST', 'HST', 'AwayPoints']].rename(
            columns={'AwayTeam': 'Team', 'FTAG': 'GF', 'FTHG': 'GA',
                     'AS': 'ShotF', 'HS': 'ShotA', 'AST': 'SHTF', 'HST': 'SHTA', 'AwayPoints': 'Points'})
    ]).sort_values('Date')

    rolled = teams.groupby('Team')[['GF', 'GA', 'ShotF', 'ShotA', 'SHTF', 'SHTA', 'Points']].transform(
        lambda x: x.shift(1).rolling(window, min_periods=1).mean()
    )
    teams = pd.concat([teams[['Date', 'Team']], rolled], axis=1)
    return teams

stats = rolling_team_stats(df)

# Merge back onto main df
home_stats = stats.rename(columns={
    'Team': 'HomeTeam', 'GF': 'H_AvgGF', 'GA': 'H_AvgGA',
    'ShotF': 'H_AvgShotF', 'ShotA': 'H_AvgShotA',
    'SHTF': 'H_AvgSHTF', 'SHTA': 'H_AvgSHTA', 'Points': 'H_AvgPts'
})
away_stats = stats.rename(columns={
    'Team': 'AwayTeam', 'GF': 'A_AvgGF', 'GA': 'A_AvgGA',
    'ShotF': 'A_AvgShotF', 'ShotA': 'A_AvgShotA',
    'SHTF': 'A_AvgSHTF', 'SHTA': 'A_AvgSHTA', 'Points': 'A_AvgPts'
})

df = df.merge(home_stats, on=['Date', 'HomeTeam'], how='left')
df = df.merge(away_stats, on=['Date', 'AwayTeam'], how='left')

# Save processed data
df.to_csv(os.path.join('data', 'processed', 'train_features.csv'), index=False)
print(f"Saved {len(df)} rows with {df.shape[1]} columns")
print(df[['HomeTeam', 'AwayTeam', 'FTR', 'H_AvgPts', 'A_AvgPts', 'H_AvgGF', 'A_AvgGF']].head(10))