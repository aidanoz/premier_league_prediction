import pandas as pd
import os

# Load both datasets
xg = pd.read_csv('data/raw/understat_xg_clean.csv')
train = pd.read_csv('data/processed/train_features.csv')

# Team name mapping (Understat -> Football-Data)
name_map = {
    'Manchester City': 'Man City',
    'Manchester United': 'Man United',
    'Newcastle United': 'Newcastle',
    'West Bromwich Albion': 'West Brom',
    'Wolverhampton Wanderers': 'Wolves',
    'Nottingham Forest': 'Nott\'m Forest',
    'Leeds': 'Leeds',
    'Brentford': 'Brentford',
}

xg['HomeTeam'] = xg['HomeTeam'].replace(name_map)
xg['AwayTeam'] = xg['AwayTeam'].replace(name_map)

# Standardise date format
xg['Date'] = pd.to_datetime(xg['Date']).dt.strftime('%Y-%m-%d')
train['Date'] = pd.to_datetime(train['Date']).dt.strftime('%Y-%m-%d')

# Merge
merged = train.merge(xg[['Date', 'HomeTeam', 'AwayTeam', 'xG_home', 'xG_away']],
                     on=['Date', 'HomeTeam', 'AwayTeam'],
                     how='left')

print(f"Rows before: {len(train)}, after: {len(merged)}")
print(f"xG missing: {merged['xG_home'].isnull().sum()}")
print(merged[['HomeTeam', 'AwayTeam', 'FTR', 'xG_home', 'xG_away']].head(10))

merged.to_csv('data/processed/train_with_xg.csv', index=False)
print("Saved train_with_xg.csv")