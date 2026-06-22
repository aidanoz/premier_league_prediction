import pandas as pd
import ast
import os

df = pd.read_csv('data/raw/understat_xg.csv')

# Parse the nested dictionary columns
df['h'] = df['h'].apply(ast.literal_eval)
df['a'] = df['a'].apply(ast.literal_eval)
df['xG'] = df['xG'].apply(ast.literal_eval)
df['goals'] = df['goals'].apply(ast.literal_eval)

# Extract what we need
df['HomeTeam'] = df['h'].apply(lambda x: x['title'])
df['AwayTeam'] = df['a'].apply(lambda x: x['title'])
df['xG_home'] = df['xG'].apply(lambda x: float(x['h']))
df['xG_away'] = df['xG'].apply(lambda x: float(x['a']))
df['Date'] = pd.to_datetime(df['datetime']).dt.date.astype(str)

# Keep only completed matches
df = df[df['isResult'] == True]

# Keep only what we need
xg_clean = df[['Date', 'HomeTeam', 'AwayTeam', 'xG_home', 'xG_away', 'Season']]

xg_clean.to_csv(os.path.join('data', 'raw', 'understat_xg_clean.csv'), index=False)
print(f"Saved {len(xg_clean)} matches")
print(xg_clean.head())