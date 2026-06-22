import pandas as pd
import os

# Load training data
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

# Convert date and sort chronologically
df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)
df = df.sort_values('Date').reset_index(drop=True)

# Target variable
df['Result'] = df['FTR']  # H, D, A

# Select only the columns we need
cols = ['Date', 'Season', 'HomeTeam', 'AwayTeam',
        'FTHG', 'FTAG', 'FTR',
        'HS', 'AS', 'HST', 'AST',
        'HF', 'AF', 'HC', 'AC',
        'HY', 'AY', 'HR', 'AR',
        'B365H', 'B365D', 'B365A']

df = df[cols]

print(df.shape)
print(df.head())
print(df['FTR'].value_counts())