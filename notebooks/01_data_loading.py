import pandas as pd
import os
import glob

# Load all training seasons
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

train = pd.concat(dfs, ignore_index=True)

# Load holdout separately - don't touch until modelling is complete
holdout = pd.read_csv(os.path.join('data', 'raw', '2024-2025.csv'))
holdout['Season'] = '2024-25'

print(f"Training set: {len(train)} matches")
print(f"Holdout set: {len(holdout)} matches")
print(f"\nColumns: {list(train.columns)}")
print(f"\nMissing values:\n{train.isnull().sum()[train.isnull().sum() > 0]}")