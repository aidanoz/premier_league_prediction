from understatapi import UnderstatClient
import pandas as pd
import os

seasons = ['2020', '2021', '2022', '2023', '2024']
all_matches = []

understat = UnderstatClient()

for season in seasons:
    print(f"Fetching {season}...")
    matches = understat.league(league="EPL").get_match_data(season=season)
    df = pd.DataFrame(matches)
    df['Season'] = season
    all_matches.append(df)

xg_data = pd.concat(all_matches, ignore_index=True)
print(xg_data.columns.tolist())
print(xg_data.head())
xg_data.to_csv(os.path.join('data', 'raw', 'understat_xg.csv'), index=False)
print(f"Saved {len(xg_data)} matches")