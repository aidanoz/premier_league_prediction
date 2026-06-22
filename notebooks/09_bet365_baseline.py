import pandas as pd
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv('data/processed/train_final.csv')

# Drop rows where B365 odds are missing
df = df.dropna(subset=['B365H', 'B365D', 'B365A'])

# Lowest odds = highest implied probability = their prediction
df['B365_pred'] = df[['B365H', 'B365D', 'B365A']].idxmin(axis=1).map({
    'B365H': 'H', 'B365D': 'D', 'B365A': 'A'
})

print(f"Matches: {len(df)}")
print(f"\nBet365 Accuracy: {accuracy_score(df['FTR'], df['B365_pred']):.4f}")
print(f"\nClassification Report:")
print(classification_report(df['FTR'], df['B365_pred']))
print(f"\nBet365 prediction distribution:")
print(df['B365_pred'].value_counts())