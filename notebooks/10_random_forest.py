import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.inspection import permutation_importance
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pickle
import os

df = pd.read_csv('data/processed/train_final.csv')

features = [
    'H_AvgGF_y', 'H_AvgGA_y', 'H_AvgShotF_y', 'H_AvgShotA_y',
    'H_AvgSHTF_y', 'H_AvgSHTA_y', 'H_AvgxGF', 'H_AvgxGA', 'H_AvgPts_y',
    'A_AvgGF_y', 'A_AvgGA_y', 'A_AvgShotF_y', 'A_AvgShotA_y',
    'A_AvgSHTF_y', 'A_AvgSHTA_y', 'A_AvgxGF', 'A_AvgxGA', 'A_AvgPts_y'
]

X = df[features]
y = df['FTR']

# TimeSeriesSplit cross validation
tscv = TimeSeriesSplit(n_splits=5)

model = RandomForestClassifier(
    n_estimators=500,
    max_depth=5,
    min_samples_split=20,
    min_samples_leaf=10,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)

# Cross validation
cv_scores = cross_val_score(model, X, y, cv=tscv, scoring='accuracy')
print(f"CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
print(f"CV Scores: {cv_scores}")

# Train on full training set
model.fit(X, y)
y_pred = model.predict(X)

print(f"\nTraining Accuracy: {accuracy_score(y, y_pred):.4f}")
print(f"\nClassification Report:")
print(classification_report(y, y_pred))
print(f"\nConfusion Matrix:")
print(confusion_matrix(y, y_pred, labels=['H', 'D', 'A']))

# Permutation importance
print("\nCalculating permutation importance...")
perm_imp = permutation_importance(model, X, y, n_repeats=10, random_state=42)

perm_df = pd.DataFrame({
    'Feature': features,
    'Importance': perm_imp.importances_mean,
    'Std': perm_imp.importances_std
}).sort_values('Importance', ascending=False)

print("\nPermutation Feature Importance:")
print(perm_df.to_string())

plt.figure(figsize=(10, 6))
plt.barh(perm_df['Feature'], perm_df['Importance'])
plt.xlabel('Mean Accuracy Decrease')
plt.title('Random Forest Permutation Importance')
plt.tight_layout()
plt.savefig('outputs/rf_permutation_importance.png')
print("\nPlot saved to outputs/rf_permutation_importance.png")

# Save model
with open('models/random_forest.pkl', 'wb') as f:
    pickle.dump(model, f)
print("Model saved to models/random_forest.pkl")