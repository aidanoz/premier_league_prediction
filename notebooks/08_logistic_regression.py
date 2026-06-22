import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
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

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# TimeSeriesSplit cross validation
tscv = TimeSeriesSplit(n_splits=5)

model = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)

# Cross validation accuracy
cv_scores = cross_val_score(model, X_scaled, y, cv=tscv, scoring='accuracy')
print(f"CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
print(f"CV Scores: {cv_scores}")

# Train on full training set and evaluate
model.fit(X_scaled, y)
y_pred = model.predict(X_scaled)

print(f"\nTraining Accuracy: {accuracy_score(y, y_pred):.4f}")
print(f"\nClassification Report:")
print(classification_report(y, y_pred))
print(f"\nConfusion Matrix:")
print(confusion_matrix(y, y_pred, labels=['H', 'D', 'A']))

# Save model
import pickle
with open('models/logistic_regression.pkl', 'wb') as f:
    pickle.dump((model, scaler), f)
print("\nModel saved to models/logistic_regression.pkl")