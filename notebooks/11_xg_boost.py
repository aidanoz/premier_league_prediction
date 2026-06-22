import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import LabelEncoder
import pickle
import os

df = pd.read_csv('data/processed/train_final.csv')

features = [
    'H_AvgGF_y', 'H_AvgGA_y', 'H_AvgShotF_y', 'H_AvgShotA_y',
    'H_AvgSHTF_y', 'H_AvgSHTA_y', 'H_AvgxGF', 'H_AvgxGA', 'H_AvgPts_y',
    'A_AvgGF_y', 'A_AvgGA_y', 'A_AvgShotF_y', 'A_AvgShotA_y',
    'A_AvgSHTF_y', 'A_AvgSHTA_y', 'A_AvgxGF', 'A_AvgxGA', 'A_AvgPts_y', 
    'B365H', 'B365D', 'B365A'
]

X = df[features]
y = df['FTR']

# XGBoost needs numeric labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)
print(f"Classes: {le.classes_}")

tscv = TimeSeriesSplit(n_splits=5)

model = XGBClassifier(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.05,
    subsample=0.7,
    colsample_bytree=0.7,
    min_child_weight=10,
    gamma=1,
    eval_metric='mlogloss',
    random_state=42,
    n_jobs=-1
)

# Cross validation
cv_scores = cross_val_score(model, X, y_encoded, cv=tscv, scoring='accuracy')
print(f"\nCV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
print(f"CV Scores: {cv_scores}")

# Train on full set
model.fit(X, y_encoded)
y_pred = model.predict(X)
y_pred_labels = le.inverse_transform(y_pred)

print(f"\nTraining Accuracy: {accuracy_score(y, y_pred_labels):.4f}")
print(f"\nClassification Report:")
print(classification_report(y, y_pred_labels))
print(f"\nConfusion Matrix:")
print(confusion_matrix(y, y_pred_labels, labels=['H', 'D', 'A']))

# Save model and encoder
with open('models/xgboost.pkl', 'wb') as f:
    pickle.dump((model, le), f)
print("\nModel saved to models/xgboost.pkl")