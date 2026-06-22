import pandas as pd
import pickle
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Load saved model
with open('models/logistic_regression.pkl', 'rb') as f:
    model, scaler = pickle.load(f)

features = [
    'H_AvgGF_y', 'H_AvgGA_y', 'H_AvgShotF_y', 'H_AvgShotA_y',
    'H_AvgSHTF_y', 'H_AvgSHTA_y', 'H_AvgxGF', 'H_AvgxGA', 'H_AvgPts_y',
    'A_AvgGF_y', 'A_AvgGA_y', 'A_AvgShotF_y', 'A_AvgShotA_y',
    'A_AvgSHTF_y', 'A_AvgSHTA_y', 'A_AvgxGF', 'A_AvgxGA', 'A_AvgPts_y'
]

coefficients = pd.DataFrame({
    'Feature': features,
    'H_coef': model.coef_[0],
    'D_coef': model.coef_[1],
    'A_coef': model.coef_[2]
})

coefficients['Importance'] = coefficients[['H_coef', 'D_coef', 'A_coef']].abs().mean(axis=1)
coefficients = coefficients.sort_values('Importance', ascending=False)

print("\nFeature Importance:")
print(coefficients[['Feature', 'Importance']].to_string())

plt.figure(figsize=(10, 6))
plt.barh(coefficients['Feature'], coefficients['Importance'])
plt.xlabel('Mean Absolute Coefficient')
plt.title('Logistic Regression Feature Importance')
plt.tight_layout()
plt.savefig('outputs/lr_feature_importance.png')
print("\nPlot saved to outputs/lr_feature_importance.png")