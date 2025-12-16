# ============================================================================
# Delhi Rain Prediction - Machine Learning Model Comparison Project
# ============================================================================
# This script applies 3 Regression Models and 3 Classification Models
# and compares their performance using various metrics
# ============================================================================

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    classification_report, confusion_matrix, roc_auc_score, roc_curve,
    mean_squared_error, mean_absolute_error, r2_score
)

# Regression Models
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

# Classification Models
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

# ============================================================================
# STEP 1: DATA LOADING AND PREPROCESSING
# ============================================================================

print("="*70)
print("STEP 1: Loading and Preprocessing Data")
print("="*70)

# Load the dataset
df = pd.read_csv("Dehli rain prediction day wise.xls")

print("\nDataset Shape:", df.shape)
print("\nDataset Info:")
df.info()

print("\nDataset Description:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

# Handle missing values in Temp Max and Temp Min
df['Temp Max'] = df.groupby('Month')['Temp Max'].transform(lambda x: x.fillna(x.median()))
df['Temp Min'] = df.groupby('Month')['Temp Min'].transform(lambda x: x.fillna(x.median()))

# Recalculate Temp_diff
df['Temp_diff'] = df['Temp Max'] - df['Temp Min']

# Drop rows where both Rain and Has_rained are null
df = df.dropna(subset=['Rain', 'Has_rained'], how='all')

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# Data type conversions
df["Rain"] = df["Rain"].replace("Tr", 0)
df["Rain"] = pd.to_numeric(df["Rain"], errors="coerce")

# Clean Has_rained column
df["Has_rained"] = df["Has_rained"].astype(str).str.strip().str.title()
df["Has_rained"] = df["Has_rained"].replace({
    "Yes": "Yes",
    "No": "No",
    "1": "Yes",
    "0": "No",
    "Nan": np.nan,
    "": np.nan
})

# Ensure numeric columns are numeric
numeric_cols = ["Temp Max", "Temp Min", "Temp_diff", "Month", "Year", "Day", "Week"]
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Drop remaining null values
df = df.dropna().reset_index(drop=True)

print("\nFinal Dataset Shape:", df.shape)
print("\nFirst 10 rows:")
print(df.head(10))

# ============================================================================
# STEP 2: PREPARE DATA FOR REGRESSION (Predicting Rain Amount)
# ============================================================================

print("\n" + "="*70)
print("STEP 2: Preparing Data for Regression Task")
print("="*70)

# Features for regression
X_reg = df[["Temp Max", "Temp Min", "Temp_diff", "Month", "Year", "Day", "Week"]]
y_reg = df["Rain"]

# Train-test split for regression
X_reg_train, X_reg_test, y_reg_train, y_reg_test = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)

print(f"\nRegression Training Set: {X_reg_train.shape[0]} samples")
print(f"Regression Test Set: {X_reg_test.shape[0]} samples")

# Scale features for regression
scaler_reg = StandardScaler()
X_reg_train_scaled = scaler_reg.fit_transform(X_reg_train)
X_reg_test_scaled = scaler_reg.transform(X_reg_test)

# ============================================================================
# STEP 3: TRAIN REGRESSION MODELS
# ============================================================================

print("\n" + "="*70)
print("STEP 3: Training Regression Models")
print("="*70)

# Dictionary to store regression results
regression_results = {}

# Model 1: Linear Regression
print("\n--- Training Linear Regression ---")
lr_model = LinearRegression()
lr_model.fit(X_reg_train_scaled, y_reg_train)
lr_pred = lr_model.predict(X_reg_test_scaled)

lr_mse = mean_squared_error(y_reg_test, lr_pred)
lr_rmse = np.sqrt(lr_mse)
lr_mae = mean_absolute_error(y_reg_test, lr_pred)
lr_r2 = r2_score(y_reg_test, lr_pred)

regression_results['Linear Regression'] = {
    'model': lr_model,
    'predictions': lr_pred,
    'MSE': lr_mse,
    'RMSE': lr_rmse,
    'MAE': lr_mae,
    'R2': lr_r2
}

print(f"MSE: {lr_mse:.4f}")
print(f"RMSE: {lr_rmse:.4f}")
print(f"MAE: {lr_mae:.4f}")
print(f"R² Score: {lr_r2:.4f}")

# Model 2: Random Forest Regressor
print("\n--- Training Random Forest Regressor ---")
rf_reg_model = RandomForestRegressor(n_estimators=200, random_state=42, max_depth=None)
rf_reg_model.fit(X_reg_train_scaled, y_reg_train)
rf_reg_pred = rf_reg_model.predict(X_reg_test_scaled)

rf_reg_mse = mean_squared_error(y_reg_test, rf_reg_pred)
rf_reg_rmse = np.sqrt(rf_reg_mse)
rf_reg_mae = mean_absolute_error(y_reg_test, rf_reg_pred)
rf_reg_r2 = r2_score(y_reg_test, rf_reg_pred)

regression_results['Random Forest Regressor'] = {
    'model': rf_reg_model,
    'predictions': rf_reg_pred,
    'MSE': rf_reg_mse,
    'RMSE': rf_reg_rmse,
    'MAE': rf_reg_mae,
    'R2': rf_reg_r2
}

print(f"MSE: {rf_reg_mse:.4f}")
print(f"RMSE: {rf_reg_rmse:.4f}")
print(f"MAE: {rf_reg_mae:.4f}")
print(f"R² Score: {rf_reg_r2:.4f}")

# Model 3: Gradient Boosting Regressor
print("\n--- Training Gradient Boosting Regressor ---")
gb_reg_model = GradientBoostingRegressor(random_state=42, n_estimators=100)
gb_reg_model.fit(X_reg_train_scaled, y_reg_train)
gb_reg_pred = gb_reg_model.predict(X_reg_test_scaled)

gb_reg_mse = mean_squared_error(y_reg_test, gb_reg_pred)
gb_reg_rmse = np.sqrt(gb_reg_mse)
gb_reg_mae = mean_absolute_error(y_reg_test, gb_reg_pred)
gb_reg_r2 = r2_score(y_reg_test, gb_reg_pred)

regression_results['Gradient Boosting Regressor'] = {
    'model': gb_reg_model,
    'predictions': gb_reg_pred,
    'MSE': gb_reg_mse,
    'RMSE': gb_reg_rmse,
    'MAE': gb_reg_mae,
    'R2': gb_reg_r2
}

print(f"MSE: {gb_reg_mse:.4f}")
print(f"RMSE: {gb_reg_rmse:.4f}")
print(f"MAE: {gb_reg_mae:.4f}")
print(f"R² Score: {gb_reg_r2:.4f}")

# ============================================================================
# STEP 4: PREPARE DATA FOR CLASSIFICATION (Predicting Rain Yes/No)
# ============================================================================

print("\n" + "="*70)
print("STEP 4: Preparing Data for Classification Task")
print("="*70)

# Create binary target: 1 if it rained, 0 if not
df["Has_rained_binary"] = (df["Has_rained"] == "Yes").astype(int)

# Features for classification (same as regression)
X_clf = df[["Temp Max", "Temp Min", "Temp_diff", "Month", "Year", "Day", "Week"]]
y_clf = df["Has_rained_binary"]

# Train-test split for classification
X_clf_train, X_clf_test, y_clf_train, y_clf_test = train_test_split(
    X_clf, y_clf, test_size=0.2, random_state=42, stratify=y_clf
)

print(f"\nClassification Training Set: {X_clf_train.shape[0]} samples")
print(f"Classification Test Set: {X_clf_test.shape[0]} samples")
print(f"Class distribution in test set:\n{y_clf_test.value_counts()}")

# Scale features for classification
scaler_clf = StandardScaler()
X_clf_train_scaled = scaler_clf.fit_transform(X_clf_train)
X_clf_test_scaled = scaler_clf.transform(X_clf_test)

# ============================================================================
# STEP 5: TRAIN CLASSIFICATION MODELS
# ============================================================================

print("\n" + "="*70)
print("STEP 5: Training Classification Models")
print("="*70)

# Dictionary to store classification results
classification_results = {}

# Model 1: Logistic Regression
print("\n--- Training Logistic Regression ---")
log_model = LogisticRegression(max_iter=500, random_state=42)
log_model.fit(X_clf_train_scaled, y_clf_train)
log_pred = log_model.predict(X_clf_test_scaled)
log_proba = log_model.predict_proba(X_clf_test_scaled)[:, 1]

log_acc = accuracy_score(y_clf_test, log_pred)
log_prec = precision_score(y_clf_test, log_pred, zero_division=0)
log_rec = recall_score(y_clf_test, log_pred, zero_division=0)
log_f1 = f1_score(y_clf_test, log_pred, zero_division=0)
log_auc = roc_auc_score(y_clf_test, log_proba)

classification_results['Logistic Regression'] = {
    'model': log_model,
    'predictions': log_pred,
    'probabilities': log_proba,
    'Accuracy': log_acc,
    'Precision': log_prec,
    'Recall': log_rec,
    'F1': log_f1,
    'ROC-AUC': log_auc,
    'ConfusionMatrix': confusion_matrix(y_clf_test, log_pred)
}

print(f"Accuracy: {log_acc:.4f}")
print(f"Precision: {log_prec:.4f}")
print(f"Recall: {log_rec:.4f}")
print(f"F1 Score: {log_f1:.4f}")
print(f"ROC-AUC: {log_auc:.4f}")
print("\nClassification Report:")
print(classification_report(y_clf_test, log_pred))

# Model 2: Random Forest Classifier
print("\n--- Training Random Forest Classifier ---")
rf_clf_model = RandomForestClassifier(
    n_estimators=200, 
    random_state=42, 
    class_weight="balanced"
)
rf_clf_model.fit(X_clf_train_scaled, y_clf_train)
rf_clf_pred = rf_clf_model.predict(X_clf_test_scaled)
rf_clf_proba = rf_clf_model.predict_proba(X_clf_test_scaled)[:, 1]

rf_clf_acc = accuracy_score(y_clf_test, rf_clf_pred)
rf_clf_prec = precision_score(y_clf_test, rf_clf_pred, zero_division=0)
rf_clf_rec = recall_score(y_clf_test, rf_clf_pred, zero_division=0)
rf_clf_f1 = f1_score(y_clf_test, rf_clf_pred, zero_division=0)
rf_clf_auc = roc_auc_score(y_clf_test, rf_clf_proba)

classification_results['Random Forest Classifier'] = {
    'model': rf_clf_model,
    'predictions': rf_clf_pred,
    'probabilities': rf_clf_proba,
    'Accuracy': rf_clf_acc,
    'Precision': rf_clf_prec,
    'Recall': rf_clf_rec,
    'F1': rf_clf_f1,
    'ROC-AUC': rf_clf_auc,
    'ConfusionMatrix': confusion_matrix(y_clf_test, rf_clf_pred)
}

print(f"Accuracy: {rf_clf_acc:.4f}")
print(f"Precision: {rf_clf_prec:.4f}")
print(f"Recall: {rf_clf_rec:.4f}")
print(f"F1 Score: {rf_clf_f1:.4f}")
print(f"ROC-AUC: {rf_clf_auc:.4f}")
print("\nClassification Report:")
print(classification_report(y_clf_test, rf_clf_pred))

# Model 3: K-Nearest Neighbors Classifier
print("\n--- Training KNN Classifier ---")
knn_model = KNeighborsClassifier(n_neighbors=7)
knn_model.fit(X_clf_train_scaled, y_clf_train)
knn_pred = knn_model.predict(X_clf_test_scaled)
knn_proba = knn_model.predict_proba(X_clf_test_scaled)[:, 1]

knn_acc = accuracy_score(y_clf_test, knn_pred)
knn_prec = precision_score(y_clf_test, knn_pred, zero_division=0)
knn_rec = recall_score(y_clf_test, knn_pred, zero_division=0)
knn_f1 = f1_score(y_clf_test, knn_pred, zero_division=0)
knn_auc = roc_auc_score(y_clf_test, knn_proba)

classification_results['KNN Classifier'] = {
    'model': knn_model,
    'predictions': knn_pred,
    'probabilities': knn_proba,
    'Accuracy': knn_acc,
    'Precision': knn_prec,
    'Recall': knn_rec,
    'F1': knn_f1,
    'ROC-AUC': knn_auc,
    'ConfusionMatrix': confusion_matrix(y_clf_test, knn_pred)
}

print(f"Accuracy: {knn_acc:.4f}")
print(f"Precision: {knn_prec:.4f}")
print(f"Recall: {knn_rec:.4f}")
print(f"F1 Score: {knn_f1:.4f}")
print(f"ROC-AUC: {knn_auc:.4f}")
print("\nClassification Report:")
print(classification_report(y_clf_test, knn_pred))

# ============================================================================
# STEP 6: COMPARISON AND VISUALIZATION
# ============================================================================

print("\n" + "="*70)
print("STEP 6: Model Comparison and Visualization")
print("="*70)

# Create comparison DataFrames
reg_comparison = pd.DataFrame({
    'Model': list(regression_results.keys()),
    'MSE': [regression_results[m]['MSE'] for m in regression_results.keys()],
    'RMSE': [regression_results[m]['RMSE'] for m in regression_results.keys()],
    'MAE': [regression_results[m]['MAE'] for m in regression_results.keys()],
    'R2': [regression_results[m]['R2'] for m in regression_results.keys()]
})

clf_comparison = pd.DataFrame({
    'Model': list(classification_results.keys()),
    'Accuracy': [classification_results[m]['Accuracy'] for m in classification_results.keys()],
    'Precision': [classification_results[m]['Precision'] for m in classification_results.keys()],
    'Recall': [classification_results[m]['Recall'] for m in classification_results.keys()],
    'F1': [classification_results[m]['F1'] for m in classification_results.keys()],
    'ROC-AUC': [classification_results[m]['ROC-AUC'] for m in classification_results.keys()]
})

print("\n" + "-"*70)
print("REGRESSION MODELS COMPARISON")
print("-"*70)
print(reg_comparison.to_string(index=False))

print("\n" + "-"*70)
print("CLASSIFICATION MODELS COMPARISON")
print("-"*70)
print(clf_comparison.to_string(index=False))

# Visualization 1: Regression Metrics Comparison
plt.figure(figsize=(15, 10))

# R² Score comparison
plt.subplot(2, 2, 1)
plt.bar(reg_comparison['Model'], reg_comparison['R2'], color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
plt.title('R² Score Comparison (Higher is Better)', fontsize=12, fontweight='bold')
plt.ylabel('R² Score')
plt.xticks(rotation=15, ha='right')
plt.grid(axis='y', alpha=0.3)

# RMSE comparison
plt.subplot(2, 2, 2)
plt.bar(reg_comparison['Model'], reg_comparison['RMSE'], color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
plt.title('RMSE Comparison (Lower is Better)', fontsize=12, fontweight='bold')
plt.ylabel('RMSE')
plt.xticks(rotation=15, ha='right')
plt.grid(axis='y', alpha=0.3)

# MAE comparison
plt.subplot(2, 2, 3)
plt.bar(reg_comparison['Model'], reg_comparison['MAE'], color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
plt.title('MAE Comparison (Lower is Better)', fontsize=12, fontweight='bold')
plt.ylabel('MAE')
plt.xticks(rotation=15, ha='right')
plt.grid(axis='y', alpha=0.3)

# MSE comparison
plt.subplot(2, 2, 4)
plt.bar(reg_comparison['Model'], reg_comparison['MSE'], color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
plt.title('MSE Comparison (Lower is Better)', fontsize=12, fontweight='bold')
plt.ylabel('MSE')
plt.xticks(rotation=15, ha='right')
plt.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('regression_comparison.png', dpi=300, bbox_inches='tight')
print("\nSaved: regression_comparison.png")
plt.show()

# Visualization 2: Classification Metrics Comparison
plt.figure(figsize=(15, 12))

metrics_clf = ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC']
colors_clf = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7']

for idx, metric in enumerate(metrics_clf):
    plt.subplot(2, 3, idx + 1)
    plt.bar(clf_comparison['Model'], clf_comparison[metric], color=colors_clf)
    plt.title(f'{metric} Comparison (Higher is Better)', fontsize=12, fontweight='bold')
    plt.ylabel(metric)
    plt.ylim(0, 1)
    plt.xticks(rotation=15, ha='right')
    plt.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('classification_comparison.png', dpi=300, bbox_inches='tight')
print("Saved: classification_comparison.png")
plt.show()

# Visualization 3: Confusion Matrices
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Confusion Matrices for Classification Models', fontsize=16, fontweight='bold')

for idx, (model_name, results) in enumerate(classification_results.items()):
    cm = results['ConfusionMatrix']
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                xticklabels=['No Rain', 'Rain'],
                yticklabels=['No Rain', 'Rain'])
    axes[idx].set_title(model_name, fontweight='bold')
    axes[idx].set_xlabel('Predicted')
    axes[idx].set_ylabel('Actual')

plt.tight_layout()
plt.savefig('confusion_matrices.png', dpi=300, bbox_inches='tight')
print("Saved: confusion_matrices.png")
plt.show()

# Visualization 4: ROC Curves
plt.figure(figsize=(10, 8))
for model_name, results in classification_results.items():
    fpr, tpr, _ = roc_curve(y_clf_test, results['probabilities'])
    plt.plot(fpr, tpr, label=f"{model_name} (AUC = {results['ROC-AUC']:.3f})", linewidth=2)

plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC Curves for Classification Models', fontsize=14, fontweight='bold')
plt.legend(loc='lower right', fontsize=10)
plt.grid(alpha=0.3)
plt.savefig('roc_curves.png', dpi=300, bbox_inches='tight')
print("Saved: roc_curves.png")
plt.show()

# Visualization 5: Predicted vs Actual for Best Regression Model
best_reg_model_name = reg_comparison.loc[reg_comparison['R2'].idxmax(), 'Model']
best_reg_predictions = regression_results[best_reg_model_name]['predictions']

plt.figure(figsize=(10, 8))
plt.scatter(y_reg_test, best_reg_predictions, alpha=0.5, color='#4ECDC4', s=30)
plt.plot([y_reg_test.min(), y_reg_test.max()], 
         [y_reg_test.min(), y_reg_test.max()], 
         'r--', linewidth=2, label='Perfect Prediction')
plt.xlabel('Actual Rain (mm)', fontsize=12)
plt.ylabel('Predicted Rain (mm)', fontsize=12)
plt.title(f'Predicted vs Actual - {best_reg_model_name}', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(alpha=0.3)
plt.savefig('predicted_vs_actual.png', dpi=300, bbox_inches='tight')
print(f"Saved: predicted_vs_actual.png (Best Model: {best_reg_model_name})")
plt.show()

# ============================================================================
# STEP 7: CONCLUSION AND BEST MODEL SELECTION
# ============================================================================

print("\n" + "="*70)
print("STEP 7: Conclusion and Best Model Selection")
print("="*70)

# Best Regression Model (by R² Score)
best_reg_idx = reg_comparison['R2'].idxmax()
best_reg_model = reg_comparison.loc[best_reg_idx, 'Model']

print("\n" + "-"*70)
print("BEST REGRESSION MODEL (Based on R² Score)")
print("-"*70)
print(f"Model: {best_reg_model}")
print(f"R² Score: {regression_results[best_reg_model]['R2']:.4f}")
print(f"RMSE: {regression_results[best_reg_model]['RMSE']:.4f}")
print(f"MAE: {regression_results[best_reg_model]['MAE']:.4f}")
print(f"MSE: {regression_results[best_reg_model]['MSE']:.4f}")

# Best Classification Model (by F1 Score)
best_clf_idx = clf_comparison['F1'].idxmax()
best_clf_model = clf_comparison.loc[best_clf_idx, 'Model']

print("\n" + "-"*70)
print("BEST CLASSIFICATION MODEL (Based on F1 Score)")
print("-"*70)
print(f"Model: {best_clf_model}")
print(f"Accuracy: {classification_results[best_clf_model]['Accuracy']:.4f}")
print(f"F1 Score: {classification_results[best_clf_model]['F1']:.4f}")
print(f"Precision: {classification_results[best_clf_model]['Precision']:.4f}")
print(f"Recall: {classification_results[best_clf_model]['Recall']:.4f}")
print(f"ROC-AUC: {classification_results[best_clf_model]['ROC-AUC']:.4f}")

# Overall Summary
print("\n" + "="*70)
print("OVERALL SUMMARY")
print("="*70)
print("\nRegression Models Performance:")
for model_name in regression_results.keys():
    r2 = regression_results[model_name]['R2']
    rmse = regression_results[model_name]['RMSE']
    print(f"  {model_name:30s} - R²: {r2:.4f}, RMSE: {rmse:.4f}")

print("\nClassification Models Performance:")
for model_name in classification_results.keys():
    acc = classification_results[model_name]['Accuracy']
    f1 = classification_results[model_name]['F1']
    print(f"  {model_name:30s} - Accuracy: {acc:.4f}, F1: {f1:.4f}")

print("\n" + "="*70)
print("PROJECT COMPLETED SUCCESSFULLY!")
print("="*70)
print("\nAll visualizations have been saved as PNG files.")
print("You can review them to see detailed model comparisons.")

