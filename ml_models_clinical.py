# -*- coding: utf-8 -*-
"""
ICU PREDICTION - MACHINE LEARNING MODELS
=========================================
Two recommended models for clinical data:
1. Random Forest Classifier - Best for interpretability and handling missing data
2. XGBoost Classifier - Best for accuracy and handling imbalanced data
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score, 
                              roc_curve, precision_recall_curve, f1_score)
import warnings
warnings.filterwarnings('ignore')

# ==========================================
# 1. LOAD PREPARED DATASET
# ==========================================
print("="*70)
print("LOADING PREPARED DATASET")
print("="*70)

df = pd.read_csv(r'C:\Data\Kaggle_ICU_PowerBI_Ready_COMPLETE.csv')
print(f"✓ Dataset loaded: {df.shape}")

# ==========================================
# 2. PREPARE DATA FOR MODELING
# ==========================================
print("\n" + "="*70)
print("PREPARING DATA FOR MODELING")
print("="*70)

# Define target variable
target = 'ICU_BINARY'

# Check if target exists
if target not in df.columns:
    print(f"ERROR: Target variable '{target}' not found in dataset!")
    print(f"Available columns containing 'ICU': {[c for c in df.columns if 'ICU' in c.upper()]}")
    exit()

# Define features to exclude from modeling
exclude_cols = [
    'ICU', 'ICU_BINARY', 'ICU_LABEL',  # Target variable
    'PATIENT_VISIT_IDENTIFIER',  # ID column
]

# Add optional exclusions only if they exist
optional_exclude = [
    'WINDOW', 'AGE_PERCENTIL', 'GENDER',
    'AGE_ABOVE65', 'HTN', 'IMMUNOCOMPROMISED', 'OTHER',
    'DISEASE GROUPING 1', 'DISEASE GROUPING 2', 'DISEASE GROUPING 3',
    'DISEASE GROUPING 4', 'DISEASE GROUPING 5', 'DISEASE GROUPING 6',
]

for col in optional_exclude:
    if col in df.columns:
        exclude_cols.append(col)

# Exclude all _LABEL columns
label_cols = [c for c in df.columns if '_LABEL' in c]
exclude_cols.extend(label_cols)

# Exclude all _STATUS columns
status_cols = [c for c in df.columns if '_STATUS' in c]
exclude_cols.extend(status_cols)

# Exclude all _CATEGORY columns
category_cols = [c for c in df.columns if '_CATEGORY' in c or 'CATEGORY' in c]
exclude_cols.extend(category_cols)

# Exclude date/time columns
date_cols = ['OBSERVATION_DATE', 'YEAR', 'MONTH', 'MONTH_NAME', 'DAY', 'DAY_OF_WEEK', 'DAY_OFFSET']
for col in date_cols:
    if col in df.columns:
        exclude_cols.append(col)

# Also exclude any remaining object/string columns
object_cols = df.select_dtypes(include=['object']).columns.tolist()
exclude_cols.extend(object_cols)

# Remove duplicates
exclude_cols = list(set(exclude_cols))

# Get feature columns
feature_cols = [col for col in df.columns if col not in exclude_cols]

print(f"✓ Target variable: {target}")
print(f"✓ Number of features: {len(feature_cols)}")
print(f"✓ Excluded columns: {len(exclude_cols)}")

# Create feature matrix and target vector
X = df[feature_cols].copy()
y = df[target].copy()

# Handle any remaining missing values
missing_before = X.isnull().sum().sum()
if missing_before > 0:
    print(f"\n⚠️  Warning: Found {missing_before} missing values, filling with median...")
    X = X.fillna(X.median())
    print(f"✓ Missing values filled")

print(f"✓ Feature matrix shape: {X.shape}")
print(f"✓ Target distribution:")
print(y.value_counts())
print(f"  - ICU Admission Rate: {y.mean()*100:.2f}%")

# ==========================================
# 3. TRAIN-TEST SPLIT
# ==========================================
print("\n" + "="*70)
print("TRAIN-TEST SPLIT")
print("="*70)

# Stratified split to maintain class balance
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=42, 
    stratify=y
)

print(f"✓ Training set: {X_train.shape[0]:,} samples")
print(f"✓ Test set: {X_test.shape[0]:,} samples")
print(f"✓ Training ICU rate: {y_train.mean()*100:.2f}%")
print(f"✓ Test ICU rate: {y_test.mean()*100:.2f}%")

# ==========================================
# 4. MODEL 1: RANDOM FOREST CLASSIFIER
# ==========================================
print("\n" + "="*70)
print("MODEL 1: RANDOM FOREST CLASSIFIER")
print("="*70)
print("Why Random Forest for Clinical Data:")
print("  • Handles non-linear relationships")
print("  • Robust to outliers")
print("  • Provides feature importance")
print("  • Works well with mixed data types")
print("  • Less prone to overfitting")
print("="*70)

# Initialize Random Forest
rf_model = RandomForestClassifier(
    n_estimators=100,          # Number of trees
    max_depth=10,              # Prevent overfitting
    min_samples_split=20,      # Minimum samples to split
    min_samples_leaf=10,       # Minimum samples in leaf
    max_features='sqrt',       # Features per split
    class_weight='balanced',   # Handle imbalanced data
    random_state=42,
    n_jobs=-1                  # Use all CPU cores
)

print("\n🌲 Training Random Forest...")
rf_model.fit(X_train, y_train)
print("✓ Training complete!")

# Predictions
y_pred_rf = rf_model.predict(X_test)
y_proba_rf = rf_model.predict_proba(X_test)[:, 1]

# Evaluation
print("\n📊 RANDOM FOREST PERFORMANCE:")
print("\nClassification Report:")
print(classification_report(y_test, y_pred_rf))

# ROC-AUC Score
roc_auc_rf = roc_auc_score(y_test, y_proba_rf)
print(f"ROC-AUC Score: {roc_auc_rf:.4f}")

# F1 Score
f1_rf = f1_score(y_test, y_pred_rf)
print(f"F1 Score: {f1_rf:.4f}")

# Confusion Matrix
cm_rf = confusion_matrix(y_test, y_pred_rf)
print("\nConfusion Matrix:")
print(cm_rf)

# Feature Importance
feature_importance_rf = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False)

print("\n🔝 Top 20 Most Important Features (Random Forest):")
print(feature_importance_rf.head(20).to_string(index=False))

# Cross-validation
cv_scores_rf = cross_val_score(rf_model, X_train, y_train, cv=5, scoring='roc_auc')
print(f"\n5-Fold Cross-Validation ROC-AUC: {cv_scores_rf.mean():.4f} (+/- {cv_scores_rf.std():.4f})")

# ==========================================
# 5. MODEL 2: XGBOOST CLASSIFIER
# ==========================================
print("\n" + "="*70)
print("MODEL 2: XGBOOST CLASSIFIER")
print("="*70)
print("Why XGBoost for Clinical Data:")
print("  • State-of-the-art gradient boosting")
print("  • Excellent with imbalanced data")
print("  • Built-in regularization")
print("  • Handles missing values natively")
print("  • Often wins Kaggle competitions")
print("="*70)

# Calculate scale_pos_weight for imbalanced data
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

# Initialize XGBoost
xgb_model = XGBClassifier(
    n_estimators=100,              # Number of boosting rounds
    max_depth=6,                   # Maximum tree depth
    learning_rate=0.1,             # Step size shrinkage
    subsample=0.8,                 # Subsample ratio of training instances
    colsample_bytree=0.8,          # Subsample ratio of columns
    gamma=1,                       # Minimum loss reduction
    reg_alpha=0.1,                 # L1 regularization
    reg_lambda=1,                  # L2 regularization
    scale_pos_weight=scale_pos_weight,  # Handle imbalanced data
    random_state=42,
    n_jobs=-1,
    eval_metric='logloss'
)

print("\n🚀 Training XGBoost...")
xgb_model.fit(X_train, y_train)
print("✓ Training complete!")

# Predictions
y_pred_xgb = xgb_model.predict(X_test)
y_proba_xgb = xgb_model.predict_proba(X_test)[:, 1]

# Evaluation
print("\n📊 XGBOOST PERFORMANCE:")
print("\nClassification Report:")
print(classification_report(y_test, y_pred_xgb))

# ROC-AUC Score
roc_auc_xgb = roc_auc_score(y_test, y_proba_xgb)
print(f"ROC-AUC Score: {roc_auc_xgb:.4f}")

# F1 Score
f1_xgb = f1_score(y_test, y_pred_xgb)
print(f"F1 Score: {f1_xgb:.4f}")

# Confusion Matrix
cm_xgb = confusion_matrix(y_test, y_pred_xgb)
print("\nConfusion Matrix:")
print(cm_xgb)

# Feature Importance
feature_importance_xgb = pd.DataFrame({
    'Feature': X.columns,
    'Importance': xgb_model.feature_importances_
}).sort_values('Importance', ascending=False)

print("\n🔝 Top 20 Most Important Features (XGBoost):")
print(feature_importance_xgb.head(20).to_string(index=False))

# Cross-validation
cv_scores_xgb = cross_val_score(xgb_model, X_train, y_train, cv=5, scoring='roc_auc')
print(f"\n5-Fold Cross-Validation ROC-AUC: {cv_scores_xgb.mean():.4f} (+/- {cv_scores_xgb.std():.4f})")

# ==========================================
# 6. MODEL COMPARISON
# ==========================================
print("\n" + "="*70)
print("MODEL COMPARISON")
print("="*70)

comparison = pd.DataFrame({
    'Model': ['Random Forest', 'XGBoost'],
    'ROC-AUC': [roc_auc_rf, roc_auc_xgb],
    'F1-Score': [f1_rf, f1_xgb],
    'CV ROC-AUC Mean': [cv_scores_rf.mean(), cv_scores_xgb.mean()],
    'CV ROC-AUC Std': [cv_scores_rf.std(), cv_scores_xgb.std()]
})

print(comparison.to_string(index=False))

# Determine best model
best_model_name = 'XGBoost' if roc_auc_xgb > roc_auc_rf else 'Random Forest'
best_model = xgb_model if roc_auc_xgb > roc_auc_rf else rf_model
best_proba = y_proba_xgb if roc_auc_xgb > roc_auc_rf else y_proba_rf

print(f"\n🏆 Best Model: {best_model_name}")

# ==========================================
# 7. SAVE PREDICTIONS FOR POWER BI
# ==========================================
print("\n" + "="*70)
print("SAVING PREDICTIONS FOR POWER BI")
print("="*70)

# Create predictions dataframe with test set results
predictions_df = pd.DataFrame({
    'Index': X_test.index,
    'Actual_ICU': y_test.values,
    'RF_Prediction': y_pred_rf,
    'RF_Probability': y_proba_rf,
    'XGB_Prediction': y_pred_xgb,
    'XGB_Probability': y_proba_xgb,
    'Best_Model_Prediction': best_model.predict(X_test),
    'Best_Model_Probability': best_proba
})

# Add prediction labels
predictions_df['Actual_Label'] = predictions_df['Actual_ICU'].map({1: 'Admitted', 0: 'Not Admitted'})
predictions_df['Prediction_Label'] = predictions_df['Best_Model_Prediction'].map({1: 'Admitted', 0: 'Not Admitted'})
predictions_df['Prediction_Correct'] = (predictions_df['Actual_ICU'] == predictions_df['Best_Model_Prediction']).astype(int)

# Save predictions
predictions_file = r'C:\Data\ICU_Model_Predictions.csv'
predictions_df.to_csv(predictions_file, index=False)
print(f"✓ Predictions saved: {predictions_file}")

# ==========================================
# 8. SAVE FEATURE IMPORTANCE FOR POWER BI
# ==========================================
print("\n" + "="*70)
print("SAVING FEATURE IMPORTANCE")
print("="*70)

# Random Forest feature importance
rf_importance_file = r'C:\Data\RF_Feature_Importance.csv'
feature_importance_rf.to_csv(rf_importance_file, index=False)
print(f"✓ Random Forest feature importance saved: {rf_importance_file}")

# XGBoost feature importance
xgb_importance_file = r'C:\Data\XGB_Feature_Importance.csv'
feature_importance_xgb.to_csv(xgb_importance_file, index=False)
print(f"✓ XGBoost feature importance saved: {xgb_importance_file}")

# ==========================================
# 9. SAVE MODEL PERFORMANCE METRICS
# ==========================================
print("\n" + "="*70)
print("SAVING MODEL PERFORMANCE METRICS")
print("="*70)

# Detailed metrics for both models
metrics_df = pd.DataFrame({
    'Metric': ['ROC-AUC', 'F1-Score', 'Precision', 'Recall', 'Accuracy'],
    'Random_Forest': [
        roc_auc_rf,
        f1_rf,
        cm_rf[1,1] / (cm_rf[1,1] + cm_rf[0,1]),  # Precision
        cm_rf[1,1] / (cm_rf[1,1] + cm_rf[1,0]),  # Recall
        (cm_rf[0,0] + cm_rf[1,1]) / cm_rf.sum()  # Accuracy
    ],
    'XGBoost': [
        roc_auc_xgb,
        f1_xgb,
        cm_xgb[1,1] / (cm_xgb[1,1] + cm_xgb[0,1]),  # Precision
        cm_xgb[1,1] / (cm_xgb[1,1] + cm_xgb[1,0]),  # Recall
        (cm_xgb[0,0] + cm_xgb[1,1]) / cm_xgb.sum()  # Accuracy
    ]
})

metrics_file = r'C:\Data\Model_Performance_Metrics.csv'
metrics_df.to_csv(metrics_file, index=False)
print(f"✓ Model metrics saved: {metrics_file}")

# ==========================================
# 10. CREATE VISUALIZATIONS
# ==========================================
print("\n" + "="*70)
print("CREATING VISUALIZATIONS")
print("="*70)

# Set style - FIXED VERSION
try:
    sns.set_theme(style="darkgrid")
except AttributeError:
    sns.set_style("darkgrid")
sns.set_palette("husl")

# Figure 1: ROC Curves
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Random Forest ROC
fpr_rf, tpr_rf, _ = roc_curve(y_test, y_proba_rf)
axes[0].plot(fpr_rf, tpr_rf, color='blue', lw=2, label=f'ROC curve (AUC = {roc_auc_rf:.4f})')
axes[0].plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--', label='Random Classifier')
axes[0].set_xlabel('False Positive Rate', fontsize=12)
axes[0].set_ylabel('True Positive Rate', fontsize=12)
axes[0].set_title('Random Forest - ROC Curve', fontsize=14, fontweight='bold')
axes[0].legend(loc='lower right')
axes[0].grid(True, alpha=0.3)

# XGBoost ROC
fpr_xgb, tpr_xgb, _ = roc_curve(y_test, y_proba_xgb)
axes[1].plot(fpr_xgb, tpr_xgb, color='green', lw=2, label=f'ROC curve (AUC = {roc_auc_xgb:.4f})')
axes[1].plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--', label='Random Classifier')
axes[1].set_xlabel('False Positive Rate', fontsize=12)
axes[1].set_ylabel('True Positive Rate', fontsize=12)
axes[1].set_title('XGBoost - ROC Curve', fontsize=14, fontweight='bold')
axes[1].legend(loc='lower right')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(r'C:\Data\ROC_Curves.png', dpi=300, bbox_inches='tight')
print(r"✓ ROC curves saved: C:\Data\ROC_Curves.png")
plt.close()

# Figure 2: Confusion Matrices
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Random Forest Confusion Matrix
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Blues', ax=axes[0], 
            xticklabels=['Not Admitted', 'Admitted'],
            yticklabels=['Not Admitted', 'Admitted'])
axes[0].set_title('Random Forest - Confusion Matrix', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Actual', fontsize=12)
axes[0].set_xlabel('Predicted', fontsize=12)

# XGBoost Confusion Matrix
sns.heatmap(cm_xgb, annot=True, fmt='d', cmap='Greens', ax=axes[1],
            xticklabels=['Not Admitted', 'Admitted'],
            yticklabels=['Not Admitted', 'Admitted'])
axes[1].set_title('XGBoost - Confusion Matrix', fontsize=14, fontweight='bold')
axes[1].set_ylabel('Actual', fontsize=12)
axes[1].set_xlabel('Predicted', fontsize=12)

plt.tight_layout()
plt.savefig(r'C:\Data\Confusion_Matrices.png', dpi=300, bbox_inches='tight')
print(r"✓ Confusion matrices saved: C:\Data\Confusion_Matrices.png")
plt.close()

# Figure 3: Feature Importance Comparison (Top 15)
fig, axes = plt.subplots(1, 2, figsize=(16, 8))

# Random Forest Top 15
top_15_rf = feature_importance_rf.head(15)
axes[0].barh(range(len(top_15_rf)), top_15_rf['Importance'].values, color='skyblue')
axes[0].set_yticks(range(len(top_15_rf)))
axes[0].set_yticklabels(top_15_rf['Feature'].values, fontsize=10)
axes[0].set_xlabel('Importance', fontsize=12)
axes[0].set_title('Random Forest - Top 15 Features', fontsize=14, fontweight='bold')
axes[0].invert_yaxis()
axes[0].grid(True, alpha=0.3, axis='x')

# XGBoost Top 15
top_15_xgb = feature_importance_xgb.head(15)
axes[1].barh(range(len(top_15_xgb)), top_15_xgb['Importance'].values, color='lightgreen')
axes[1].set_yticks(range(len(top_15_xgb)))
axes[1].set_yticklabels(top_15_xgb['Feature'].values, fontsize=10)
axes[1].set_xlabel('Importance', fontsize=12)
axes[1].set_title('XGBoost - Top 15 Features', fontsize=14, fontweight='bold')
axes[1].invert_yaxis()
axes[1].grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig(r'C:\Data\Feature_Importance_Comparison.png', dpi=300, bbox_inches='tight')
print(r"✓ Feature importance comparison saved: C:\Data\Feature_Importance_Comparison.png")
plt.close()

# ==========================================
# 11. FINAL SUMMARY
# ==========================================
print("\n" + "="*70)
print("MACHINE LEARNING SUMMARY")
print("="*70)
print(f"✓ Models trained: Random Forest & XGBoost")
print(f"✓ Best model: {best_model_name}")
print(f"✓ Best ROC-AUC: {max(roc_auc_rf, roc_auc_xgb):.4f}")
print(f"✓ Training samples: {len(X_train):,}")
print(f"✓ Test samples: {len(X_test):,}")
print(f"✓ Features used: {len(feature_cols)}")
print(f"\nFiles created:")
print(f"  1. ICU_Model_Predictions.csv - Model predictions for test set")
print(f"  2. RF_Feature_Importance.csv - Random Forest feature rankings")
print(f"  3. XGB_Feature_Importance.csv - XGBoost feature rankings")
print(f"  4. Model_Performance_Metrics.csv - Detailed metrics comparison")
print(f"  5. ROC_Curves.png - ROC curve visualizations")
print(f"  6. Confusion_Matrices.png - Confusion matrix visualizations")
print(f"  7. Feature_Importance_Comparison.png - Top features visualization")
print("="*70)
print("✓ MACHINE LEARNING MODELING COMPLETE!")
print("="*70)

# ==========================================
# 12. CLINICAL INSIGHTS
# ==========================================
print("\n" + "="*70)
print("CLINICAL INSIGHTS FROM MODELS")
print("="*70)

# Get top 10 features from best model
if best_model_name == 'XGBoost':
    top_features = feature_importance_xgb.head(10)
else:
    top_features = feature_importance_rf.head(10)

print(f"\n🏥 Top 10 Predictors of ICU Admission ({best_model_name}):")
for idx, row in top_features.iterrows():
    print(f"  {idx+1:2d}. {row['Feature']:<50s} (Importance: {row['Importance']:.4f})")

print("\n💡 Clinical Recommendations:")
print("  • Monitor patients with high values in top predictive features")
print("  • Focus on early intervention for high-risk patients")
print("  • Use model probabilities to prioritize resource allocation")
print("  • Regularly update model with new patient data")

print("\n" + "="*70)
print("✓ Ready for Power BI visualization!")
print("="*70)