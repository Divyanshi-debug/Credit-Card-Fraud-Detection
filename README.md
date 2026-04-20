# 🛡️ FraudShield ML — End-to-End Credit Card Fraud Detection Pipeline

A Streamlit-based interactive machine learning pipeline for credit card fraud detection. Built with a strict **no data leakage** design, it walks you through every stage from data upload to hyperparameter tuning.

---

## Features

- 7-stage guided ML pipeline with sidebar navigation
- Supports both **Classification** and **Regression** problem types
- Data leakage prevention at every step (imputer, scaler, and feature selectors all fitted on training data only)
- Outlier detection that excludes the target column and binary columns
- Multiple model families: Linear, Tree, Ensemble, Boosting (XGBoost, LightGBM, CatBoost), SVM, KNN, Naive Bayes
- Interactive visualizations powered by Plotly
- Cross-validation, ROC-AUC, confusion matrix, and fraud-specific metrics (recall, precision, F1 for minority class)
- Hyperparameter tuning via GridSearchCV

---

## Pipeline Stages

| Stage | Name | Description |
|-------|------|-------------|
| 01 | Data Upload | Upload a CSV, select target and feature columns |
| 02 | EDA | Descriptive stats, distributions, correlation heatmap, target analysis |
| 03 | Data Engineering | Missing value imputation, outlier detection/removal, categorical encoding |
| 04 | Feature Selection | Variance Threshold, Correlation Filter, Information Gain (preview only — applied on train set in Stage 5) |
| 05 | Model Training | Leakage-free pipeline: split → impute → select → scale → CV → fit |
| 06 | Evaluation | Accuracy, Precision, Recall, F1, AUC-ROC, confusion matrix, feature importance |
| 07 | Hyperparameter Tuning | GridSearchCV on training data with configurable parameter grids |

---

## Data Leakage Fixes

This pipeline explicitly addresses three common leakage bugs:

1. **Imputer leakage** — `SimpleImputer` is fitted on `X_train` only, then applied to `X_test`.
2. **Outlier removal deleting fraud cases** — IQR/Isolation Forest/DBSCAN runs only on continuous feature columns, never on the target or binary columns.
3. **Feature selection leakage** — `VarianceThreshold`, correlation filter, and mutual info are fitted on `X_train` only after the train/test split.

---

## Installation

```bash
pip install -r requirements.txt
```

### Requirements

```
streamlit
plotly
pandas
numpy
scikit-learn
xgboost
lightgbm
catboost
matplotlib
```

> XGBoost, LightGBM, and CatBoost are optional. The app detects their availability at runtime and adjusts the model menu accordingly.

---

## Usage

```bash
streamlit run pipeline.py
```

Then open the local URL shown in your terminal (typically `http://localhost:8501`).

1. Upload a CSV dataset via the file uploader.
2. Select your target column and feature columns.
3. Work through each stage using the sidebar navigation.
4. Configure problem type (Classification / Regression) and random seed in the sidebar.

---

## Supported Models

| Category | Models |
|----------|--------|
| Linear | Logistic/Linear Regression, Ridge, Lasso |
| Tree | Decision Tree, Extra Trees |
| Ensemble | Random Forest, Gradient Boosting, AdaBoost, Bagging |
| Boosting | XGBoost, LightGBM, CatBoost |
| Other | SVM (RBF / Linear), K-Nearest Neighbors, Naive Bayes |

---

## Notes

- Designed primarily for imbalanced fraud datasets. The pipeline uses `class_weight='balanced'` and `scale_pos_weight` (XGBoost) to handle class imbalance.
- Raw accuracy is de-emphasized for imbalanced data — AUC, fraud recall, and weighted F1 are the primary metrics.
- The minority class is automatically encoded as label `1` (positive/fraud class).
