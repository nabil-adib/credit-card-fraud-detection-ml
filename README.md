# Credit Card Fraud Detection
## Overview
Machine learning system to detect fraudulent credit card transactions using a highly imbalanced Kaggle dataset.
---
## Problem
The dataset is heavily imbalanced:
- 99.83% normal transactions 
- 0.17% fraud cases 
Because of this imbalance, **accuracy is misleading**, so we focus on:
- Precision 
- Recall 
- PR-AUC 
- ROC-AUC 
---
## Models Tested
| Model | ROC-AUC | PR-AUC | Precision | Recall |
|---------------------|--------|--------|-----------|--------|
| Logistic Regression | 0.966 | 0.699 | 0.06 | 0.86 |
| Random Forest | 0.928 | 0.807 | 0.97 | 0.70 |
---
## Final Model
- Random Forest Classifier 
- `class_weight = "balanced"` 
- Tuned decision threshold = **0.31**
---
## Key Insight
In imbalanced classification problems:
> Threshold tuning has more impact than switching models.
---
## How to Run
### 1. Install dependencies
```bash
pip install -r requirements.txt
```
### 2. Run prediction
```bash
python src/predict.py
```
----------

## Project Structure

```bash
CREDIT CARD FRAUD DETECTION/
├── data/
│   └── raw/
│       └── creditcard.csv (sample)
├── models/
│   └── fraud_rf_model.pkl
├── notebooks/
│   └── code.ipynb
├── reports/
│   ├── class_distribution.png
│   ├── confusion_matrix.png
│   ├── pr_curve.png
│   ├── precision_recall_curve.png
│   └── roc_curve.png
├── src/
│   └── predict.py
├── README.md
└── requirements.txt
```
----------

## Metrics Used

-   ROC-AUC
    
-   Precision-Recall AUC
    
-   Confusion Matrix
    
-   F1-score
    

----------

## Model File

Saved using `joblib`:

```bash
models/fraud_rf_model.pkl
```
----------

## Future Work

-   Add FastAPI inference endpoint
-   Build Streamlit dashboard 
-   Try XGBoost / LightGBM
-   Apply probability calibration (Platt scaling / isotonic regression)