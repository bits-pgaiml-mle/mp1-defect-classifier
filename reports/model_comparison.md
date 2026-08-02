# Model Comparison Report

**Project:** mp1-defect-classifier (Flavor B)  
**Module:** M3 — aligned with Taxila MLflow comparison pattern

## Experiments

| Run | Model | Key params | Accuracy | ROC-AUC | F1 | Notes |
|-----|-------|------------|----------|---------|----|-------|
| logreg | LogisticRegression | C=1.0 | from MLflow | from MLflow | from MLflow | baseline |
| hgb | HistGradientBoosting | max_depth=4 | from MLflow | from MLflow | from MLflow | nonlinear |

## Decision

Best model is selected automatically into `model_store/best_model.joblib` by highest F1.  
Document justification from `model_store/model_decision.json` after `python training/train.py`.

## MLflow

```bash
mlflow ui
```

Open http://127.0.0.1:5000 and compare runs under experiment `defect_quality_classifier`.
