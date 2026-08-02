# mp1-defect-classifier

**BITS Pilani WILP · PGAIML · PCAM ZC412 Machine Learning Engineering**  
**Mini-Project-1 · Flavor B — Image-Based Defect / Quality Classifier**

End-to-end vision ML pipeline: image ingest → validation & preprocessing → tracked experiments → REST inference API → monitoring / drift / retraining design.

## Architecture

```text
raw images + manifest.csv
      |
      v
  validate  ----->  preprocess/split  ----->  train/test manifests (DVC)
                         |
                         v
                   train + MLflow  ----->  models/best_model.pt
                         |
                         v
                      FastAPI  ----->  POST /predict (image upload)
                         |
                         v
                    monitoring  ----->  logs + drift report + retrain trigger
```

## Repository layout

```text
mp1-defect-classifier/
├── configs/config.yaml
├── data/raw/images/{ok,defective}/
├── data/processed/
├── src/data|features|training|serving|monitoring/
├── models/  monitoring/logs/  notebooks/  reports/
├── docker/Dockerfile
├── scripts/run_week1.py
└── requirements.txt
```

## Setup

```bash
cd mp1-defect-classifier
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Week 1 — data pipeline (ready)

```bash
python scripts/run_week1.py
```

## Later weeks (stubs)

| Week | Module | Focus |
|------|--------|-------|
| 2 | M3 | CNN vs transfer learning + MLflow |
| 3 | M4 | FastAPI image upload inference |
| 4 | M5 | Lighting/angle drift + retrain trigger |

## Dataset

Starter generates **synthetic casting-like images** (`ok` vs `defective` with dark spots).  
Optional upgrade: [Casting Product Image Data for Quality Inspection](https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product) on Kaggle.

## Team

- Org: [bits-pgaiml-mle](https://github.com/bits-pgaiml-mle)
- Repo: [mp1-defect-classifier](https://github.com/bits-pgaiml-mle/mp1-defect-classifier)
