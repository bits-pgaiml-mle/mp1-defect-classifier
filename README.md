# mp1-defect-classifier

**BITS Pilani WILP · PGAIML · PCAM ZC412 / PCAMZG412**  
**Mini-Project-1 · Flavor B — Image Defect / Quality Classifier**

Aligned with Taxila QuickBite tutorial + M2 ELS reliable data pipeline patterns, adapted for vision data.

## Process status

See **[reports/PROCESS_UPDATES.md](reports/PROCESS_UPDATES.md)** for progress till now and remaining Week-1 process items (team names / spreadsheet / report notes). DVC dataset versioning is **done**.

## Architecture (Taxila-aligned)

```text
data/prepare_dataset.py  (--source synthetic | casting | surface | all)
        |
        v
data/raw/images + manifest.csv   (immutable raw)
        |
        v
validation/validate_data.py      (Pandera schema + file + statistical checks)
        |
        v
features/build_features.py       (shared image features + augmentation)
        |                         -> feature_store/feature_store.db
        |                         -> data/feature_schema.json
        v
training/train.py                (MLflow: LogisticRegression vs HistGradientBoosting)
        |
        v
serving/api.py                   (FastAPI image upload; same feature extractor)
        |
        v
monitoring/logger.py
monitoring/check_drift.py        (lighting-shift PSI + retrain trigger)
```

## Repository layout

```text
mp1-defect-classifier/
├── configs/data_source.yaml
├── data/
│   ├── prepare_dataset.py
│   ├── generate_data.py
│   ├── raw/images/{ok,defective}/
│   ├── external/kaggle/{casting,surface}/
│   ├── feature_schema.json          # train/serve contract
│   └── augmentation_contract.json
├── validation/validate_data.py      # Pandera (M2 ELS)
├── features/
│   ├── image_features.py            # shared extractor (no train-serve skew)
│   └── build_features.py            # SQLite offline feature store
├── feature_store/feature_store.db
├── training/train.py                # MLflow experiments
├── model_store/best_model.joblib
├── serving/api.py                   # FastAPI + Pydantic
├── monitoring/
│   ├── logger.py
│   └── check_drift.py
├── scripts/
│   ├── run_m2_pipeline.py           # Option A: Week 1 / M2
│   ├── run_train.py                 # Option A: M2 + M3
│   └── snapshot_datasets.py         # DVC: all data-source snapshots
├── dvc.yaml / dvc.lock
├── docs/DVC.md
├── USAGE.md
├── reports/
├── docker/Dockerfile
└── requirements.txt
```

## Usage (local + Colab)

Full instructions (Option A / Option B, local and Google Colab): **[USAGE.md](USAGE.md)**

There are **two execution paths**:

| Path | When to use | Entry |
|------|-------------|--------|
| **Option A** | Fastest end-to-end run | `scripts/run_m2_pipeline.py` then `scripts/run_train.py` |
| **Option B** | Step-by-step / debugging | prepare → validate → features → train → serve |

### Local — Option A (quick, recommended)

```bash
python scripts/run_m2_pipeline.py
python scripts/run_train.py
uvicorn serving.api:app --reload --port 8000
python monitoring/check_drift.py
```

### Local — Option B (step by step)

```bash
python data/prepare_dataset.py --source synthetic
python validation/validate_data.py
python features/build_features.py
python training/train.py
uvicorn serving.api:app --reload --port 8000
python monitoring/check_drift.py
```

Swagger: http://127.0.0.1:8000/docs

### Data source switch (before Option A or B)

```bash
python data/prepare_dataset.py --source synthetic   # default
python data/prepare_dataset.py --source casting     # Casting Product Image (Kaggle)
python data/prepare_dataset.py --source surface     # Surface defect / crack datasets
python data/prepare_dataset.py --source all
```

`scripts/run_m2_pipeline.py` (Option A) already calls `prepare_dataset.py` using the config default. Drop-in layout: `data/external/kaggle/README.md`.

### Colab — Option A (easiest)

```python
!git clone https://github.com/bits-pgaiml-mle/mp1-defect-classifier.git
%cd mp1-defect-classifier
!pip install -q -r requirements.txt
!python scripts/run_m2_pipeline.py
!python scripts/run_train.py
```

### Colab — Option B (step by step)

```python
!python data/prepare_dataset.py --source synthetic
!python validation/validate_data.py
!python features/build_features.py
!python training/train.py
```

Use `fastapi.testclient.TestClient` for image `/predict` on Colab (details in USAGE.md).

## Dataset versioning (DVC)

All modes (`synthetic`, `casting`, `surface`, `all`) are snapshotted under `data/versions/` and tracked with DVC. Details: **[docs/DVC.md](docs/DVC.md)**.

```bash
dvc repro
dvc push
git tag week1-data-v1
```

## Design notes (for report)

1. Raw images under `data/raw` are immutable after prepare (M2 ELS rule).
2. Pandera validates the manifest; additional checks cover missing/corrupt images and class balance.
3. Features are extracted once in `features/image_features.py` and reused by training and serving.
4. Offline feature store is SQLite at `feature_store/feature_store.db` (Taxila pattern).
5. Drift simulation darkens images to mimic lighting shift and computes PSI vs baseline.
6. Casting / surface Kaggle folders are first-class `--source` options (not only a later upgrade).

## Team

- Org: https://github.com/bits-pgaiml-mle
- Repo: https://github.com/bits-pgaiml-mle/mp1-defect-classifier
