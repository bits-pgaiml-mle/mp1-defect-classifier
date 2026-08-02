# Usage Guide — mp1-defect-classifier (Flavor B)

End-to-end **image defect / quality** classifier.  
Works on **local machine** and **Google Colab** (CPU works; **T4 GPU optional**, useful if you later switch to CNN/transfer learning).

---

## 1. Local usage

### 1.1 Setup (once)

```powershell
cd "D:\TVSRAO\BITS\PGAIML\Course\ML Engineering\Mini-Project-1\mp1-defect-classifier"
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

macOS / Linux:

```bash
cd mp1-defect-classifier
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run all commands from the **repo root**.

### Execution options

| Path | Best for | Commands |
|------|----------|----------|
| **Option A** | Quick full run | `python scripts/run_m2_pipeline.py` then `python scripts/run_train.py` |
| **Option B** | Learn / debug each stage | prepare → validate → features → train → serve → drift |

### 1.1b Data source: synthetic / casting / surface / all

```powershell
python data/prepare_dataset.py --source synthetic
python data/prepare_dataset.py --source casting
python data/prepare_dataset.py --source surface
python data/prepare_dataset.py --source all
```

Or set `configs/data_source.yaml`. Drop Casting and/or Surface-defect images under `data/external/kaggle/` — see that folder’s README. Option A’s `run_m2_pipeline.py` calls `prepare_dataset.py`.

### 1.2 Option A — easiest (recommended)

```powershell
python scripts/run_m2_pipeline.py
python scripts/run_train.py
```

**Terminal 1 — API**

```powershell
uvicorn serving.api:app --reload --port 8000
```

**Terminal 2 — drift**

```powershell
python monitoring/check_drift.py
```

Sample image predict (after API is up; path depends on prepare — synthetic names look like this):

```powershell
curl -X POST http://127.0.0.1:8000/predict -F "file=@data/raw/images/defective/synthetic_defective_0000.png"
```

- Swagger: http://127.0.0.1:8000/docs  
- MLflow UI (optional): `mlflow ui` → http://127.0.0.1:5000  

### 1.3 Option B — step by step

```powershell
python data/prepare_dataset.py --source synthetic
python validation/validate_data.py
python features/build_features.py
python training/train.py
uvicorn serving.api:app --reload --port 8000
python monitoring/check_drift.py
```

| Step | Entry file |
|------|------------|
| Prepare data | `data/prepare_dataset.py` (`--source synthetic\|casting\|surface\|all`) |
| Validate | `validation/validate_data.py` |
| Features | `features/build_features.py` |
| Train | `training/train.py` |
| Serve | `serving/api.py` via uvicorn |
| Drift | `monitoring/check_drift.py` (includes lighting-shift simulation) |

`monitoring/logger.py` is imported by the API (not run alone).

---

## 2. Google Colab usage

### 2.1 Runtime

1. Open [Google Colab](https://colab.research.google.com/)
2. Runtime → Change runtime type  
   - **CPU**: enough for current sklearn baseline  
   - **T4 GPU**: optional if you extend to CNN / ResNet later

### 2.2 Option A — easiest

```python
!git clone https://github.com/bits-pgaiml-mle/mp1-defect-classifier.git
%cd mp1-defect-classifier
!pip install -q -r requirements.txt

!python scripts/run_m2_pipeline.py
!python scripts/run_train.py
```

Predict with TestClient (recommended on Colab):

```python
from pathlib import Path
from fastapi.testclient import TestClient
from serving.api import app

client = TestClient(app)
print(client.get("/health").json())

sample = next(Path("data/raw/images/defective").glob("*.png"))
with sample.open("rb") as f:
    r = client.post("/predict", files={"file": (sample.name, f, "image/png")})
print(r.status_code, r.json())
```

Drift:

```python
!python monitoring/check_drift.py
```

### 2.3 Option B — step by step on Colab

```python
!python data/prepare_dataset.py --source synthetic
!python validation/validate_data.py
!python features/build_features.py
!python training/train.py
```

Then use the TestClient cell for `/predict`.

### 2.4 Optional: uvicorn on Colab

Possible with background + ngrok; **not required**. Prefer TestClient for demos.

---

## 3. What each option does

| Stage | Option A | Option B |
|-------|----------|----------|
| M2 data | `scripts/run_m2_pipeline.py` | prepare → validate → features |
| M3 train | `scripts/run_train.py` (includes M2) | `training/train.py` |
| M4 serve | uvicorn / TestClient | same |
| M5 drift | `monitoring/check_drift.py` | same |
