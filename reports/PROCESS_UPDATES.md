# Process Updates — mp1-defect-classifier (Flavor B)

**Course:** PCAM ZC412 / PCAMZG412 Machine Learning Engineering  
**Group org:** [bits-pgaiml-mle](https://github.com/bits-pgaiml-mle)  
**Last updated:** 02 Aug 2026

> Note on modules: Mini-project **Week 1** maps to **M2** (data ingestion, validation, features, dataset versioning) in the assignment brief. **M1** is foundations (environment, repo layout, reproducible project structure). Both are covered below.

---

## Progress till now

### Setup / M1 foundations

| Item | Status | Notes |
|------|--------|-------|
| GitHub org + repo | Done | `bits-pgaiml-mle/mp1-defect-classifier` |
| Local clone + Git identity (WILP email) | Done | Commits attributed to BITS mail |
| Project layout (Taxila-aligned) | Done | `data/ validation/ features/ training/ serving/ monitoring/` |
| Virtual environment + `requirements.txt` | Done | Local `.venv` used for verification |
| README + USAGE (Option A / Option B) | Done | Root `README.md`, `USAGE.md` |

### Week 1 / M2 — data pipeline

| Item | Status | Evidence |
|------|--------|----------|
| Multi-source prepare | Done | `synthetic` / `casting` / `surface` / `all` via `data/prepare_dataset.py` |
| Synthetic image dataset generation | Done | `data/generate_data.py` (used by prepare) |
| Immutable raw data folder | Done | `data/raw/` not overwritten by feature step |
| Schema validation (Pandera) | Done | `validation/validate_data.py` |
| File-level image checks | Done | Missing/corrupt/size/mode checks |
| Statistical / balance check | Done | Class count + ratio guard |
| Shared feature extraction | Done | `features/image_features.py` (train = serve) |
| Offline feature store (SQLite) | Done | `feature_store/feature_store.db` |
| Feature schema contract | Done | `data/feature_schema.json` |
| Basic augmentation contract | Done | flip for train; documented in `augmentation_contract.json` |
| Option A runner | Done | `scripts/run_m2_pipeline.py`, `scripts/run_train.py` |
| Dataset versioning (DVC / Git tag) | **Done** | `dvc.yaml` + `week1-data-v1`; see `docs/DVC.md` |

### Later weeks (ahead of schedule — implemented as Taxila stubs/working paths)

| Week | Module | Status | Notes |
|------|--------|--------|-------|
| Week 2 | M3 | Working baseline | `training/train.py` — MLflow logreg vs HGB |
| Week 3 | M4 | Working baseline | `serving/api.py` — FastAPI `/health`, `/predict` |
| Week 4 | M5 | Working baseline | `monitoring/logger.py`, `check_drift.py`, drift report |

### Process / collaboration

| Item | Status |
|------|--------|
| Scaffold + Taxila + data-source + DVC PRs merged to `main` | Done |
| Teams group for coordination | Done (BITS mail) |
| Flavor confirmed on course spreadsheet | Confirm with group |

---

## Pending for Week 1 (process / report — code done)

1. **Week-1 verification checklist on a clean machine**
   - Fresh clone → `venv` → `pip install -r requirements.txt`
   - Option A: `python scripts/run_m2_pipeline.py`
   - Or Option B: prepare → validate → features
   - Capture screenshot / log snippet for the report
2. **Short Week-1 design note in the course report**
   - Why synthetic + optional casting/surface sources
   - What schema/stat checks were chosen
   - Why shared `image_features.py` (avoid train–serve skew)
   - How DVC snapshots all sources (`docs/DVC.md`)
3. **Group process**
   - Confirm Flavor B is the single selected flavor (do not submit A/C) if B is the submission choice
   - Add member names/roles in README Team section

---

## Suggested next actions

| Priority | Action | Owner |
|----------|--------|-------|
| P0 | Confirm selected flavor on Moodle/spreadsheet | Group |
| P1 | Fill README Team section | Group |
| P1 | Save Week-1 run logs/screenshots into `reports/` | TBD |
| P2 | Start formal report outline (course-page deliverable) | TBD |

---

## Milestone reminder (from brief / transcripts)

| Milestone | Expectation |
|-----------|-------------|
| Day 1–2 | Flavor + repo — **done** |
| End of Week 1 | Ingest + validate + features + **dataset version tagged** — **done** (process notes remain) |
| End of Week 2 | ≥2 tracked experiments + model choice justification |
| End of Week 3 | Packaged model + tested REST API |
| End of Week 4 / Day 28 | Monitoring, drift, retrain design, report + ≤10 min voiceover demo |

**Submission artifacts (do not forget):** GitHub code · Course-page report · Video demo with voiceover.
