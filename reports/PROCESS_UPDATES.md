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
| README with architecture + run steps | Done | Root `README.md` |

### Week 1 / M2 — data pipeline

| Item | Status | Evidence |
|------|--------|----------|
| Synthetic image dataset generation | Done | `data/generate_data.py` → `data/raw/images/{ok,defective}` + manifest |
| Immutable raw data folder | Done | `data/raw/` not overwritten by feature step |
| Schema validation (Pandera) | Done | `validation/validate_data.py` |
| File-level image checks | Done | Missing/corrupt/size/mode checks |
| Statistical / balance check | Done | Class count + ratio guard |
| Shared feature extraction | Done | `features/image_features.py` (train = serve) |
| Offline feature store (SQLite) | Done | `feature_store/feature_store.db` |
| Feature schema contract | Done | `data/feature_schema.json` |
| Basic augmentation contract | Done | flip for train; documented in `augmentation_contract.json` |
| Dataset versioning (DVC / Git tag) | Done | `dvc.yaml` + `week1-data-v1`; see `docs/DVC.md` |

### Later weeks (ahead of schedule — implemented as Taxila stubs/working paths)

| Week | Module | Status | Notes |
|------|--------|--------|-------|
| Week 2 | M3 | Working baseline | `training/train.py` — MLflow logreg vs HGB |
| Week 3 | M4 | Working baseline | `serving/api.py` — FastAPI `/health`, `/predict` |
| Week 4 | M5 | Working baseline | `monitoring/logger.py`, `check_drift.py`, drift report |

These can still be deepened later; core Week 1 focus remains data versioning + polish.

### Process / collaboration

| Item | Status |
|------|--------|
| Scaffold PR merged to `main` | Done |
| Taxila-alignment PR merged to `main` | Done |
| Teams group for coordination | Done (BITS mail) |
| Flavor confirmed on course spreadsheet as **only** Flavor B | Confirm with group |

---

## Pending for Week 1 (M1 foundations + M2 milestone)

### Still open — complete these to close Week 1

1. **Dataset versioning (required by brief)**
   - Initialize DVC **or** create an explicit Git tag for the raw dataset snapshot (e.g. `data-v0.1-week1`).
   - Document how a teammate restores that version.
2. **Week-1 verification checklist on a clean machine**
   - Fresh clone → `venv` → `pip install -r requirements.txt`
   - Run:
     ```bash
     python data/generate_data.py
     python validation/validate_data.py
     python features/build_features.py
     ```
   - Capture screenshot / log snippet for the report.
3. **Short Week-1 design note in the course report**
   - Why synthetic casting-like images
   - What schema/stat checks were chosen
   - Why shared `image_features.py` (avoid train–serve skew)
4. **Group process**
   - Confirm Flavor B is the single selected flavor (do not submit A/C).
   - Add member names/roles in README Team section.
   - Agree owners for Week-2 experiment write-up.

### Optional Week-1 polish (nice to have)

- Replace synthetic images with Kaggle casting dataset (keep same contracts).
- Add a one-command `scripts/run_m2_pipeline.py` wrapper (ETA repo already has a similar pattern).
- Tighten class-balance / PSI thresholds with justification in the report.

---

## Suggested next actions (this week)

| Priority | Action | Owner |
|----------|--------|-------|
| P0 | DVC init + first data version **or** Git tag `data-v0.1-week1` | TBD |
| P0 | Confirm Flavor B on Moodle/spreadsheet | Group |
| P1 | Fill README Team section | Group |
| P1 | Save Week-1 run logs/screenshots into `reports/` | TBD |
| P2 | Start formal report outline (course-page deliverable) | TBD |

---

## Milestone reminder (from brief / transcripts)

| Milestone | Expectation |
|-----------|-------------|
| Day 1–2 | Flavor + repo — **done** |
| End of Week 1 | Ingest + validate + features + **dataset version tagged** — **almost done** (versioning pending) |
| End of Week 2 | ≥2 tracked experiments + model choice justification |
| End of Week 3 | Packaged model + tested REST API |
| End of Week 4 / Day 28 | Monitoring, drift, retrain design, report + ≤10 min voiceover demo |

**Submission artifacts (do not forget):** GitHub code · Course-page report · Video demo with voiceover.
