# DVC usage — mp1-defect-classifier

## What is versioned

| Path | Sources |
|------|---------|
| `data/versions/synthetic/` | Generated images + manifest |
| `data/versions/casting/` | Casting Product Image (Kaggle) |
| `data/versions/surface/` | Surface defect / crack datasets |
| `data/versions/all/` | Mix of all three |
| `data/raw/manifest.csv` | Active manifest (from `configs/data_source.yaml`) |
| `data/raw/images/` | Active image tree |

Tracked via `dvc.yaml` stage `snapshot_datasets` (see `dvc.lock`).

## Setup

```bash
pip install -r requirements.txt
dvc pull   # if local remote has been pushed; otherwise regenerate below
```

## Regenerate and version all sources

```bash
dvc repro
# or: python scripts/snapshot_datasets.py
git add dvc.yaml dvc.lock .dvc .gitignore data/.gitignore data/raw/.gitignore
git commit -m "Update DVC dataset snapshots"
git tag -f week1-data-v1
```

## Switch active source without full repro

```bash
python data/prepare_dataset.py --source casting
```

## Local remote (optional)

```bash
dvc remote add -d localremote ./dvc-storage
dvc push
```

`dvc-storage/` is gitignored; teammates without the remote can run `dvc repro`.
