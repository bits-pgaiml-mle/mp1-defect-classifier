# DVC usage — mp1-defect-classifier

## What is versioned

| Path | Sources |
|------|---------|
| `data/versions/synthetic/` | Generated images + manifest |
| `data/versions/casting/` | Casting Product Image (Kaggle) |
| `data/versions/surface/` | Surface defect / crack datasets |
| `data/versions/all/` | Mix of all three |
| `data/raw/` | Active dataset (from config) |

## Commands

```bash
dvc repro
git add dvc.yaml dvc.lock .dvc .gitignore
git commit -m "Update DVC dataset snapshots"
git tag -f week1-data-v1
```

Optional local remote:

```bash
dvc remote add -d localremote ./dvc-storage
dvc push
```
