# External data drop zone (Flavor B)

## Modes (`configs/data_source.yaml` or `--source`)

| Mode | Dataset |
|------|---------|
| `synthetic` | Generated casting-like PNGs (default) |
| `casting` | [Casting Product Image Data for Quality Inspection](https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product) |
| `surface` | Surface defect / crack detection (e.g. [Surface Crack Detection](https://www.kaggle.com/datasets/arunrk7/surface-crack-detection); also works with NEU/GC10-style folders) |
| `all` | Mix of synthetic + casting + surface |

Aliases: `kaggle` → `casting`, `both` → `all`.

## Folder layout after download

**Casting** → `data/external/kaggle/casting/`

```text
casting/
  ok/          # or map via casting.ok_subdir
  defective/
```

Typical Kaggle layout uses `train/ok`, `train/defective` — either flatten into `ok`/`defective` or set `ok_subdir` / `defective_subdir` in config.

**Surface** → `data/external/kaggle/surface/`

```text
surface/
  Negative/    # ok (no crack) — default for arunrk7/surface-crack-detection
  Positive/    # defective
```

Adjust `surface.ok_subdir` / `surface.defective_subdir` if your extract uses `Normal`/`Defect` or similar.

## Commands

```bash
python data/prepare_dataset.py --source synthetic
python data/prepare_dataset.py --source casting
python data/prepare_dataset.py --source surface
python data/prepare_dataset.py --source all
```

If external folders are empty, a small demo set is created so the pipeline still runs.
