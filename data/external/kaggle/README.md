# External / Kaggle data drop zone (Flavor B)

## Modes (`configs/data_source.yaml` or `--source`)

| Mode | What it does |
|------|----------------|
| `synthetic` | Generated casting-like PNGs only (default) |
| `kaggle` | Copy/resize images from `data/external/kaggle/casting/{ok,defective}` |
| `both` | Mix synthetic + Kaggle images into one manifest |

## How to use real Kaggle data

1. Download [Casting Product Image Data for Quality Inspection](https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product) (or similar ok/defective folders).
2. Place resized-ready images under:
   - `data/external/kaggle/casting/ok/`
   - `data/external/kaggle/casting/defective/`
3. Set in `configs/data_source.yaml`:

```yaml
data_source: kaggle
```

or run:

```bash
python data/prepare_dataset.py --source kaggle
python data/prepare_dataset.py --source both
```

If the external folders are empty, a small demo set is created automatically so the pipeline still runs.
