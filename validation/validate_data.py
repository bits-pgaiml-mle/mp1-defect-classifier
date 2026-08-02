import sys
from pathlib import Path

import pandas as pd
import pandera.pandas as pa
from pandera import Check, Column, DataFrameSchema
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
MANIFEST_PATH = RAW_DIR / "manifest.csv"
EXPECTED_SIZE = 64

SCHEMA = DataFrameSchema(
    {
        "image_id": Column(str, unique=True, nullable=False),
        "path": Column(str, nullable=False),
        "label": Column(str, checks=Check.isin(["ok", "defective"]), nullable=False),
        "width": Column(int, checks=Check.equal_to(EXPECTED_SIZE), nullable=False),
        "height": Column(int, checks=Check.equal_to(EXPECTED_SIZE), nullable=False),
        "data_source": Column(
            str,
            checks=Check.isin(["synthetic", "casting", "surface", "kaggle"]),
            required=False,
            nullable=True,
        ),
    },
    strict=False,
    coerce=True,
)


def validate_image_files(manifest: pd.DataFrame) -> None:
    errors = []
    for _, row in manifest.iterrows():
        img_path = RAW_DIR / row["path"]
        if not img_path.exists():
            errors.append(f"Missing file: {row['path']}")
            continue
        try:
            with Image.open(img_path) as img:
                if img.size != (EXPECTED_SIZE, EXPECTED_SIZE):
                    errors.append(f"Bad size {img.size} for {row['path']}")
                if img.mode not in {"RGB", "L"}:
                    errors.append(f"Bad mode {img.mode} for {row['path']}")
        except OSError as exc:
            errors.append(f"Unreadable {row['path']}: {exc}")
    if errors:
        raise ValueError("Image file validation failed:\n- " + "\n- ".join(errors[:20]))


def validate_label_balance(manifest: pd.DataFrame) -> None:
    counts = manifest["label"].value_counts()
    if counts.min() < 20:
        raise ValueError(f"Class imbalance too severe / too few samples: {counts.to_dict()}")
    ratio = counts.max() / max(counts.min(), 1)
    if ratio > 5:
        raise ValueError(f"Statistical check failed: class ratio {ratio:.2f} > 5")


def main() -> None:
    if not MANIFEST_PATH.exists():
        print(f"Manifest not found: {MANIFEST_PATH}")
        print("Run: python data/prepare_dataset.py")
        sys.exit(1)

    df = pd.read_csv(MANIFEST_PATH)
    try:
        validated = SCHEMA.validate(df, lazy=True)
        validate_image_files(validated)
        validate_label_balance(validated)
    except Exception as exc:
        print("Validation FAILED")
        print(exc)
        sys.exit(1)

    print(f"PASS: {len(validated)} images validated — schema + file + statistical checks passed")
    print(validated["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
