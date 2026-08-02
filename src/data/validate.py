import sys
from pathlib import Path

import pandas as pd
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "config.yaml"
ALLOWED_LABELS = {"ok", "defective"}


def load_config() -> dict:
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def validate(manifest: pd.DataFrame, expected_size: int) -> list[str]:
    errors: list[str] = []
    required = ["image_id", "path", "label", "width", "height"]
    missing = [c for c in required if c not in manifest.columns]
    if missing:
        errors.append(f"Missing columns: {missing}")
        return errors

    if manifest["image_id"].duplicated().any():
        errors.append("image_id has duplicates")

    bad_labels = set(manifest["label"].unique()) - ALLOWED_LABELS
    if bad_labels:
        errors.append(f"Unexpected labels: {bad_labels}")

    for _, row in manifest.iterrows():
        candidate = ROOT / "data" / "raw" / row["path"]
        if not candidate.exists():
            errors.append(f"Missing image file: {row['path']}")
            continue
        try:
            with Image.open(candidate) as img:
                w, h = img.size
                if w != expected_size or h != expected_size:
                    errors.append(f"Bad size for {row['path']}: {(w, h)}")
                if img.mode not in {"RGB", "L"}:
                    errors.append(f"Unexpected mode for {row['path']}: {img.mode}")
        except OSError as exc:
            errors.append(f"Unreadable image {row['path']}: {exc}")

    return errors


def main() -> None:
    cfg = load_config()
    manifest_path = ROOT / cfg["data"]["manifest_path"]
    if not manifest_path.exists():
        print(f"Manifest not found: {manifest_path}")
        print("Run: python -m src.data.generate")
        sys.exit(1)

    df = pd.read_csv(manifest_path)
    errors = validate(df, int(cfg["data"]["image_size"]))
    if errors:
        print("Validation FAILED:")
        for e in errors[:20]:
            print(f"  - {e}")
        if len(errors) > 20:
            print(f"  ... and {len(errors) - 20} more")
        sys.exit(1)

    print(f"Validation PASSED: {len(df)} images")
    print(df["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
