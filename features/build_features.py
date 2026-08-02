import json
import sqlite3
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "features"))
from image_features import FEATURE_NAMES, augment_image, extract_features_from_image, load_image

RAW_DIR = ROOT / "data" / "raw"
MANIFEST_PATH = RAW_DIR / "manifest.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
FEATURE_DB = ROOT / "feature_store" / "feature_store.db"
SCHEMA_PATH = ROOT / "data" / "feature_schema.json"
AUGMENT_CONTRACT = ROOT / "data" / "augmentation_contract.json"


def build_feature_table(manifest: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in manifest.iterrows():
        img_path = RAW_DIR / row["path"]
        base = load_image(img_path)
        for mode in ["none", "flip"]:
            img = augment_image(base, mode)
            feats = extract_features_from_image(img)
            feats["image_id"] = row["image_id"]
            feats["path"] = row["path"]
            feats["label"] = 1 if row["label"] == "defective" else 0
            feats["label_name"] = row["label"]
            feats["augment"] = mode
            rows.append(feats)
    return pd.DataFrame(rows)


def main() -> None:
    manifest = pd.read_csv(MANIFEST_PATH)
    feature_df = build_feature_table(manifest)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    FEATURE_DB.parent.mkdir(parents=True, exist_ok=True)

    feature_df.to_csv(PROCESSED_DIR / "image_features.csv", index=False)

    conn = sqlite3.connect(FEATURE_DB)
    feature_df.to_sql("defect_features", conn, if_exists="replace", index=False)
    conn.close()

    SCHEMA_PATH.write_text(json.dumps(FEATURE_NAMES, indent=2), encoding="utf-8")
    AUGMENT_CONTRACT.write_text(
        json.dumps(
            {
                "train_augmentations": ["none", "flip"],
                "serve_augmentation": "none",
                "note": "Serving must use the same extract_features_from_image logic as training",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Feature store: {len(feature_df)} rows | {len(FEATURE_NAMES)} features")
    print(f"SQLite -> {FEATURE_DB}")
    print(f"Schema -> {SCHEMA_PATH}")
    print(f"Features: {FEATURE_NAMES}")


if __name__ == "__main__":
    main()
