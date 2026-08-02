import json
from pathlib import Path

import pandas as pd
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "config.yaml"


def load_config() -> dict:
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def preprocess_split(manifest: pd.DataFrame, seed: int, test_size: float) -> dict:
    shuffled = manifest.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    split_idx = int(len(shuffled) * (1.0 - test_size))
    train_df = shuffled.iloc[:split_idx]
    test_df = shuffled.iloc[split_idx:]
    return {"train": train_df, "test": test_df}


def main() -> None:
    cfg = load_config()
    manifest = pd.read_csv(ROOT / cfg["data"]["manifest_path"])
    processed_dir = ROOT / cfg["data"]["processed_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)

    splits = preprocess_split(
        manifest,
        seed=int(cfg["data"]["random_seed"]),
        test_size=float(cfg["training"]["test_size"]),
    )

    for name, frame in splits.items():
        out_csv = processed_dir / f"{name}_manifest.csv"
        frame.to_csv(out_csv, index=False)

    sample_path = ROOT / "data" / "raw" / manifest.iloc[0]["path"]
    with Image.open(sample_path) as img:
        meta = {
            "num_images": int(len(manifest)),
            "image_size": int(cfg["data"]["image_size"]),
            "mode": img.mode,
            "classes": sorted(manifest["label"].unique().tolist()),
            "augmentation": ["horizontal_flip", "brightness_jitter"],
        }
    meta_path = processed_dir / "preprocess_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Wrote splits + meta under {processed_dir}")


if __name__ == "__main__":
    main()
