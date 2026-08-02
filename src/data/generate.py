from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "config.yaml"


def load_config() -> dict:
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _make_ok_image(size: int, rng: np.random.Generator) -> Image.Image:
    arr = rng.integers(140, 200, (size, size), dtype=np.uint8)
    img = Image.fromarray(arr, mode="L").convert("RGB")
    return img


def _make_defective_image(size: int, rng: np.random.Generator) -> Image.Image:
    arr = rng.integers(140, 200, (size, size), dtype=np.uint8)
    img = Image.fromarray(arr, mode="L").convert("RGB")
    draw = ImageDraw.Draw(img)
    for _ in range(int(rng.integers(1, 4))):
        x0 = int(rng.integers(0, size - 8))
        y0 = int(rng.integers(0, size - 8))
        x1 = int(min(size - 1, x0 + rng.integers(6, 18)))
        y1 = int(min(size - 1, y0 + rng.integers(6, 18)))
        draw.ellipse([x0, y0, x1, y1], fill=(20, 20, 20))
    return img


def generate_dataset(n_per_class: int, size: int, seed: int, out_dir: Path) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []

    for label, maker in [("ok", _make_ok_image), ("defective", _make_defective_image)]:
        class_dir = out_dir / label
        class_dir.mkdir(parents=True, exist_ok=True)
        for i in range(n_per_class):
            img = maker(size, rng)
            rel = Path(label) / f"{label}_{i:04d}.png"
            img.save(class_dir / rel.name)
            rows.append(
                {
                    "image_id": f"{label}_{i:04d}",
                    "path": str(Path("images") / rel).replace("\\", "/"),
                    "label": label,
                    "width": size,
                    "height": size,
                }
            )

    return pd.DataFrame(rows)


def main() -> None:
    cfg = load_config()
    raw_dir = ROOT / cfg["data"]["raw_dir"]
    manifest_path = ROOT / cfg["data"]["manifest_path"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    df = generate_dataset(
        n_per_class=int(cfg["data"]["sample_size_per_class"]),
        size=int(cfg["data"]["image_size"]),
        seed=int(cfg["data"]["random_seed"]),
        out_dir=raw_dir,
    )
    df.to_csv(manifest_path, index=False)
    print(f"Wrote {len(df)} images under {raw_dir}")
    print(f"Manifest -> {manifest_path}")
    print(df["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
