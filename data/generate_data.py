from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
IMAGES_DIR = RAW_DIR / "images"
MANIFEST_PATH = RAW_DIR / "manifest.csv"

N_PER_CLASS = 100
IMAGE_SIZE = 64
SEED = 42


def make_ok_image(size: int, rng: np.random.Generator) -> Image.Image:
    arr = rng.integers(140, 200, (size, size), dtype=np.uint8)
    return Image.fromarray(arr, mode="L").convert("RGB")


def make_defective_image(size: int, rng: np.random.Generator) -> Image.Image:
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


def main() -> None:
    rng = np.random.default_rng(SEED)
    rows = []

    for label, maker in [("ok", make_ok_image), ("defective", make_defective_image)]:
        class_dir = IMAGES_DIR / label
        class_dir.mkdir(parents=True, exist_ok=True)
        for i in range(N_PER_CLASS):
            img = maker(IMAGE_SIZE, rng)
            rel = Path("images") / label / f"{label}_{i:04d}.png"
            img.save(RAW_DIR / rel)
            rows.append(
                {
                    "image_id": f"{label}_{i:04d}",
                    "path": str(rel).replace("\\", "/"),
                    "label": label,
                    "width": IMAGE_SIZE,
                    "height": IMAGE_SIZE,
                }
            )

    df = pd.DataFrame(rows)
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(MANIFEST_PATH, index=False)
    print(f"Wrote {len(df)} images under {IMAGES_DIR}")
    print(f"Manifest -> {MANIFEST_PATH}")
    print(df["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
