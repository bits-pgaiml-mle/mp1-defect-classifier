import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

import generate_data as gd

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "data_source.yaml"
RAW_DIR = ROOT / "data" / "raw"
IMAGES_DIR = RAW_DIR / "images"
MANIFEST_PATH = RAW_DIR / "manifest.csv"


def load_config() -> dict:
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def reset_raw() -> None:
    if IMAGES_DIR.exists():
        shutil.rmtree(IMAGES_DIR)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)


def write_synthetic(n_per_class: int, seed: int, size: int, prefix: str = "synthetic") -> list[dict]:
    rng = np.random.default_rng(seed)
    rows = []
    for label, maker in [("ok", gd.make_ok_image), ("defective", gd.make_defective_image)]:
        class_dir = IMAGES_DIR / label
        class_dir.mkdir(parents=True, exist_ok=True)
        for i in range(n_per_class):
            img = maker(size, rng)
            name = f"{prefix}_{label}_{i:04d}.png"
            rel = Path("images") / label / name
            img.save(RAW_DIR / rel)
            rows.append(
                {
                    "image_id": f"{prefix}_{label}_{i:04d}",
                    "path": str(rel).replace("\\", "/"),
                    "label": label,
                    "width": size,
                    "height": size,
                    "data_source": "synthetic",
                }
            )
    return rows


def ensure_demo_kaggle_tree(root: Path) -> None:
    ok = root / "ok"
    bad = root / "defective"
    if ok.exists() and bad.exists() and any(ok.glob("*")) and any(bad.glob("*")):
        return
    ok.mkdir(parents=True, exist_ok=True)
    bad.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for i in range(20):
        gd.make_ok_image(64, rng).save(ok / f"demo_ok_{i:02d}.png")
        gd.make_defective_image(64, rng).save(bad / f"demo_def_{i:02d}.png")
    print(f"Created demo casting-like images under {root}")


def copy_kaggle(root: Path, ok_sub: str, def_sub: str, max_n: int, size: int) -> list[dict]:
    rows = []
    for label, sub in [("ok", ok_sub), ("defective", def_sub)]:
        src_dir = root / sub
        dest = IMAGES_DIR / label
        dest.mkdir(parents=True, exist_ok=True)
        files = sorted([*src_dir.glob("*.jpeg"), *src_dir.glob("*.jpg"), *src_dir.glob("*.png")])[:max_n]
        for i, src in enumerate(files):
            name = f"kaggle_{label}_{i:04d}.png"
            out = dest / name
            Image.open(src).convert("RGB").resize((size, size)).save(out)
            rows.append(
                {
                    "image_id": f"kaggle_{label}_{i:04d}",
                    "path": f"images/{label}/{name}",
                    "label": label,
                    "width": size,
                    "height": size,
                    "data_source": "kaggle",
                }
            )
    return rows


def prepare(source: str | None = None) -> None:
    cfg = load_config()
    source = (source or cfg.get("data_source") or "synthetic").lower().strip()
    size = int(cfg.get("synthetic", {}).get("image_size", 64))
    reset_raw()
    rows: list[dict] = []

    if source == "synthetic":
        n = int(cfg.get("synthetic", {}).get("n_per_class", 100))
        seed = int(cfg.get("synthetic", {}).get("seed", 42))
        rows = write_synthetic(n, seed, size)
    elif source == "kaggle":
        kcfg = cfg.get("kaggle", {})
        root = ROOT / kcfg.get("images_root", "data/external/kaggle/casting")
        ensure_demo_kaggle_tree(root)
        rows = copy_kaggle(
            root,
            kcfg.get("ok_subdir", "ok"),
            kcfg.get("defective_subdir", "defective"),
            int(kcfg.get("max_per_class", 200)),
            size,
        )
    elif source == "both":
        syn_n = int(cfg.get("both", {}).get("synthetic_per_class", 50))
        kag_n = int(cfg.get("both", {}).get("kaggle_per_class", 150))
        seed = int(cfg.get("synthetic", {}).get("seed", 42))
        rows.extend(write_synthetic(syn_n, seed, size))
        kcfg = cfg.get("kaggle", {})
        root = ROOT / kcfg.get("images_root", "data/external/kaggle/casting")
        ensure_demo_kaggle_tree(root)
        rows.extend(
            copy_kaggle(
                root,
                kcfg.get("ok_subdir", "ok"),
                kcfg.get("defective_subdir", "defective"),
                kag_n,
                size,
            )
        )
    else:
        raise ValueError("data_source must be one of: synthetic, kaggle, both")

    man = pd.DataFrame(rows)
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    man.to_csv(MANIFEST_PATH, index=False)
    print(f"Prepared source={source} -> {MANIFEST_PATH} ({len(man)} rows)")
    print(man["data_source"].value_counts().to_string())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["synthetic", "kaggle", "both"], default=None)
    args = parser.parse_args()
    prepare(args.source)


if __name__ == "__main__":
    main()
