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

SOURCE_ALIASES = {
    "kaggle": "casting",
    "both": "all",
}
VALID_SOURCES = ("synthetic", "casting", "surface", "all")


def load_config() -> dict:
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def normalize_source(source: str) -> str:
    source = source.lower().strip()
    return SOURCE_ALIASES.get(source, source)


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


def ensure_demo_tree(root: Path, ok_sub: str, def_sub: str, tag: str) -> None:
    ok = root / ok_sub
    bad = root / def_sub
    if ok.exists() and bad.exists() and any(ok.glob("*")) and any(bad.glob("*")):
        return
    ok.mkdir(parents=True, exist_ok=True)
    bad.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(abs(hash(tag)) % (2**32))
    for i in range(20):
        gd.make_ok_image(64, rng).save(ok / f"demo_ok_{i:02d}.png")
        gd.make_defective_image(64, rng).save(bad / f"demo_def_{i:02d}.png")
    print(f"Created demo {tag} images under {root} (replace with real Kaggle extract)")


def collect_images(src_dir: Path) -> list[Path]:
    files: list[Path] = []
    for pattern in ("*.jpeg", "*.jpg", "*.png", "*.bmp"):
        files.extend(src_dir.glob(pattern))
        files.extend(src_dir.rglob(pattern))
    seen: set[Path] = set()
    unique: list[Path] = []
    for p in files:
        key = p.resolve()
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return sorted(unique)


def copy_folder_dataset(
    root: Path,
    ok_sub: str,
    def_sub: str,
    max_n: int,
    size: int,
    source_name: str,
) -> list[dict]:
    rows = []
    for label, sub in [("ok", ok_sub), ("defective", def_sub)]:
        src_dir = root / sub
        dest = IMAGES_DIR / label
        dest.mkdir(parents=True, exist_ok=True)
        files = collect_images(src_dir)[:max_n]
        for i, src in enumerate(files):
            name = f"{source_name}_{label}_{i:04d}.png"
            out = dest / name
            Image.open(src).convert("RGB").resize((size, size)).save(out)
            rows.append(
                {
                    "image_id": f"{source_name}_{label}_{i:04d}",
                    "path": f"images/{label}/{name}",
                    "label": label,
                    "width": size,
                    "height": size,
                    "data_source": source_name,
                }
            )
    return rows


def load_named_images(cfg: dict, name: str, max_n: int | None, size: int) -> list[dict]:
    section = cfg.get(name, {})
    root = ROOT / section.get("images_root", f"data/external/kaggle/{name}")
    ok_sub = section.get("ok_subdir", "ok")
    def_sub = section.get("defective_subdir", "defective")
    ensure_demo_tree(root, ok_sub, def_sub, name)
    n = int(max_n if max_n is not None else section.get("max_per_class", 200))
    return copy_folder_dataset(root, ok_sub, def_sub, n, size, name)


def prepare(source: str | None = None) -> None:
    cfg = load_config()
    source = normalize_source(source or cfg.get("data_source") or "synthetic")
    if source not in VALID_SOURCES:
        raise ValueError(f"data_source must be one of: {', '.join(VALID_SOURCES)}")

    size = int(cfg.get("synthetic", {}).get("image_size", 64))
    seed = int(cfg.get("synthetic", {}).get("seed", 42))
    reset_raw()
    rows: list[dict] = []

    if source == "synthetic":
        n = int(cfg.get("synthetic", {}).get("n_per_class", 100))
        rows = write_synthetic(n, seed, size)
    elif source == "casting":
        rows = load_named_images(cfg, "casting", None, size)
    elif source == "surface":
        rows = load_named_images(cfg, "surface", None, size)
    elif source == "all":
        all_cfg = cfg.get("all", {})
        rows.extend(write_synthetic(int(all_cfg.get("synthetic_per_class", 40)), seed, size))
        rows.extend(load_named_images(cfg, "casting", int(all_cfg.get("casting_per_class", 80)), size))
        rows.extend(load_named_images(cfg, "surface", int(all_cfg.get("surface_per_class", 80)), size))

    man = pd.DataFrame(rows)
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    man.to_csv(MANIFEST_PATH, index=False)
    print(f"Prepared source={source} -> {MANIFEST_PATH} ({len(man)} rows)")
    print(man["data_source"].value_counts().to_string())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare Flavor B data: synthetic | casting | surface | all"
    )
    parser.add_argument(
        "--source",
        choices=[*VALID_SOURCES, "kaggle", "both"],
        default=None,
        help="Override configs/data_source.yaml (kaggle=casting, both=all)",
    )
    args = parser.parse_args()
    prepare(args.source)


if __name__ == "__main__":
    main()
