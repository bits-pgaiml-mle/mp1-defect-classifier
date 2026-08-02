from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

FEATURE_NAMES = [
    "mean_intensity",
    "std_intensity",
    "min_intensity",
    "max_intensity",
    "dark_pixel_ratio",
    "edge_strength",
]


def load_image(path: Path) -> Image.Image:
    img = Image.open(path)
    if img.mode != "L":
        img = img.convert("L")
    return img


def extract_features_from_array(arr: np.ndarray) -> dict:
    flat = arr.astype(np.float32)
    dark_ratio = float((flat < 60).mean())
    gy, gx = np.gradient(flat)
    edge = float(np.mean(np.sqrt(gx * gx + gy * gy)))
    return {
        "mean_intensity": float(flat.mean()),
        "std_intensity": float(flat.std()),
        "min_intensity": float(flat.min()),
        "max_intensity": float(flat.max()),
        "dark_pixel_ratio": dark_ratio,
        "edge_strength": edge,
    }


def extract_features_from_image(img: Image.Image) -> dict:
    arr = np.asarray(img.convert("L"))
    return extract_features_from_array(arr)


def extract_features_from_path(path: Path) -> dict:
    return extract_features_from_image(load_image(path))


def augment_image(img: Image.Image, mode: str = "none") -> Image.Image:
    if mode == "none":
        return img
    if mode == "flip":
        return ImageOps.mirror(img)
    if mode == "bright":
        return ImageEnhance.Brightness(img).enhance(1.25)
    if mode == "dark":
        return ImageEnhance.Brightness(img).enhance(0.75)
    raise ValueError(f"Unknown augmentation mode: {mode}")
