import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "features"))
from image_features import augment_image, extract_features_from_image, load_image

FEATURE_CSV = ROOT / "data" / "processed" / "image_features.csv"
RAW_DIR = ROOT / "data" / "raw"
MANIFEST = RAW_DIR / "manifest.csv"
REPORT = ROOT / "reports" / "drift_report.md"
SCHEMA = json.loads((ROOT / "data" / "feature_schema.json").read_text(encoding="utf-8"))


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    eps = 1e-6
    quantiles = np.linspace(0, 100, bins + 1)
    cuts = np.unique(np.percentile(expected, quantiles))
    if len(cuts) < 3:
        return 0.0
    expected_counts = np.histogram(expected, bins=cuts)[0].astype(float)
    actual_counts = np.histogram(actual, bins=cuts)[0].astype(float)
    expected_perc = expected_counts / max(expected_counts.sum(), 1.0) + eps
    actual_perc = actual_counts / max(actual_counts.sum(), 1.0) + eps
    return float(np.sum((actual_perc - expected_perc) * np.log(actual_perc / expected_perc)))


def simulate_shifted_features(manifest: pd.DataFrame, mode: str = "dark") -> pd.DataFrame:
    rows = []
    sample = manifest.sample(n=min(80, len(manifest)), random_state=42)
    for _, row in sample.iterrows():
        img = augment_image(load_image(RAW_DIR / row["path"]), mode)
        feats = extract_features_from_image(img)
        feats["label_name"] = row["label"]
        rows.append(feats)
    return pd.DataFrame(rows)


def main() -> None:
    if not FEATURE_CSV.exists():
        print("Processed features missing. Run features/build_features.py first.")
        sys.exit(1)

    baseline = pd.read_csv(FEATURE_CSV)
    baseline = baseline[baseline["augment"] == "none"]
    manifest = pd.read_csv(MANIFEST)
    shifted = simulate_shifted_features(manifest, mode="dark")

    lines = [
        "# Drift Simulation & Retraining Design",
        "",
        "**Project:** mp1-defect-classifier (Flavor B)",
        "**Aligned with:** Taxila M2/M5 patterns (feature contract + distribution monitoring)",
        "",
        "## Scenario",
        "",
        "Simulated lighting shift by darkening production images (`augment=dark`).",
        "",
        "## Feature PSI (baseline vs darkened)",
        "",
        "| Feature | PSI | Signal |",
        "|---------|-----|--------|",
    ]

    triggered = []
    for col in SCHEMA:
        score = psi(baseline[col].to_numpy(), shifted[col].to_numpy())
        flag = "HIGH" if score >= 0.2 else "WATCH" if score >= 0.1 else "OK"
        if flag != "OK":
            triggered.append(col)
        lines.append(f"| {col} | {score:.4f} | {flag} |")

    lines.extend(
        [
            "",
            "## Retraining trigger",
            "",
            "- Retrain when >=2 features have PSI >= 0.20 **or** rolling accuracy < 0.85.",
            "- Require at least 100 reviewed labels before automatic retrain.",
            f"- Features currently above watch/high: {', '.join(triggered) if triggered else 'none'}",
            "",
            "## Decision",
            "",
            "Lighting/angle changes are expected on the line; monitoring uses the same shared "
            "`features/image_features.py` extraction used by training and serving to avoid train-serve skew.",
        ]
    )
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote drift report -> {REPORT}")


if __name__ == "__main__":
    main()
