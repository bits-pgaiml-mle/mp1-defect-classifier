import csv
from datetime import datetime, timezone
from pathlib import Path

LOG_PATH = Path(__file__).resolve().parents[1] / "monitoring" / "logs" / "predictions.csv"
FIELDS = [
    "timestamp",
    "image_name",
    "predicted_label",
    "defective_probability",
    "confidence",
    "actual_label",
    "model_version",
]


def log_prediction(
    image_name: str,
    predicted_label: str,
    defective_probability: float,
    confidence: float,
    actual_label: str | None = None,
    model_version: str = "defect-classifier-v1",
) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    write_header = not LOG_PATH.exists()
    with LOG_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "image_name": image_name,
                "predicted_label": predicted_label,
                "defective_probability": defective_probability,
                "confidence": confidence,
                "actual_label": actual_label or "",
                "model_version": model_version,
            }
        )


if __name__ == "__main__":
    log_prediction("demo.png", "ok", 0.12, 0.88, actual_label="ok")
    print(f"Wrote demo log row -> {LOG_PATH}")
