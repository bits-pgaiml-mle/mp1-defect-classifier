from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    print("Week 2 stub: train and compare CNN vs transfer-learning models with MLflow.")
    print(f"Expect manifests at: {ROOT / 'data' / 'processed'}")
    print(f"Expect model artifact at: {ROOT / 'models' / 'best_model.pt'}")
    raise SystemExit(
        "Not implemented yet. Implement after Week-1 image pipeline is complete."
    )


if __name__ == "__main__":
    main()
