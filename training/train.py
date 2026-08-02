import json
import sqlite3
import sys
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
FEATURE_DB = ROOT / "feature_store" / "feature_store.db"
SCHEMA_PATH = ROOT / "data" / "feature_schema.json"
MODEL_DIR = ROOT / "model_store"


def load_xy():
    conn = sqlite3.connect(FEATURE_DB)
    df = pd.read_sql("SELECT * FROM defect_features", conn)
    conn.close()
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    X = df[schema]
    y = df["label"]
    return X, y, schema


def run_experiment(name: str, model, params: dict) -> dict:
    X, y, schema = load_xy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    mlflow.set_experiment("defect_quality_classifier")
    with mlflow.start_run(run_name=name):
        mlflow.log_params(params)
        mlflow.log_param("n_features", len(schema))
        mlflow.log_param("features", ",".join(schema))

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "roc_auc": float(roc_auc_score(y_test, y_prob)),
            "f1": float(f1_score(y_test, y_pred)),
        }
        mlflow.log_metrics(metrics)

        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        model_path = MODEL_DIR / f"{name}.joblib"
        joblib.dump(model, model_path)
        mlflow.sklearn.log_model(model, artifact_path="model")
        mlflow.log_artifact(str(SCHEMA_PATH))

        print(f"Run: {name}")
        for k, v in metrics.items():
            print(f"  {k:10s}: {v:.4f}")
        return metrics


def main() -> None:
    if not FEATURE_DB.exists():
        print(f"Feature store missing: {FEATURE_DB}")
        print("Run: python validation/validate_data.py && python features/build_features.py")
        sys.exit(1)

    results = {}
    results["logreg"] = run_experiment(
        "logreg",
        LogisticRegression(max_iter=1000, random_state=42),
        {"model": "LogisticRegression", "max_iter": 1000, "C": 1.0},
    )
    results["hgb"] = run_experiment(
        "hgb",
        HistGradientBoostingClassifier(max_depth=4, learning_rate=0.1, random_state=42),
        {"model": "HistGradientBoostingClassifier", "max_depth": 4, "learning_rate": 0.1},
    )

    best_name = max(results, key=lambda k: results[k]["f1"])
    best_src = MODEL_DIR / f"{best_name}.joblib"
    best_dst = MODEL_DIR / "best_model.joblib"
    joblib.dump(joblib.load(best_src), best_dst)

    decision = {
        "best_model": best_name,
        "metrics": results[best_name],
        "justification": (
            f"Selected {best_name} based on highest F1 on held-out test split. "
            "Image statistics features are shared with serving via data/feature_schema.json."
        ),
    }
    (MODEL_DIR / "model_decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(f"Best model -> {best_dst} ({best_name})")
    print("Compare runs: mlflow ui")


if __name__ == "__main__":
    main()
