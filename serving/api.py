import json
import sys
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "features"))
from image_features import extract_features_from_image

MODEL_PATH = ROOT / "model_store" / "best_model.joblib"
SCHEMA_PATH = ROOT / "data" / "feature_schema.json"
VERSION = "defect-classifier-v1"

app = FastAPI(title="Defect Quality Classifier API", version="1.0")

model = None
SCHEMA = []
if MODEL_PATH.exists() and SCHEMA_PATH.exists():
    model = joblib.load(MODEL_PATH)
    SCHEMA = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


class PredictResponse(BaseModel):
    label: str
    confidence: float
    defective_probability: float
    model_version: str


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "model_version": VERSION,
    }


@app.post("/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(...)) -> PredictResponse:
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run training/train.py first.")
    if file.content_type not in {"image/png", "image/jpeg", "image/jpg"}:
        raise HTTPException(status_code=400, detail="Upload PNG or JPEG image")

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file")

    try:
        from io import BytesIO

        img = Image.open(BytesIO(raw))
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"Unreadable image: {exc}") from exc

    feats = extract_features_from_image(img)
    x = np.array([[feats[col] for col in SCHEMA]], dtype=np.float32)
    prob = float(model.predict_proba(x)[0][1])
    label = "defective" if prob >= 0.5 else "ok"
    confidence = prob if label == "defective" else 1.0 - prob

    return PredictResponse(
        label=label,
        confidence=round(confidence, 4),
        defective_probability=round(prob, 4),
        model_version=VERSION,
    )
