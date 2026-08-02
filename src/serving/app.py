from fastapi import FastAPI, File, UploadFile
from pydantic import BaseModel

app = FastAPI(
    title="Defect Classifier Service",
    description="PCAM ZC412 Mini-Project-1 Flavor B — image defect/quality classifier",
    version="0.1.0",
)


class PredictResponse(BaseModel):
    label: str
    confidence: float
    model_version: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "defect-classifier", "model_loaded": False}


@app.post("/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(...)) -> PredictResponse:
    if file.content_type not in {"image/png", "image/jpeg", "image/jpg"}:
        raise ValueError("Unsupported content type. Upload PNG or JPEG.")
    raise NotImplementedError("Week 3: load best_model.pt and classify uploaded image")
