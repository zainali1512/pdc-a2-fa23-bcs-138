"""Food-101 classifier REST service (FastAPI) - FA23-BCS-138.

GET  /accuracy -> {"accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id"}
POST /predict  -> multipart field "image" -> {"label": <one of 101 classes>, "confidence": <0..1>}
"""
from fastapi import FastAPI, File, UploadFile, HTTPException
from PIL import UnidentifiedImageError

from app.model import Classifier, load_metrics, accuracy_payload

METRICS = load_metrics()
CLASSIFIER = Classifier()

app = FastAPI(title="Food-101 classifier - FA23-BCS-138", version=str(METRICS["model_version"]))


@app.get("/accuracy")
def accuracy():
    return accuracy_payload(METRICS)


@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    data = await image.read()
    if not data:
        raise HTTPException(status_code=400, detail="field 'image' is empty")
    try:
        return CLASSIFIER.predict_bytes(data)
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(status_code=400, detail="field 'image' is not a valid image")


@app.get("/health")
def health():
    return {"status": "ok", "model_version": METRICS["model_version"], "classes": len(CLASSIFIER.classes)}


@app.get("/")
def root():
    return {"service": "food101-classifier", "student_id": METRICS["student_id"],
            "endpoints": ["GET /accuracy", "POST /predict (multipart field 'image')", "GET /health", "GET /docs"]}
