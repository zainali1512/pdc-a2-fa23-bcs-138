import json
import os
from pathlib import Path

from flask import Flask, jsonify, request
from PIL import Image
import torch
from torchvision import models, transforms

ROOT = Path(os.environ.get("MODEL_DIR", "/app"))
app = Flask(__name__)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
classes = [line.strip() for line in (ROOT / "classes.txt").read_text().splitlines() if line.strip()]
metrics_path = ROOT / "metrics.json"
metrics = json.loads(metrics_path.read_text())
if metrics.get("accuracy") is None:
    raise RuntimeError("Model metrics are pending; train the Kaggle model before building the image")
preprocess = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
model = models.resnet50(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, len(classes))
model.load_state_dict(torch.load(ROOT / "model.pt", map_location=device, weights_only=True))
model.to(device).eval()

@app.get("/accuracy")
def accuracy():
    return jsonify(metrics)

@app.post("/predict")
def predict():
    if "image" not in request.files:
        return jsonify({"error": "multipart field 'image' is required"}), 400
    try:
        image = Image.open(request.files["image"].stream).convert("RGB")
        with torch.inference_mode():
            probabilities = torch.softmax(model(preprocess(image).unsqueeze(0).to(device)), dim=1)[0]
        score, index = probabilities.max(dim=0)
        return jsonify({"label": classes[index.item()], "confidence": round(score.item(), 6)})
    except Exception:
        return jsonify({"error": "invalid image"}), 400

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)
