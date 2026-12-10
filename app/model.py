"""Model + metrics loading for the Food-101 service (FA23-BCS-138).

model.pt and metrics.json are produced by kaggle/train.py and copied next to this file
before `docker build`, so the served model and /accuracy always come from the same run.
"""
import io, json, os
from pathlib import Path

import torch
import torch.nn as nn
import torchvision
from torchvision import transforms
from PIL import Image

MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).resolve().parent))
ACCURACY_FIELDS = ("accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id")

# identical to eval_tf() in kaggle/train.py -> /predict matches the reported test accuracy
TRANSFORM = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


def load_metrics(model_dir=MODEL_DIR):
    m = json.loads((Path(model_dir) / "metrics.json").read_text())
    missing = [k for k in ACCURACY_FIELDS if k not in m]
    if missing:
        raise ValueError(f"metrics.json misses fields {missing}")
    return m


def accuracy_payload(m):
    """Exactly the six fields the grader reads, with the right types."""
    return {"accuracy": float(m["accuracy"]), "model_version": str(m["model_version"]),
            "trained_on_batch": str(m["trained_on_batch"]), "gpus": int(m["gpus"]),
            "train_minutes": float(m["train_minutes"]), "student_id": str(m["student_id"])}


class Classifier:
    def __init__(self, model_dir=MODEL_DIR):
        torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))
        ck = torch.load(Path(model_dir) / "model.pt", map_location="cpu", weights_only=False)
        self.classes = list(ck["classes"])
        net = torchvision.models.resnet50(weights=None)
        net.fc = nn.Linear(net.fc.in_features, len(self.classes))
        net.load_state_dict(ck["state_dict"])
        self.net = net.eval()

    def predict_bytes(self, data: bytes):
        img = Image.open(io.BytesIO(data))
        img.load()                                   # raises on truncated / non-image data
        x = TRANSFORM(img.convert("RGB")).unsqueeze(0)
        with torch.inference_mode():
            probs = torch.softmax(self.net(x), dim=1)[0]
        conf, idx = probs.max(0)
        return {"label": self.classes[int(idx)], "confidence": round(float(conf), 4)}
