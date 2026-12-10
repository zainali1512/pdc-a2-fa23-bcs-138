"""Shared fixtures: a tiny fake Food-101 tree and a random 101-class model so tests run anywhere."""
import json, os, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "kaggle"))

# --- model dir for the API tests (must exist before app.app is imported) -----------------------
_MODEL_DIR = Path(tempfile.mkdtemp(prefix="food101_model_"))
os.environ["MODEL_DIR"] = str(_MODEL_DIR)

import torch, torchvision  # noqa: E402

CLASSES_101 = [f"class_{i:03d}" for i in range(100)] + ["apple_pie"]
_net = torchvision.models.resnet50(weights=None)
_net.fc = torch.nn.Linear(_net.fc.in_features, 101)
torch.save({"state_dict": _net.state_dict(), "classes": sorted(CLASSES_101), "arch": "resnet50"},
           _MODEL_DIR / "model.pt")
(_MODEL_DIR / "metrics.json").write_text(json.dumps({
    "accuracy": 0.8123, "model_version": "build-17", "trained_on_batch": "none", "gpus": 2,
    "train_minutes": 58.4, "student_id": "FA23-BCS-138", "mode": "first_run"}))
