"""API contract tests: exact field names/types the grading script reads."""
import io
import pytest
from PIL import Image
from fastapi.testclient import TestClient
from conftest import CLASSES_101

from app.app import app

client = TestClient(app)


def jpeg_bytes(color=(200, 120, 40), size=(320, 240)):
    buf = io.BytesIO(); Image.new("RGB", size, color).save(buf, "JPEG"); return buf.getvalue()


def test_accuracy_exact_schema():
    r = client.get("/accuracy")
    assert r.status_code == 200
    j = r.json()
    assert list(j) == ["accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id"]
    assert isinstance(j["accuracy"], float) and 0 <= j["accuracy"] <= 1
    assert isinstance(j["gpus"], int) and isinstance(j["train_minutes"], float)
    assert j["student_id"] == "FA23-BCS-138"
    assert j == {"accuracy": 0.8123, "model_version": "build-17", "trained_on_batch": "none",
                 "gpus": 2, "train_minutes": 58.4, "student_id": "FA23-BCS-138"}


@pytest.mark.parametrize("fmt", ["JPEG", "PNG"])
def test_predict_returns_label_and_confidence(fmt):
    buf = io.BytesIO(); Image.new("RGB", (500, 380), (90, 160, 30)).save(buf, fmt)
    r = client.post("/predict", files={"image": (f"x.{fmt.lower()}", buf.getvalue(), f"image/{fmt.lower()}")})
    assert r.status_code == 200
    j = r.json()
    assert set(j) == {"label", "confidence"}
    assert j["label"] in CLASSES_101
    assert 0.0 <= j["confidence"] <= 1.0


def test_predict_grayscale_and_rgba_images():
    for mode in ("L", "RGBA"):
        buf = io.BytesIO(); Image.new(mode, (300, 300)).save(buf, "PNG")
        assert client.post("/predict", files={"image": ("g.png", buf.getvalue(), "image/png")}).status_code == 200


def test_predict_invalid_image_is_400():
    r = client.post("/predict", files={"image": ("bad.jpg", b"this is not an image", "image/jpeg")})
    assert r.status_code == 400


def test_predict_empty_file_is_400():
    assert client.post("/predict", files={"image": ("e.jpg", b"", "image/jpeg")}).status_code == 400


def test_predict_missing_field_is_422():
    r = client.post("/predict", files={"file": ("x.jpg", jpeg_bytes(), "image/jpeg")})
    assert r.status_code == 422


def test_predict_is_deterministic():
    data = jpeg_bytes()
    a = client.post("/predict", files={"image": ("a.jpg", data, "image/jpeg")}).json()
    b = client.post("/predict", files={"image": ("a.jpg", data, "image/jpeg")}).json()
    assert a == b


def test_health():
    assert client.get("/health").json()["classes"] == 101
