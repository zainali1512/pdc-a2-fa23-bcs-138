"""Re-creates the instructor's automated check against a running app.

  python scripts/grader_check.py --url http://<vm-ip> --images <food-101>/images --test test.txt [--n 200]

Run it e.g. in a Kaggle notebook (images are there; enable internet) or locally on a test folder.
Checks: /accuracy JSON fields + types, accuracy >= 0.70, student_id, gpus == 2, 30 <= train_minutes <= 90,
/predict accuracy on n random test images >= 0.65 and within 8 percentage points of the reported accuracy.
"""
import argparse, json, random, sys
from pathlib import Path
import requests

FIELDS = {"accuracy": float, "model_version": str, "trained_on_batch": str,
          "gpus": int, "train_minutes": float, "student_id": str}

ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True)
ap.add_argument("--images", required=True)
ap.add_argument("--test", required=True)
ap.add_argument("--n", type=int, default=200)
ap.add_argument("--student", default="FA23-BCS-138")
a = ap.parse_args()
url = a.url.rstrip("/")
ok = True

def check(cond, msg):
    global ok
    print(("PASS " if cond else "FAIL ") + msg)
    ok &= bool(cond)

acc = requests.get(f"{url}/accuracy", timeout=15).json()
print("/accuracy ->", json.dumps(acc))
for k, t in FIELDS.items():
    check(k in acc and isinstance(acc[k], (int, float) if t is float else t), f"field {k} ({t.__name__})")
check(0 <= acc["accuracy"] <= 1, "accuracy is a fraction")
check(acc["accuracy"] >= 0.70, "accuracy >= 0.70")
check(acc["student_id"] == a.student, f"student_id == {a.student}")
check(acc["gpus"] == 2, "gpus == 2")
check(30 <= acc["train_minutes"] <= 90, "30 <= train_minutes <= 90")

ids = [l.strip() for l in open(a.test) if l.strip()]
sample = random.Random(0).sample(ids, min(a.n, len(ids)))
correct = 0
for i, iid in enumerate(sample, 1):
    with open(Path(a.images) / f"{iid}.jpg", "rb") as fh:
        r = requests.post(f"{url}/predict", files={"image": (f"{iid.split('/')[1]}.jpg", fh, "image/jpeg")},
                          timeout=30).json()
    correct += r["label"] == iid.split("/")[0]
    if i % 50 == 0:
        print(f"  {i}/{len(sample)} predicted, running acc={correct / i:.3f}  last={r}")
pacc = correct / len(sample)
check(pacc >= 0.65, f"/predict accuracy {pacc:.3f} >= 0.65")
check(abs(pacc - acc["accuracy"]) <= 0.08, f"|{pacc:.3f} - {acc['accuracy']:.3f}| <= 0.08")
print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
