"""Split + training-logic tests (no leakage, metrics carry-over, batch detection)."""
import csv, json, os, random, subprocess, sys
from pathlib import Path
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
import split as split_mod                  # instructor's split.py
import train as train_mod                  # kaggle/train.py


def make_fake_food(root: Path, n_cls=4, per=30):
    classes = ["apple_pie", "baby_back_ribs", "baklava", "beef_carpaccio", "beef_tartare", "beet_salad"][:n_cls]
    meta = root / "food-101" / "meta"; meta.mkdir(parents=True)
    (meta / "classes.txt").write_text("\n".join(classes) + "\n")
    tr, te = [], []
    rnd = random.Random(0)
    for ci, c in enumerate(classes):
        (root / "food-101" / "images" / c).mkdir(parents=True)
        for i in range(per):
            col = tuple(min(255, max(0, v + rnd.randint(-30, 30))) for v in [(60 * ci) % 255, 120, 255 - 50 * ci])
            Image.new("RGB", (96, 80), col).save(root / "food-101" / "images" / c / f"{1000 + i}.jpg")
            (tr if i < per * 3 // 4 else te).append(f"{c}/{1000 + i}")
    (meta / "train.txt").write_text("\n".join(tr) + "\n")
    (meta / "test.txt").write_text("\n".join(te) + "\n")
    return root / "food-101", classes


def test_config_file_unchanged():
    cfg = json.loads((ROOT / "config" / "FA23-BCS-138.json").read_text())
    assert cfg["student_id"] == "FA23-BCS-138" and cfg["seed"] == 955086399
    assert (cfg["train_frac"], cfg["test_frac"], cfg["reserved_frac"]) == (0.7, 0.2, 0.1)
    assert cfg["dataset"] == "dansbecker/food-101"


def test_train_py_split_identical_to_split_py(tmp_path):
    food, _ = make_fake_food(tmp_path)
    assert train_mod.split(955086399, food, 0.7, 0.2) == split_mod.split(955086399, food, 0.7, 0.2)
    assert train_mod.SEED == 955086399 and train_mod.STUDENT_ID == "FA23-BCS-138"


def test_split_is_disjoint_and_stratified(tmp_path):
    food, classes = make_fake_food(tmp_path, n_cls=3, per=40)
    tr, te, res = split_mod.split(955086399, food, 0.7, 0.2)
    assert not (set(tr) & set(te)) and not (set(tr) & set(res)) and not (set(te) & set(res))
    assert len(tr) + len(te) + len(res) == 120
    for c in classes:
        assert sum(i.startswith(c + "/") for i in tr) == 28 and sum(i.startswith(c + "/") for i in te) == 8


def test_find_batch_uses_header_and_newest(tmp_path, monkeypatch):
    food, _ = make_fake_food(tmp_path / "in")
    b = tmp_path / "in" / "batches"; b.mkdir()
    (b / "notes.csv").write_text("a,b\n1,2\n")
    (b / "batch_01.csv").write_text("image_id,label\napple_pie/1000,apple_pie\n")
    (b / "batch_02.csv").write_text("image_id,label\napple_pie/1001,apple_pie\n")
    monkeypatch.setattr(train_mod, "INPUT_DIR", tmp_path / "in")
    assert train_mod.find_batch(food).name == "batch_02.csv"


def test_eval_preprocessing_matches_app():
    from app.model import TRANSFORM
    assert repr(TRANSFORM) == repr(train_mod.eval_tf())


def run_train(env_extra, input_dir, out_dir):
    env = dict(os.environ, SMOKE="1", EPOCHS="1", RETRAIN_EPOCHS="1", RETRAIN_SAMPLE="20", BATCH_PER_GPU="8",
               WORKERS_PER_GPU="0", INPUT_DIR=str(input_dir), OUT_DIR=str(out_dir), **env_extra)
    p = subprocess.run([sys.executable, str(ROOT / "kaggle" / "train.py")], env=env,
                       capture_output=True, text=True, timeout=900)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    return p.stdout, json.loads((Path(out_dir) / "metrics.json").read_text())


@pytest.mark.slow
def test_first_run_then_retrain_end_to_end(tmp_path):
    inp = tmp_path / "input"; food, classes = make_fake_food(inp / "food-101-ds")
    log1, m1 = run_train({}, inp, tmp_path / "out1")
    assert "MODE = FIRST RUN" in log1 and "GPU COUNT" in log1
    assert m1["trained_on_batch"] == "none" and m1["student_id"] == "FA23-BCS-138"
    assert 0 <= m1["accuracy"] <= 1 and m1["model_version"] == "build-0"
    # second run: checkpoint dataset + batch dataset attached
    ck = inp / "checkpoint"; ck.mkdir()
    for f in ("model.pt", "metrics.json"):
        (ck / f).write_bytes((tmp_path / "out1" / f).read_bytes())
    bd = inp / "batches"; bd.mkdir()
    tr, te, res = split_mod.split(955086399, food, 0.7, 0.2)
    with open(bd / "batch_01.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["image_id", "label"])
        for i in res: w.writerow([i, i.split("/")[0]])
    log2, m2 = run_train({}, inp, tmp_path / "out2")
    assert "MODE = RETRAIN" in log2
    assert m2["trained_on_batch"] == "batch_01" and m2["mode"] == "retrain"
    assert m2["gpus"] == m1["gpus"] and m2["train_minutes"] == m1["train_minutes"]   # preserved
    assert m2["previous_accuracy"] == m1["accuracy"]
    assert m2["first_run_kaggle_minutes"] == m1["first_run_kaggle_minutes"]
