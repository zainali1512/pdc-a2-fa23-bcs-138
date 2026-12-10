"""Food-101 trainer for PDC Assignment 2 (FA23-BCS-138).

Runs on a Kaggle GPU T4 x2 kernel (pushed with `kaggle kernels push -p kaggle/`).

Two cases, decided automatically:
  * FIRST RUN  - no model.pt in the checkpoint dataset:
        ImageNet-pretrained ResNet-50, fine-tuned on ALL of train.txt for EPOCHS epochs
        on 2 GPUs with DistributedDataParallel (DDP). Also times one epoch on 1 GPU
        so the report can show the 1-GPU vs 2-GPU speedup.
  * RETRAIN    - checkpoint dataset already has model.pt:
        load it and train 5 more epochs on (new batch rows + 30,000 random train.txt images).

Always evaluates top-1 accuracy on test.txt (never trained on) and writes
/kaggle/working/model.pt and /kaggle/working/metrics.json.
"""
import os, sys, json, time, math, random, subprocess, csv, datetime
from pathlib import Path

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from PIL import Image
import torchvision
from torchvision import transforms

# ----------------------------------------------------------------------------- config
STUDENT_ID = "FA23-BCS-138"
SEED = 955086399
TRAIN_FRAC, TEST_FRAC = 0.70, 0.20

INPUT_DIR = Path(os.environ.get("INPUT_DIR", "/kaggle/input"))
OUT_DIR = Path(os.environ.get("OUT_DIR", "/kaggle/working"))
FIRST_EPOCHS = int(os.environ.get("EPOCHS", "16"))      # 15-20 required
RETRAIN_EPOCHS = int(os.environ.get("RETRAIN_EPOCHS", "5"))
RETRAIN_SAMPLE = int(os.environ.get("RETRAIN_SAMPLE", "30000"))
BATCH_PER_GPU = int(os.environ.get("BATCH_PER_GPU", "64"))
WORKERS_PER_GPU = int(os.environ.get("WORKERS_PER_GPU", "2"))
SMOKE = os.environ.get("SMOKE") == "1"                   # tiny local test, no pretrained download
RUN_BENCH = os.environ.get("RUN_BENCH", "1") == "1"      # 1-GPU epoch timing on first run
FIRST_LR, RETRAIN_LR = 0.02, 0.002
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


# ----------------------------------------------------------------------------- split (copy of split.py)
def split(seed, food_dir, tr=0.70, te=0.20):
    meta = Path(food_dir) / "meta"
    classes = [l.strip() for l in open(meta / "classes.txt") if l.strip()]
    per = {c: [] for c in classes}
    for name in ("train.txt", "test.txt"):
        for l in open(meta / name):
            if l.strip(): per[l.strip().split("/")[0]].append(l.strip())
    train, test, reserved = [], [], []
    for ci, c in enumerate(sorted(classes)):
        ids = sorted(per[c])
        random.Random(seed * 1000 + ci).shuffle(ids)
        a, b = round(len(ids) * tr), round(len(ids) * (tr + te))
        train += ids[:a]; test += ids[a:b]; reserved += ids[b:]
    return train, test, reserved


# ----------------------------------------------------------------------------- locate inputs
def walk(root, max_depth=6):
    """os.walk that never descends into the 101k-file images/ folders."""
    root = Path(root)
    for dirpath, dirnames, filenames in os.walk(root):
        depth = len(Path(dirpath).relative_to(root).parts)
        dirnames[:] = [d for d in dirnames
                       if d not in ("images", "__MACOSX") and depth < max_depth]   # skip macOS junk copy
        yield Path(dirpath), dirnames, filenames


def find_food_root():
    if os.environ.get("FOOD_ROOT"):
        return Path(os.environ["FOOD_ROOT"])
    for d, _, files in walk(INPUT_DIR):
        if d.name == "meta" and "classes.txt" in files and (d.parent / "images").is_dir():
            return d.parent
    raise SystemExit("Food-101 (meta/ + images/) not found under " + str(INPUT_DIR))


def find_checkpoint(food_root):
    for d, _, files in walk(INPUT_DIR):
        if "model.pt" in files and food_root not in d.parents:
            return d / "model.pt", (d / "metrics.json" if "metrics.json" in files else None)
    return None, None


def find_batch(food_root):
    """Newest *.csv with columns image_id,label in any attached dataset."""
    found = []
    for d, _, files in walk(INPUT_DIR):
        if food_root in d.parents or d == food_root:
            continue
        for f in files:
            if f.lower().endswith(".csv"):
                p = d / f
                with open(p, newline="") as fh:
                    head = next(csv.reader(fh), [])
                if [h.strip().lower() for h in head[:2]] == ["image_id", "label"]:
                    found.append(p)
    return sorted(found, key=lambda p: p.name)[-1] if found else None


def gpu_count():
    # count GPUs WITHOUT initialising CUDA in the parent (we fork the DDP workers)
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout
        return sum(1 for l in out.splitlines() if l.startswith("GPU "))
    except FileNotFoundError:
        return 0


# ----------------------------------------------------------------------------- data
class FoodDS(Dataset):
    def __init__(self, img_dir, items, tf, draft=False):
        self.img_dir, self.items, self.tf, self.draft = Path(img_dir), items, tf, draft

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        image_id, y = self.items[i]
        img = Image.open(self.img_dir / f"{image_id}.jpg")
        if self.draft:                      # fast JPEG DCT down-scaling, train only
            img.draft("RGB", (256, 256))   # 512px JPEGs decode at 1/2 scale (~3x faster)
        return self.tf(img.convert("RGB")), y


def train_tf():
    return transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.35, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def eval_tf():   # identical preprocessing is used by app/main.py
    return transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def build_model(num_classes, pretrained):
    if pretrained:
        m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
    else:
        m = torchvision.models.resnet50(weights=None)
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


# ----------------------------------------------------------------------------- one DDP worker
def worker(rank, world, job):
    """Trains job['epochs'] epochs on `world` GPUs. rank 0 writes result json."""
    distributed = world > 1
    if distributed:
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ["MASTER_PORT"] = str(job["port"])
        # Kaggle's two T4s sit on PCIe without NVLink; P2P transport can hang in VMs,
        # NCCL falls back to shared-memory transport which is reliable there.
        os.environ.setdefault("NCCL_P2P_DISABLE", "1")
        dist.init_process_group("nccl", rank=rank, world_size=world,
                                timeout=datetime.timedelta(minutes=15))
    use_cuda = torch.cuda.is_available()
    dev = torch.device(f"cuda:{rank}" if use_cuda else "cpu")
    if use_cuda:
        torch.cuda.set_device(dev)
        torch.backends.cudnn.benchmark = True
    if rank == 0:
        log(f"[{job['tag']}] world_size={world}  torch.cuda.device_count()={torch.cuda.device_count()}")

    torch.manual_seed(job["seed"])
    model = build_model(len(job["classes"]), job["pretrained"])
    if job.get("init_state"):
        model.load_state_dict(torch.load(job["init_state"], map_location="cpu", weights_only=False)["state_dict"])
    model = model.to(dev).to(memory_format=torch.channels_last)
    if distributed:
        model = nn.parallel.DistributedDataParallel(model, device_ids=[rank])

    ds = FoodDS(job["img_dir"], job["train_items"], train_tf(), draft=True)
    sampler = DistributedSampler(ds, world, rank, shuffle=True, seed=job["seed"]) if distributed else None
    dl = DataLoader(ds, batch_size=BATCH_PER_GPU, sampler=sampler, shuffle=sampler is None,
                    num_workers=job["workers"], pin_memory=use_cuda, drop_last=True,
                    persistent_workers=job["workers"] > 0)

    epochs = job["epochs"]
    steps = max(1, epochs * len(dl))
    warm = min(len(dl), steps // 10) if job["warmup"] else 0
    lr = job["lr"] * world                            # linear scaling with global batch
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, nesterov=True, weight_decay=1e-4)
    def lr_factor(step):                              # linear warm-up, then cosine decay to 1%
        if step < warm:
            return 0.1 + 0.9 * step / warm
        p = (step - warm) / max(1, steps - warm)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)

    epoch_times = []
    t_start = time.time()
    for ep in range(epochs):
        if sampler: sampler.set_epoch(ep)
        model.train()
        t0, seen, loss_sum = time.time(), 0, 0.0
        for x, y in dl:
            x = x.to(dev, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            seen += x.size(0); loss_sum += loss.item() * x.size(0)
        if use_cuda: torch.cuda.synchronize()
        if distributed: dist.barrier()
        dt = time.time() - t0
        epoch_times.append(dt)
        if rank == 0:
            log(f"[{job['tag']}] epoch {ep + 1}/{epochs}  loss={loss_sum / max(seen, 1):.4f}  "
                f"time={dt:.1f}s  img/s={seen * world / dt:.0f}")

    train_secs = time.time() - t_start
    if distributed:
        dist.barrier()
    if rank == 0 and job.get("save_to"):
        net = model.module if distributed else model
        torch.save({"state_dict": {k: v.cpu() for k, v in net.state_dict().items()},
                    "classes": job["classes"], "arch": "resnet50"}, job["save_to"])
    if rank == 0:
        Path(job["result"]).write_text(json.dumps({"epoch_times": epoch_times, "train_secs": train_secs}))
    if distributed:
        dist.destroy_process_group()


def run(world, job):
    if world <= 1:
        worker(0, 1, job)
    else:
        # fork works both in Kaggle "script" and "notebook" kernels (no pickling of __main__)
        torch.multiprocessing.start_processes(worker, args=(world, job), nprocs=world,
                                              join=True, start_method="fork")
    return json.loads(Path(job["result"]).read_text())


# ----------------------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate(ckpt_path, img_dir, items, workers):
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_model(len(ck["classes"]), False)
    model.load_state_dict(ck["state_dict"])
    model = model.to(dev).to(memory_format=torch.channels_last).eval()
    dl = DataLoader(FoodDS(img_dir, items, eval_tf()), batch_size=128, num_workers=workers,
                    pin_memory=dev.type == "cuda")
    correct = total = 0
    for x, y in dl:
        x = x.to(dev, non_blocking=True).to(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
            pred = model(x).argmax(1).cpu()
        correct += (pred == y).sum().item(); total += y.numel()
    return correct / max(total, 1)


# ----------------------------------------------------------------------------- main
def main():
    t_all = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout if gpu_count() else "no nvidia-smi")
    ngpu = gpu_count()
    log(f"GPU COUNT = {ngpu}   (Kaggle accelerator should be GPU T4 x2)")

    food = find_food_root()
    img_dir = food / "images"
    log("Food-101 root:", food)
    classes = sorted(l.strip() for l in open(food / "meta" / "classes.txt") if l.strip())
    cidx = {c: i for i, c in enumerate(classes)}
    train_ids, test_ids, _ = split(SEED, food, TRAIN_FRAC, TEST_FRAC)
    log(f"split: train={len(train_ids)} test={len(test_ids)} (reserved 10% never used)")
    to_items = lambda ids: [(i, cidx[i.split('/')[0]]) for i in ids]

    ckpt, prev_metrics_path = find_checkpoint(food)
    world = max(ngpu, 1)
    workers = 0 if SMOKE and os.name == "nt" else WORKERS_PER_GPU
    port = 29500 + random.randint(0, 400)
    model_out = OUT_DIR / "model.pt"

    if ckpt is None:
        # ------------------------------------------------------------- FIRST RUN (Part-I)
        log("MODE = FIRST RUN (no model.pt in checkpoint dataset) -> ImageNet-pretrained ResNet-50")
        pretrained = not SMOKE
        if pretrained:   # download weights once in the parent (CPU only, no CUDA init)
            torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
        base = dict(classes=classes, img_dir=str(img_dir), train_items=to_items(train_ids),
                    pretrained=pretrained, seed=SEED % 2**31, workers=workers, warmup=True,
                    lr=FIRST_LR, port=port)
        bench = {}
        if RUN_BENCH and ngpu >= 2:
            log("Speedup benchmark: 1 epoch on 1 GPU ...")
            r1 = run(1, dict(base, tag="bench-1gpu", epochs=1, result=str(OUT_DIR / "_bench1.json")))
            bench["epoch_time_1gpu_s"] = round(r1["epoch_times"][0], 1)
        log(f"Main training: {FIRST_EPOCHS} epochs on {world} GPU(s)" + (" with DDP" if world > 1 else "") + " ...")
        t0 = time.time()
        r = run(world, dict(base, tag="train", epochs=FIRST_EPOCHS, port=port + 1,
                            save_to=str(model_out), result=str(OUT_DIR / "_train.json")))
        acc = evaluate(model_out, img_dir, to_items(test_ids), workers * 2)
        train_minutes = round((time.time() - t0) / 60, 1)
        bench[f"epoch_time_{world}gpu_s"] = round(r["epoch_times"][0], 1)
        if "epoch_time_1gpu_s" in bench and "epoch_time_2gpu_s" in bench:
            bench["speedup"] = round(bench["epoch_time_1gpu_s"] / bench["epoch_time_2gpu_s"], 2)
        metrics = {"accuracy": round(acc, 4), "model_version": "build-0", "trained_on_batch": "none",
                   "gpus": ngpu, "train_minutes": train_minutes, "student_id": STUDENT_ID,
                   "mode": "first_run", "epochs": FIRST_EPOCHS, "arch": "resnet50",
                   "epoch_times_s": [round(t, 1) for t in r["epoch_times"]], **bench}
    else:
        # ------------------------------------------------------------- RETRAIN (Part-II)
        batch = find_batch(food)
        if batch is None:
            raise SystemExit("checkpoint found but no batch csv (image_id,label) attached")
        batch_name = batch.stem
        log(f"MODE = RETRAIN  checkpoint={ckpt}  batch={batch}")
        prev = json.loads(Path(prev_metrics_path).read_text()) if prev_metrics_path else {}
        rows = []
        with open(batch, newline="") as fh:
            for row in csv.DictReader(fh):
                iid, lab = row["image_id"].strip(), row["label"].strip()   # class from label column
                if lab in cidx and (img_dir / f"{iid}.jpg").exists():
                    rows.append((iid, cidx[lab]))
        rng = random.Random(SEED + len(rows) + int(time.time()))
        extra = rng.sample(train_ids, min(RETRAIN_SAMPLE, len(train_ids)))
        items = rows + to_items(extra)
        log(f"retrain set: batch rows={len(rows)} + train.txt sample={len(extra)} = {len(items)}")
        t0 = time.time()
        r = run(world, dict(classes=classes, img_dir=str(img_dir), train_items=items, pretrained=False,
                            init_state=str(ckpt), seed=rng.randint(0, 2**31 - 1), workers=workers,
                            warmup=False, lr=RETRAIN_LR, port=port, tag="retrain",
                            epochs=RETRAIN_EPOCHS, save_to=str(model_out),
                            result=str(OUT_DIR / "_train.json")))
        acc = evaluate(model_out, img_dir, to_items(test_ids), workers * 2)
        metrics = dict(prev)   # keeps gpus / train_minutes / bench numbers of the FIRST run
        metrics.update({"accuracy": round(acc, 4), "trained_on_batch": batch_name,
                        "student_id": STUDENT_ID, "mode": "retrain",
                        "previous_accuracy": prev.get("accuracy"),
                        "retrain_minutes": round((time.time() - t0) / 60, 1),
                        "retrain_epochs": RETRAIN_EPOCHS, "retrain_rows": len(items)})
        metrics.setdefault("gpus", ngpu)
        metrics.setdefault("model_version", "build-0")

    metrics["kaggle_run_minutes"] = round((time.time() - t_all) / 60, 1)     # this run
    if metrics["mode"] == "first_run":                                       # kept forever
        metrics["first_run_kaggle_minutes"] = metrics["kaggle_run_minutes"]
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    for f in OUT_DIR.glob("_*.json"):
        f.unlink()
    log("metrics.json:\n" + json.dumps(metrics, indent=2))
    log(f"TEST TOP-1 ACCURACY = {metrics['accuracy']:.4f}")


if __name__ == "__main__":
    main()
