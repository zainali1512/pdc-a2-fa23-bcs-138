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
import os, sys, json, time, faulthandler, math, random, subprocess, csv, datetime, queue, threading, tempfile, shutil
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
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
EPOCHS_FIXED = "EPOCHS" in os.environ                   # else chosen from the 1-GPU timing (below)
TARGET_TRAIN_MIN = float(os.environ.get("TARGET_TRAIN_MIN", "45"))   # assignment: 30-90 min
RETRAIN_EPOCHS = int(os.environ.get("RETRAIN_EPOCHS", "5"))
RETRAIN_SAMPLE = int(os.environ.get("RETRAIN_SAMPLE", "30000"))
BATCH_PER_GPU = int(os.environ.get("BATCH_PER_GPU", "64"))
CACHE_DIR = Path(os.environ.get("CACHE_DIR", Path(tempfile.gettempdir()) / "fa23_food_cache"))
SMOKE = os.environ.get("SMOKE") == "1"                   # tiny local test, no pretrained download
RUN_BENCH = os.environ.get("RUN_BENCH", "1") == "1"      # 1-GPU epoch timing on first run
FIRST_LR, RETRAIN_LR = 0.02, 0.002
PHASE_LIMIT_S = int(os.environ.get("PHASE_LIMIT_S", str(150 * 60)))   # watchdog per GPU phase
STALL_DUMP_S = int(os.environ.get("STALL_DUMP_S", str(20 * 60)))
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
    # count GPUs WITHOUT initialising CUDA in the parent process
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout
        return sum(1 for l in out.splitlines() if l.startswith("GPU "))
    except FileNotFoundError:
        return 0


# ----------------------------------------------------------------------------- data: decoded uint8 cache
# Kaggle's T4 x2 VM has only 4 vCPUs: decoding + augmenting JPEGs on the CPU every epoch
# capped training at ~57 img/s (21 min/epoch on 1 GPU, a 2nd GPU would not help).
# So every image is decoded ONCE into a uint8 memmap; crop/flip/jitter then run on the GPU.
TRAIN_STORE, CROP = 240, 224          # train: 240x240 store -> random 224 crop on GPU
_EVAL_PIL = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224)])   # = eval_tf / app


def eval_tf():   # identical preprocessing is used by app/model.py
    return transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def _decode(path, kind):
    img = Image.open(path)
    if kind == "eval":                        # exactly the app's PIL steps (no draft)
        return np.asarray(_EVAL_PIL(img.convert("RGB")))
    img.draft("RGB", (TRAIN_STORE, TRAIN_STORE))
    img = img.convert("RGB")
    w, h = img.size
    sc = TRAIN_STORE / min(w, h)
    img = img.resize((max(TRAIN_STORE, round(w * sc)), max(TRAIN_STORE, round(h * sc))), Image.BILINEAR)
    w, h = img.size
    l, t = (w - TRAIN_STORE) // 2, (h - TRAIN_STORE) // 2
    return np.asarray(img.crop((l, t, l + TRAIN_STORE, t + TRAIN_STORE)))


def _fill(a):
    path, shape, kind, img_dir, ids, start = a
    mm = np.memmap(path, np.uint8, "r+", shape=shape)
    for k, iid in enumerate(ids):
        mm[start + k] = _decode(Path(img_dir) / f"{iid}.jpg", kind)
    mm.flush()
    del mm
    return len(ids)


def build_cache(name, kind, img_dir, items):
    """Decode `items` [(image_id, label)] once into CACHE_DIR/name.u8 (N,H,W,3 uint8)."""
    size = TRAIN_STORE if kind == "train" else CROP
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path, shape = CACHE_DIR / f"{name}.u8", (len(items), size, size, 3)
    np.memmap(path, np.uint8, "w+", shape=shape).flush()
    ids = [i for i, _ in items]
    n = os.cpu_count() or 1
    chunk = max(1, math.ceil(len(ids) / (n * 8)))
    jobs = [(str(path), shape, kind, str(img_dir), ids[s:s + chunk], s) for s in range(0, len(ids), chunk)]
    t = time.time()
    if os.name == "nt" or n == 1:
        for j in jobs: _fill(j)
    else:                                          # parent has no CUDA context -> fork is safe
        with get_context("fork").Pool(n) as pool:
            for _ in pool.imap_unordered(_fill, jobs): pass
    log(f"cache {name}: {shape[0]} images {size}x{size} decoded in {time.time() - t:.0f}s on {n} CPUs")
    labels_path = CACHE_DIR / f"{name}.labels.npy"
    np.save(labels_path, np.array([y for _, y in items], np.int64))
    return {"path": str(path), "shape": list(shape), "labels": str(labels_path)}


def _batches(cache, order, bs, drop_last):
    """Background thread gathers uint8 batches from the memmap while the GPU trains."""
    mm = np.memmap(cache["path"], np.uint8, "r", shape=tuple(cache["shape"]))
    labels = np.load(cache["labels"])
    q = queue.Queue(maxsize=6)
    def produce():
        stop = len(order) - bs + 1 if drop_last else len(order)
        for s in range(0, max(stop, 0), bs):
            idx = np.sort(order[s:s + bs])            # sorted -> sequential reads; labels follow idx
            x = torch.from_numpy(np.ascontiguousarray(mm[idx]))
            q.put((x, torch.from_numpy(labels[idx])))
        q.put(None)
    threading.Thread(target=produce, daemon=True).start()
    while (b := q.get()) is not None:
        yield b


def _to_input(x, dev, train, mean, std):
    """uint8 NHWC on host -> normalised fp tensor NCHW (channels_last) on GPU, augmenting if train."""
    x = x.to(dev).permute(0, 3, 1, 2).float().div_(255)
    if train:
        n, size = x.size(0), x.size(-1)
        off = torch.randint(0, size - CROP + 1, (n, 2)).tolist()
        x = torch.stack([x[i, :, oy:oy + CROP, ox:ox + CROP] for i, (oy, ox) in enumerate(off)])
        flip = torch.rand(n, 1, 1, 1, device=dev) < 0.5
        x = torch.where(flip, x.flip(3), x)
        bright = 1 + (torch.rand(n, 1, 1, 1, device=dev) - 0.5) * 0.4
        contr = 1 + (torch.rand(n, 1, 1, 1, device=dev) - 0.5) * 0.4
        m = x.mean(dim=(1, 2, 3), keepdim=True)
        x = ((x - m) * contr + m * bright).clamp_(0, 1)
    return ((x - mean) / std).contiguous(memory_format=torch.channels_last)


def build_model(num_classes, pretrained):
    if pretrained:
        m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
    else:
        m = torchvision.models.resnet50(weights=None)
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


def _device(rank):
    use_cuda = torch.cuda.is_available()
    dev = torch.device(f"cuda:{rank}" if use_cuda else "cpu")
    if use_cuda:
        torch.cuda.set_device(dev)
        torch.backends.cudnn.benchmark = True
    mean = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=dev).view(1, 3, 1, 1)
    return use_cuda, dev, mean, std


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
        dist.init_process_group(os.environ.get("DDP_BACKEND", "nccl"), init_method=f"tcp://127.0.0.1:{job['port']}", rank=rank, world_size=world,
                                timeout=datetime.timedelta(minutes=15))
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // world))
    faulthandler.dump_traceback_later(STALL_DUMP_S, repeat=True)     # stack dump if a phase stalls
    use_cuda, dev, mean, std = _device(rank)
    if rank == 0:
        log(f"[{job['tag']}] world_size={world}  torch.cuda.device_count()={torch.cuda.device_count()}")

    torch.manual_seed(job["seed"] + rank)
    model = build_model(len(job["classes"]), job["pretrained"])
    if job.get("init_state"):
        model.load_state_dict(torch.load(job["init_state"], map_location="cpu", weights_only=False)["state_dict"])
    model = model.to(dev).to(memory_format=torch.channels_last)
    if distributed:
        model = nn.parallel.DistributedDataParallel(model, device_ids=[rank] if use_cuda else None)

    cache, bs = job["cache"], BATCH_PER_GPU
    n_all = cache["shape"][0]
    per_rank = n_all // world                          # every rank gets the same number of steps
    steps_per_epoch = max(1, per_rank // bs)
    epochs = job["epochs"]
    steps = epochs * steps_per_epoch
    warm = min(steps_per_epoch, steps // 10) if job["warmup"] else 0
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
        perm = np.random.default_rng(job["seed"] + ep).permutation(n_all)   # same on all ranks
        mine = perm[rank * per_rank:(rank + 1) * per_rank]                 # disjoint shard
        model.train()
        t0, seen, loss_sum = time.time(), 0, 0.0
        for xb, yb in _batches(cache, mine, bs, drop_last=True):
            x = _to_input(xb, dev, True, mean, std)
            y = yb.to(dev)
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
    faulthandler.cancel_dump_traceback_later()


@torch.no_grad()
def eval_worker(rank, world, job):
    """Top-1 accuracy of job['ckpt'] on the test cache (1 GPU)."""
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    use_cuda, dev, mean, std = _device(rank)
    ck = torch.load(job["ckpt"], map_location="cpu", weights_only=False)
    model = build_model(len(ck["classes"]), False)
    model.load_state_dict(ck["state_dict"])
    model = model.to(dev).to(memory_format=torch.channels_last).eval()
    cache = job["cache"]
    correct = total = 0
    for xb, yb in _batches(cache, np.arange(cache["shape"][0]), 128, drop_last=False):
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
            pred = model(_to_input(xb, dev, False, mean, std)).argmax(1).cpu()
        correct += (pred == yb).sum().item(); total += yb.numel()
    Path(job["result"]).write_text(json.dumps({"accuracy": correct / max(total, 1), "n": total}))


PHASES = {"train": worker, "eval": eval_worker}
SCRIPT = os.path.abspath(globals().get("__file__") or "/kaggle/src/script.py")


def run(world, job, phase="train"):
    """Every GPU phase runs in FRESH python processes (one per rank, like torchrun), never fork:
    forked children inherit the parent's threads/CUDA state and can deadlock (run v2 hung 9 h)."""
    if os.name == "nt":                                # local Windows smoke test: in-process
        assert world == 1
        PHASES[phase](0, 1, job)
        return json.loads(Path(job["result"]).read_text())
    tag = job.get("tag", phase)
    job_file = OUT_DIR / f"_job_{tag}.json"
    job_file.write_text(json.dumps(job))
    Path(job["result"]).unlink(missing_ok=True)
    procs = [subprocess.Popen([sys.executable, SCRIPT, "--phase", phase, "--job", str(job_file),
                               "--rank", str(r), "--world", str(world)]) for r in range(world)]
    limit = job.get("time_limit_s", PHASE_LIMIT_S)
    deadline = time.time() + limit
    while any(p.poll() is None for p in procs):
        bad = [p.returncode for p in procs if p.poll() not in (None, 0)]
        if bad or time.time() > deadline:
            for p in procs:
                if p.poll() is None: p.terminate()
            for p in procs:
                try: p.wait(30)
                except subprocess.TimeoutExpired: p.kill()
            raise SystemExit(f"phase '{tag}' " + (f"failed (exit {bad})" if bad else f"exceeded {limit / 60:.0f} min") + " - aborted")
        time.sleep(5)
    if any(p.returncode != 0 for p in procs):
        raise SystemExit(f"phase '{tag}' failed: exit codes {[p.returncode for p in procs]}")
    return json.loads(Path(job["result"]).read_text())


def evaluate(ckpt_path, test_cache):
    return run(1, dict(ckpt=str(ckpt_path), cache=test_cache, tag="eval", time_limit_s=30 * 60,
                       result=str(OUT_DIR / "_eval.json")), phase="eval")["accuracy"]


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
    world = int(os.environ.get("FORCE_WORLD", max(ngpu, 1)))   # FORCE_WORLD: CPU test of the DDP path only
    port = 29500 + random.randint(0, 400)
    model_out = OUT_DIR / "model.pt"

    if ckpt is None:
        # ------------------------------------------------------------- FIRST RUN (Part-I)
        log("MODE = FIRST RUN (no model.pt in checkpoint dataset) -> ImageNet-pretrained ResNet-50")
        pretrained = not SMOKE
        if pretrained:   # download the weights FILE only: building a model here would start an
            # needless CPU thread pool in the parent (GPU phases run in fresh processes anyway)
            torchvision.models.ResNet50_Weights.IMAGENET1K_V2.get_state_dict(progress=False)
        t_prep = time.time()
        train_cache = build_cache("train", "train", img_dir, to_items(train_ids))
        test_cache = build_cache("test", "eval", img_dir, to_items(test_ids))
        prep_minutes = round((time.time() - t_prep) / 60, 1)
        base = dict(classes=classes, cache=train_cache,
                    pretrained=pretrained, seed=SEED % 2**31, warmup=True,
                    lr=FIRST_LR, port=port)
        bench = {}
        if RUN_BENCH and world >= 2:
            log("Speedup benchmark: 1 epoch on 1 GPU ...")
            r1 = run(1, dict(base, tag="bench-1gpu", epochs=1, time_limit_s=25 * 60,
                              result=str(OUT_DIR / "_bench1.json")))
            bench["epoch_time_1gpu_s"] = round(r1["epoch_times"][0], 1)
        epochs = FIRST_EPOCHS
        if not EPOCHS_FIXED and "epoch_time_1gpu_s" in bench:
            est = bench["epoch_time_1gpu_s"] / (0.9 * world)          # expected DDP epoch time
            epochs = int(min(20, max(15, round(TARGET_TRAIN_MIN * 60 / est))))
            log(f"1-GPU epoch {bench['epoch_time_1gpu_s']}s -> est. {est:.0f}s/epoch on {world} GPUs "
                f"-> {epochs} epochs (15-20 allowed, target ~{TARGET_TRAIN_MIN:.0f} min)")
        log(f"Main training: {epochs} epochs on {world} GPU(s)" + (" with DDP" if world > 1 else "") + " ...")
        t0 = time.time()
        r = run(world, dict(base, tag="train", epochs=epochs, port=port + 1,
                            save_to=str(model_out), result=str(OUT_DIR / "_train.json")))
        acc = evaluate(model_out, test_cache)
        train_minutes = round((time.time() - t0) / 60, 1)
        bench[f"epoch_time_{world}gpu_s"] = round(r["epoch_times"][0], 1)
        if "epoch_time_1gpu_s" in bench and "epoch_time_2gpu_s" in bench:
            bench["speedup"] = round(bench["epoch_time_1gpu_s"] / bench["epoch_time_2gpu_s"], 2)
        metrics = {"accuracy": round(acc, 4), "model_version": "build-0", "trained_on_batch": "none",
                   "gpus": ngpu, "train_minutes": train_minutes, "student_id": STUDENT_ID,
                   "mode": "first_run", "epochs": epochs, "arch": "resnet50",
                   "epoch_times_s": [round(t, 1) for t in r["epoch_times"]],
                   "decode_cache_minutes": prep_minutes, **bench}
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
        rt_cache = build_cache("retrain", "train", img_dir, items)
        test_cache = build_cache("test", "eval", img_dir, to_items(test_ids))
        r = run(world, dict(classes=classes, cache=rt_cache, pretrained=False,
                            init_state=str(ckpt), seed=rng.randint(0, 2**31 - 1),
                            warmup=False, lr=RETRAIN_LR, port=port, tag="retrain",
                            epochs=RETRAIN_EPOCHS, save_to=str(model_out),
                            result=str(OUT_DIR / "_train.json")))
        acc = evaluate(model_out, test_cache)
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
    shutil.rmtree(CACHE_DIR, ignore_errors=True)


if __name__ == "__main__":
    if "--phase" in sys.argv:                          # child process launched by run()
        a = dict(zip(sys.argv[1::2], sys.argv[2::2]))
        PHASES[a["--phase"]](int(a["--rank"]), int(a["--world"]), json.loads(Path(a["--job"]).read_text()))
    else:
        main()
