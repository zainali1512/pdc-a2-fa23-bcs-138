import csv, json, os, random, time
from datetime import datetime, timezone
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, models, transforms

SEED = 955086399
PROFILE_ONLY = False
GPU_LIMIT = 0
random.seed(SEED); torch.manual_seed(SEED)
OUT = Path("/kaggle/working")
dataset_roots = [p for p in Path("/kaggle/input").glob("**/meta/classes.txt")]
if not dataset_roots: raise FileNotFoundError("Food-101 input must include meta/classes.txt")
ROOT = dataset_roots[0].parent.parent
def find_file(name):
    local = Path("/kaggle/working") / name
    if local.is_file(): return local
    matches = [p for p in Path("/kaggle/input").glob(f"**/{name}") if p.parent.name != "meta" and (p.parent / ("test.txt" if name == "train.txt" else "train.txt")).is_file()]
    return matches[0] if matches else None

TRAIN_LIST, TEST_LIST = find_file("train.txt"), find_file("test.txt")
if TRAIN_LIST is None or TEST_LIST is None:
    meta = ROOT / "meta"
    classes_meta = [line.strip() for line in (meta / "classes.txt").read_text().splitlines() if line.strip()]
    per_class = {name: [] for name in classes_meta}
    for filename in ("train.txt", "test.txt"):
        for line in (meta / filename).read_text().splitlines():
            if line.strip(): per_class[line.split("/")[0]].append(line.strip())
    generated_train, generated_test = [], []
    for class_index, class_name in enumerate(sorted(classes_meta)):
        image_ids = sorted(per_class[class_name])
        random.Random(SEED * 1000 + class_index).shuffle(image_ids)
        train_end, test_end = round(len(image_ids) * .70), round(len(image_ids) * .90)
        generated_train.extend(image_ids[:train_end])
        generated_test.extend(image_ids[train_end:test_end])
    TRAIN_LIST, TEST_LIST = OUT / "train.txt", OUT / "test.txt"
    TRAIN_LIST.write_text("\n".join(generated_train))
    TEST_LIST.write_text("\n".join(generated_test))

class IdDataset(Dataset):
    def __init__(self, rows, labels, training=False):
        self.rows, self.labels = rows, labels
        self.tf = transforms.Compose([transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip(), transforms.ToTensor(), transforms.Normalize([.485,.456,.406],[.229,.224,.225])]) if training else transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        image_id, label = self.rows[i]
        return self.tf(datasets.folder.default_loader(str(ROOT / "images" / (image_id + ".jpg")))), self.labels[label]

def read_ids(path): return [line.strip().split("/") for line in path.read_text().splitlines() if line.strip()]
train_ids, test_ids = read_ids(TRAIN_LIST), read_ids(TEST_LIST)
if len(train_ids) != 70700 or len(test_ids) != 20200: raise RuntimeError(f"Wrong split sizes: train={len(train_ids)} test={len(test_ids)}")
if set(map(tuple, train_ids)) & set(map(tuple, test_ids)): raise RuntimeError("Train and test IDs overlap")
classes = sorted({row[0] for row in train_ids} | {row[0] for row in test_ids})
label_index = {name:i for i,name in enumerate(classes)}
batch_files = list(Path("/kaggle/input").glob("**/batch_*.csv"))
batch_file = sorted(batch_files)[-1] if batch_files else None
checkpoint = next(Path("/kaggle/input").glob("**/model.pt"), None)
if batch_file and not checkpoint: raise RuntimeError("Batch retraining requires the checkpoint dataset model.pt")
if checkpoint:
    if batch_file is None: raise RuntimeError("Checkpoint found but no batch_*.csv input exists")
    model = models.resnet50(weights=None); model.fc = nn.Linear(model.fc.in_features, len(classes)); model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
else:
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2); model.fc = nn.Linear(model.fc.in_features, len(classes))
available_gpu_count = torch.cuda.device_count()
gpu_count = GPU_LIMIT or available_gpu_count
if gpu_count > available_gpu_count: raise RuntimeError("PDC_GPU_COUNT exceeds available GPUs")
print(f"GPU count: {gpu_count} (available: {available_gpu_count})")
if gpu_count < 1: raise RuntimeError("Kaggle GPU is required")
device = torch.device("cuda:0"); model.to(device)
if gpu_count >= 2: model = nn.DataParallel(model, device_ids=list(range(gpu_count)))
if checkpoint:
    batch_rows = []
    with batch_file.open() as f:
        for row in csv.DictReader(f):
            image_id, label = row["image_id"].strip(), row["label"].strip()
            if label not in label_index: raise ValueError(f"Unknown Food-101 class in batch: {label}")
            batch_rows.append((image_id, label))
    pool = [r for r in train_ids if r[0] in label_index]
    random.Random(SEED).shuffle(pool)
    training_rows = batch_rows + pool[:30000]
    epochs, batch_name = 5, batch_file.stem
else:
    training_rows, epochs, batch_name = train_ids, 15, "none"
if PROFILE_ONLY: epochs = 1
model_core = model.module if isinstance(model, nn.DataParallel) else model
optimizer = torch.optim.SGD(model.parameters(), lr=.01, momentum=.9, weight_decay=1e-4)
loss_fn = nn.CrossEntropyLoss()
train_loader = DataLoader(IdDataset(training_rows, label_index, True), batch_size=64, shuffle=True, num_workers=4, pin_memory=True)
test_loader = DataLoader(IdDataset(test_ids, label_index), batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
start = time.time()
for epoch in range(epochs):
    epoch_start = time.time()
    model.train()
    for x,y in train_loader:
        x,y=x.to(device, non_blocking=True),y.to(device, non_blocking=True); optimizer.zero_grad(set_to_none=True); loss_fn(model(x),y).backward(); optimizer.step()
    torch.cuda.synchronize()
    print(f"epoch {epoch+1}/{epochs} completed in {time.time()-epoch_start:.2f}s")
model.eval(); correct=total=0
with torch.inference_mode():
    for x,y in test_loader:
        logits=model(x.to(device, non_blocking=True)); correct += (logits.argmax(1).cpu()==y).sum().item(); total += y.numel()
accuracy=correct/total; elapsed=(time.time()-start)/60
torch.save(model_core.state_dict(), OUT/"model.pt")
(OUT/"classes.txt").write_text("\n".join(classes))
previous_metrics = next(Path("/kaggle/input").glob("**/metrics.json"), None)
if batch_name != "none" and previous_metrics:
    original = json.loads(previous_metrics.read_text())
    gpu_count, first_minutes = original["gpus"], original["train_minutes"]
else:
    first_minutes = round(elapsed, 2)
run_version = "build-" + datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
metrics = {"accuracy":accuracy,"model_version":run_version,"trained_on_batch":batch_name,"gpus":gpu_count,"train_minutes":first_minutes,"student_id":"FA23-BCS-138"}
if PROFILE_ONLY: metrics["model_version"] = "benchmark-only-do-not-deploy"
json.dump(metrics, open(OUT/"metrics.json","w"), indent=2)
