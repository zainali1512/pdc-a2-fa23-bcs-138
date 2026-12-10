# pdc-a2-fa23-bcs-138: Food-101 multi-GPU training, containerized serving, Jenkins retraining

**Student:** Zain Ali (FA23-BCS-138) · **Course:** CSC334 Parallel and Distributed Computing · **Assignment 2**

| Item | Value |
|---|---|
| Dataset | Kaggle `dansbecker/food-101`. The images stay on Kaggle; this repo only holds image IDs |
| Split | `python split.py config/FA23-BCS-138.json <food-101 dir> .` → train 70,700 / test 20,200 (10% reserved, never used) |
| Model | ImageNet-pretrained ResNet-50, PyTorch **DistributedDataParallel on Kaggle GPU T4 x2**, AMP fp16 |
| Docker Hub | `<dockerhub-user>/fa23-bcs-138-food101`, tags `latest` and `build-N` |
| App | FastAPI on port 8000 in the container, published on port 80 of the VM |

## Repository layout
```
config/FA23-BCS-138.json      personal config (seed 955086399), unchanged
split.py                      instructor's split script, unchanged
data/                         data batches (batch_XX.csv with columns image_id,label)
kaggle/train.py               Kaggle training script: first run + retrain, 2-GPU DDP
kaggle/kernel-metadata.json   GPU, internet, datasets: food-101 + batches + checkpoint
kaggle/requirements.txt
app/app.py, app/model.py      FastAPI service (model.pt + metrics.json are copied in before docker build)
app/requirements.txt
Dockerfile, .dockerignore
scripts/jenkins-build.sh      Jenkins "Execute shell" build step (the whole retraining pipeline)
scripts/deploy.sh             one-time Part-I deploy after the first Kaggle run
scripts/validate.sh           checks the deployed /accuracy, /predict and Docker Hub tags
scripts/grader_check.py       re-creates the grader: 200 test images against /predict
scripts/vm_setup.sh           one-time EC2 setup (Docker, Jenkins, Kaggle CLI, swap)
scripts/create_kaggle_datasets.sh   one-time: private batches + checkpoint datasets
scripts/make_batch.py         makes a test batch from your own train.txt
tests/                        pytest: API contract, split/leakage, train.py, Jenkins gate paths
SETUP.md                      step-by-step instructions for everything that needs your accounts
```

## Endpoints
```
GET  /accuracy -> {"accuracy": 0.81, "model_version": "build-0", "trained_on_batch": "none",
                   "gpus": 2, "train_minutes": 52.3, "student_id": "FA23-BCS-138"}
POST /predict  -> curl -F image=@pizza.jpg http://<vm-ip>/predict -> {"label": "pizza", "confidence": 0.97}
```
`/predict` returns 400 for an empty or invalid image and 422 if the `image` field is missing.

## How it works
1. **First run (Part-I):** `kaggle kernels push -p kaggle/ --accelerator NvidiaTeslaT4`. `train.py` finds no
   `model.pt` in the checkpoint dataset. It rebuilds the personal split from Food-101's `meta/`, times one epoch on
   1 GPU, trains 16 epochs on 2 GPUs (DDP), evaluates top-1 on `test.txt`, and writes `model.pt` + `metrics.json`.
2. **Serving:** `scripts/deploy.sh` uploads the model to the checkpoint dataset, builds the image with the model
   and metrics baked in, pushes `:latest` and `:build-0`, and runs it on the VM.
3. **Retraining (Part-II):** pushing `data/batch_XX.csv` fires the GitHub webhook, and Jenkins runs
   `scripts/jenkins-build.sh`:
   1. Upload the batch as a new Kaggle dataset version and wait until it is ready.
   2. Push the kernel (5 epochs on the batch rows + 30,000 train.txt images, starting from the checkpoint).
   3. Poll the run (40-minute timeout).
   4. Download `model.pt` + `metrics.json`.
   5. Gate the result against the live `/accuracy`. If the new accuracy is strictly higher: update the checkpoint dataset, push `:latest` + `:build-N`, replace the container and print `model deployed`. Otherwise print `model rejected`.

## Tests
```
pip install -r requirements.txt
python -m pytest -v tests        # 20 tests, about 1 minute on CPU
```
