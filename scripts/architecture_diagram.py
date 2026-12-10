import sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
fig, ax = plt.subplots(figsize=(12, 6.2), dpi=200); ax.set_xlim(0, 12); ax.set_ylim(0, 6.2); ax.axis("off")
def box(x, y, w, h, title, body, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12", fc=fc, ec="#333", lw=1.2))
    ax.text(x + w/2, y + h - 0.22, title, ha="center", va="top", fontsize=10.5, weight="bold")
    ax.text(x + w/2, y + h - 0.55, body, ha="center", va="top", fontsize=8.2, linespacing=1.35)
def arrow(x1, y1, x2, y2, label="", dy=0.12, color="#333", ls="-"):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", lw=1.4, color=color, ls=ls))
    if label: ax.text((x1+x2)/2, (y1+y2)/2 + dy, label, ha="center", fontsize=7.8, color=color, style="italic")
box(0.2, 4.0, 2.3, 1.9, "GitHub repo", "pdc-a2-fa23-bcs-138\nsplit.py, kaggle/, app/,\nDockerfile, data/\nbatch_01.csv pushed\nby grader", "#e8eefc")
box(3.4, 3.6, 3.0, 2.3, "Jenkins (EC2 VM :8080)", "Freestyle job, GitHub hook trigger\nCredentials: Kaggle key,\nDocker Hub token\nbuild.sh: find batch -> upload ->\nkernels push -> poll -> output\n-> GATE (new acc > live acc?)", "#fdf0d8")
box(7.4, 3.6, 4.4, 2.3, "Kaggle (GPU T4 x2)", "train.py  -  PyTorch DDP, 2 processes\nGPU0 | GPU1 (NCCL all-reduce, AMP)\nfirst run: ResNet-50 ImageNet, 16 ep\nretrain: model.pt + batch + 30k imgs, 5 ep\ntop-1 on test.txt -> model.pt, metrics.json", "#e3f4e3")
box(7.6, 0.35, 4.0, 2.2, "Kaggle datasets", "dansbecker/food-101 (images)\n<user>/fa23-bcs-138-batches\n(batch csv versions)\n<user>/fa23-bcs-138-checkpoint\n(model.pt + metrics.json)", "#eef7ee")
box(3.6, 0.35, 2.7, 2.2, "Docker Hub (public)", "fa23-bcs-138-food101\n:latest\n:build-N\n(model + metrics.json\nbaked into image)", "#f3e6f7")
box(0.2, 0.35, 2.4, 2.2, "App (EC2 :80)", "FastAPI + uvicorn\nGET /accuracy\nPOST /predict\n--restart always\n-p 80:8000", "#fbe4e4")
arrow(2.5, 4.6, 3.4, 4.6, "webhook", dy=-0.3)
arrow(6.4, 5.25, 7.4, 5.25, "kernels push")
arrow(7.4, 4.2, 6.4, 4.2, "status / output", dy=-0.28)
arrow(5.6, 3.6, 9.0, 2.55, "datasets version (batch)", dy=0.18)
arrow(9.6, 2.55, 9.6, 3.6, "mounted", dy=0)
arrow(4.4, 3.6, 4.6, 2.55, "if better: build + push", dy=0)
arrow(3.6, 1.45, 2.6, 1.45, "run", dy=0.12)
arrow(1.4, 2.55, 3.8, 3.6, "curl /accuracy (gate)", color="#a33", ls="--", dy=-0.05)
ax.text(6, 6.12, "FA23-BCS-138  -  train -> validate -> containerize -> deploy pipeline", ha="center", fontsize=12, weight="bold")
plt.savefig(sys.argv[1], bbox_inches="tight", facecolor="white")
