"""Builds report/FA23-BCS-138.docx: 5 required headings, >= 8 screenshots, <= 6 pages.
Screenshots found in the screenshots folder (by file name) are inserted; missing ones become
clearly marked 'PASTE SCREENSHOT' slots. Re-run after adding files to fill them automatically."""
import sys
from pathlib import Path
from docx import Document
from docx.shared import Pt, Inches, RGBColor, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

import json, os
REPO = Path(sys.argv[1]); OUT = Path(sys.argv[2]); SHOTS = Path(sys.argv[3])
# real numbers / log, when available (env vars point at the files downloaded from Kaggle / Jenkins)
def _load(var):
    f = os.environ.get(var)
    return json.loads(Path(f).read_text()) if f and Path(f).exists() else {}
M1, M2 = _load("METRICS_FIRST"), _load("METRICS_RETRAIN")
CONSOLE = Path(os.environ.get("CONSOLE_LOG", "-"))
doc = Document()
sec = doc.sections[0]
sec.left_margin = sec.right_margin = Cm(1.6); sec.top_margin = sec.bottom_margin = Cm(1.3)
st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(9.5)
st.paragraph_format.space_after = Pt(3)
for h, size in (("Heading 1", 13),):
    doc.styles[h].font.size = Pt(size); doc.styles[h].font.color.rgb = RGBColor(0x1F, 0x3A, 0x68)
    doc.styles[h].paragraph_format.space_before = Pt(8); doc.styles[h].paragraph_format.space_after = Pt(3)
FULL_W = 7.0


def shade(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr(); s = OxmlElement("w:shd")
    s.set(qn("w:val"), "clear"); s.set(qn("w:color"), "auto"); s.set(qn("w:fill"), hexcolor); tcPr.append(s)


def no_borders(table):
    tblPr = table._tbl.tblPr; b = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge}"); e.set(qn("w:val"), "nil"); b.append(e)
    tblPr.append(b)


def para(text, bold=False, size=None, align=None, italic=False, space_after=3, container=None):
    p = (container or doc).add_paragraph(); r = p.add_run(text); r.bold = bold; r.italic = italic
    if size: r.font.size = Pt(size)
    if align is not None: p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    return p


def code_into(cell, text, size):
    shade(cell, "F4F4F4"); cell.paragraphs[0].text = ""
    for i, line in enumerate(text.rstrip("\n").split("\n")):
        p = cell.paragraphs[0] if i == 0 else cell.add_paragraph()
        p.paragraph_format.space_after = Pt(0); p.paragraph_format.line_spacing = 1.0
        r = p.add_run(line); r.font.name = "Consolas"; r.font.size = Pt(size)
        r._element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")


def code(text, size=7, cols=1):
    lines = text.rstrip("\n").split("\n")
    t = doc.add_table(rows=1, cols=cols); t.style = "Table Grid"
    if cols == 1:
        code_into(t.cell(0, 0), text, size)
    else:
        half = (len(lines) + 1) // 2
        code_into(t.cell(0, 0), "\n".join(lines[:half]), size)
        code_into(t.cell(0, 1), "\n".join(lines[half:]), size)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


n_fig = [0]
def _slot(container_cell, caption, fname, width, height_in):
    """Real screenshot if it exists, otherwise a marked paste slot. Returns figure number."""
    n_fig[0] += 1; n = n_fig[0]
    path = SHOTS / fname
    if path.exists():
        p = container_cell.paragraphs[0] if container_cell is not None else doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(str(path), width=Inches(width))
    else:
        holder = container_cell.add_table(rows=1, cols=1) if container_cell is not None else doc.add_table(rows=1, cols=1)
        holder.style = "Table Grid"; holder.alignment = WD_TABLE_ALIGNMENT.CENTER
        c = holder.cell(0, 0); shade(c, "FFF4E5")
        trPr = holder.rows[0]._tr.get_or_add_trPr(); h = OxmlElement("w:trHeight")
        h.set(qn("w:val"), str(int(height_in * 1440))); h.set(qn("w:hRule"), "atLeast"); trPr.append(h)
        p = c.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(f"\n[ PASTE SCREENSHOT {n} HERE ]\nsave as screenshots/{fname}\n{caption}")
        r.bold = True; r.font.color.rgb = RGBColor(0xB0, 0x5A, 0x00); r.font.size = Pt(8)
    para(f"Figure {n}: {caption}", italic=True, size=7.5, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=4,
         container=container_cell)


def shot(caption, fname, width=FULL_W, height_in=1.5):
    _slot(None, caption, fname, width, height_in)


def shot_pair(a, b, height_in=1.5):
    t = doc.add_table(rows=1, cols=2); no_borders(t); t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for cell, (cap, fn) in zip(t.rows[0].cells, (a, b)):
        cell.width = Inches(FULL_W / 2)
        _slot(cell, cap, fn, FULL_W / 2 - 0.15, height_in)


# ------------------------------------------------------------------ title block
para("COMSATS University Islamabad - CSC334 Parallel and Distributed Computing - Assignment 2", bold=True,
     size=12, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=0)
para("Multi-GPU Food-101 training, containerized serving and automated Jenkins retraining",
     size=10.5, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=0)
para("Zain Ali  |  FA23-BCS-138  |  BCS-7  |  Instructor: Qasim Malik", size=9.5,
     align=WD_ALIGN_PARAGRAPH.CENTER, space_after=3)
t = doc.add_table(rows=3, cols=2); t.style = "Table Grid"
info = [("Repo / Docker Hub", "github.com/zainali1512/pdc-a2-fa23-bcs-138  |  hub.docker.com/r/zain626/fa23-bcs-138-food101"),
        ("Jenkins / App", "http://54.252.63.158:8080/job/pdc-a2-fa23-bcs-138/  |  http://54.252.63.158/accuracy  |  http://54.252.63.158/predict"),
        ("Model / split", "ResNet-50 (ImageNet) fine-tuned with PyTorch DDP on Kaggle GPU T4 x2; seed 955086399 -> train 70,700 / test 20,200")]
for i, (k, v) in enumerate(info):
    for j, txt in enumerate((k, v)):
        c = t.cell(i, j); c.text = txt
        for r in c.paragraphs[0].runs: r.font.size = Pt(8); r.bold = j == 0
for row in t.rows:
    row.cells[0].width = Inches(1.3); row.cells[1].width = Inches(5.7)

# ------------------------------------------------------------------ 1 Architecture
doc.add_heading("1. Architecture", level=1)
doc.add_picture(str(OUT.parent / "architecture.png"), width=Inches(6.6))
doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
para("Diagram: whole pipeline GitHub -> Jenkins -> Kaggle T4 x2 -> gate -> Docker Hub -> EC2 REST API.",
     italic=True, size=7.5, align=WD_ALIGN_PARAGRAPH.CENTER)
para("Parallel training. kaggle/train.py starts one fresh Python process per GPU (like torchrun, TCP rendezvous) "
     "and wraps ResNet-50 in DistributedDataParallel. Every epoch is shuffled with the same seed on both ranks and "
     "split into two disjoint halves; each T4 runs forward/backward in mixed precision (fp16, channels-last) and "
     "the gradients are averaged with an NCCL all-reduce that overlaps with the backward pass, so both replicas stay "
     "identical (data parallelism). The learning rate is scaled linearly with the global batch (2 x 64). The 4 "
     "Kaggle vCPUs could only decode ~57 JPEGs/s, so every image is decoded once (4 processes) into a uint8 "
     "memory-mapped cache and the random crop / flip / jitter run on the GPU - the GPUs, not the CPUs, set the pace. "
     "The personal split is rebuilt inside the kernel with the unchanged split() code; accuracy is top-1 on "
     "test.txt only (identical Resize 256 + CenterCrop 224 preprocessing as the API).")
para("Serving and retraining. The trained model.pt and the metrics.json written by the same run are baked into one "
     "Docker image (FastAPI, port 8000), so /accuracy always describes the served model. A push that adds "
     "data/batch_XX.csv fires the GitHub webhook; the Jenkins job uploads the batch as a new version of a private "
     "Kaggle dataset, pushes the kernel (5 epochs on batch rows + 30,000 random train.txt images, starting from the "
     "checkpoint dataset), polls it, downloads model.pt + metrics.json and deploys only if the new accuracy is "
     "strictly higher than the live /accuracy (0 if the app is down); otherwise it prints \"model rejected\" and "
     "changes nothing. gpus and train_minutes are carried over from the first run.")

# ------------------------------------------------------------------ 2 Jenkins
doc.add_heading("2. Jenkins", level=1)
para("Freestyle job pdc-a2-fa23-bcs-138: SCM = Git (GitHub repo, branch */main); Build Trigger = GitHub hook trigger "
     "for GITScm polling with webhook http://54.252.63.158:8080/github-webhook/; Kaggle API key and Docker Hub token "
     "are Jenkins Credentials (Secret file kaggle-json -> KAGGLE_JSON, Username/password dockerhub -> "
     "DOCKERHUB_USER/DOCKERHUB_TOKEN, masked in the log); Authorization = "
     "\"Logged-in users can do anything\" + \"Allow anonymous read access\".")
shot_pair(("Jenkins job: Source Code Management (Git URL, branch)", "jenkins_scm.png"),
          ("Jenkins job: Build Triggers + secret bindings", "jenkins_trigger.png"))
shot_pair(("Jenkins job: Build Steps (Execute shell)", "jenkins_build_step.png"),
          ("GitHub webhook to :8080/github-webhook/ (green tick)", "github_webhook.png"))
para("Execute shell build step (scripts/jenkins-build.sh):", bold=True)
code((REPO / "scripts" / "jenkins-build.sh").read_text(), size=5.6, cols=2)

# ------------------------------------------------------------------ 3 Dockerfile
doc.add_heading("3. Dockerfile", level=1)
t = doc.add_table(rows=1, cols=2); t.style = "Table Grid"
code_into(t.cell(0, 0), "# Dockerfile\n" + (REPO / "Dockerfile").read_text(), 5.8)
code_into(t.cell(0, 1), "# kaggle/kernel-metadata.json\n# push: kaggle kernels push -p kaggle/ --accelerator NvidiaTeslaT4\n"
          + (REPO / "kaggle" / "kernel-metadata.json").read_text(), 6.2)
doc.add_paragraph().paragraph_format.space_after = Pt(0)
shot_pair(("Docker Hub fa23-bcs-138-food101 (public): tags latest + build-N", "dockerhub_tags.png"),
          ("App on EC2: GET /accuracy and POST /predict", "app_endpoints.png"))
para("Local verification before deployment: 21 pytest cases (exact /accuracy schema; /predict on JPEG/PNG/grayscale; "
     "400 for invalid/empty images, 422 without the image field; split parity with split.py and no "
     "train/test/reserved overlap; first run -> retrain metric carry-over; and the real jenkins-build.sh against "
     "stubbed kaggle/docker/curl for the deploy, reject, app-down, Kaggle-error, no-batch and secret-file paths).")
shot_pair(("Local: 21/21 pytest cases passed", "local_pytest.png"),
          ("Local: train.py first-run and retrain paths on a GPU (tiny fake data)", "local_gpu_smoke.png"),
          height_in=1.3)

# ------------------------------------------------------------------ 4 Console log
doc.add_heading("4. Console log", level=1)
para("Console output of one complete build started by a pushed batch (Jenkins -> job -> #N -> Console Output). "
     "Status lines are printed only on change; download progress bars and docker layer lines are elided (marked), everything else is verbatim.")
if CONSOLE.is_file():
    code(CONSOLE.read_text(encoding="utf-8", errors="replace"), size=5.2, cols=2)
else:
    code("CONSOLE OUTPUT NOT AVAILABLE YET (set CONSOLE_LOG to the saved consoleText).", size=6.5)
shot_pair(("Console Output (top): 'Started by GitHub push', batch upload, kernels push", "console_top.png"),
          ("Console Output (end): gate values, 'model deployed'/'model rejected', SUCCESS", "console_end.png"))

# ------------------------------------------------------------------ 5 Speedup
doc.add_heading("5. Speedup", level=1)
para("Values are copied from the metrics.json files written by train.py on Kaggle (first run and a retrain).")
t = doc.add_table(rows=6, cols=3); t.style = "Table Grid"
def v(d, k, fmt="{}", dash="____"):
    return fmt.format(d[k]) if d.get(k) is not None else dash
eff = f"{M1['speedup'] / 2 * 100:.0f} %" if M1.get("speedup") else "____ %"
rows = [("Measurement", "Value", "Source"),
        ("1 epoch on 1 x T4 (70,700 images, batch 64)", v(M1, "epoch_time_1gpu_s", "{} s"), "first run metrics.json: epoch_time_1gpu_s"),
        ("1 epoch on 2 x T4 (DDP, batch 2 x 64)", v(M1, "epoch_time_2gpu_s", "{} s"), "first run metrics.json: epoch_time_2gpu_s"),
        ("Speedup S = T1 / T2  (parallel efficiency S / 2)", v(M1, "speedup", "{} x") + f"  ({eff})", "first run metrics.json: speedup"),
        (f"First training: {M1.get('epochs', '__')} epochs on 2 GPUs + test evaluation  (accuracy {v(M1, 'accuracy')})",
         v(M1, "train_minutes", "{} min"), "first run metrics.json: train_minutes"),
        (f"Retrain: {M2.get('retrain_epochs', 5)} epochs on batch + 30,000 images + evaluation  (accuracy {v(M2, 'accuracy')})",
         v(M2, "retrain_minutes", "{} min"), "retrain metrics.json: retrain_minutes")]
for i, row in enumerate(rows):
    for j, v in enumerate(row):
        t.cell(i, j).text = v
        for r in t.cell(i, j).paragraphs[0].runs:
            r.font.size = Pt(8.5); r.bold = i == 0
for c in t.rows[0].cells: shade(c, "DCE6F2")
doc.add_paragraph().paragraph_format.space_after = Pt(0)
para("Discussion. With DDP each GPU processes half of the images per epoch, so the ideal speedup is 2x. The measured "
     "speedup is lower because (i) every step all-reduces the gradients of ~25.6 M parameters (~51 MB in fp16 "
     "buckets) between the T4s over PCIe without NVLink/P2P, only partly hidden behind the backward pass; (ii) the "
     "batch gather from the shared memory-mapped cache and the host-to-device copy are done per process on only 4 "
     "vCPUs; and (iii) the per-epoch barrier, cuDNN autotuning in the first epoch and the final evaluation are not "
     "parallelised (Amdahl's law). Decoding the JPEGs once before training (instead of every epoch) was the change "
     "that made the 2nd GPU useful at all: with on-the-fly decoding one epoch on 1 GPU took 1244 s and was CPU-bound. "
     "A retrain is several times cheaper than the first run because it starts from the converged checkpoint and "
     "processes ~30,000 images for 5 epochs instead of 70,700 images for 15-20 epochs.")
shot_pair(("Kaggle log (first run): GPU COUNT = 2, epoch times, TEST TOP-1 ACCURACY", "kaggle_first_run.png"),
          ("Kaggle versions: v3 = first training (54 min), v4 = Jenkins retrain (14 min); v1 failed and v2 was cancelled during debugging", "kaggle_versions.png"))

doc.save(OUT)
print("saved", OUT, "figures:", n_fig[0])
