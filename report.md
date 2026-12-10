# CSC334 PDC Assignment 2 — FA23-BCS-138
**Fall 2026 | ZAIN ALI | Submission report template**

> Evidence status: implementation package only. No Kaggle training, cloud deployment, Jenkins build, or screenshot evidence has been generated here. Replace all pending slots with genuine captured evidence before portal submission. Keep the finished PDF to six pages maximum.

## Architecture
```text
Instructor batch push -> GitHub -> Webhook -> Jenkins Freestyle
      |                                  | Kaggle CLI: version batch, run T4x2
Food-101 images (Kaggle) <---------------+       | model.pt + measured metrics
                                                  v
                                      Accuracy gate -> Docker Hub
                                                  | improved only
                                                  v
                                           Cloud VM :8000
                                      /accuracy  /predict
```
**Screenshot 1 — Architecture and repository.** [Insert genuine screenshot of final architecture diagram and repository.] **PENDING**

## Jenkins
Freestyle SCM repository: `<public GitHub URL>`; trigger: GitHub hook trigger for GITScm polling. Webhook: `http://<JENKINS-IP>:8080/github-webhook/`. Jenkins stores Kaggle API and Docker Hub credentials in its Credentials store.

**Screenshot 2 — Freestyle SCM configuration.** [Capture job configuration.] **PENDING**

**Screenshot 3 — Build trigger and Execute shell step.** [Capture trigger and script location/content.] **PENDING**

**Screenshot 4 — Successful batch build outcome.** [Capture the genuine console ending in “model deployed” or “model rejected”.] **PENDING**

## Dockerfile
The root `Dockerfile` packages the Flask service and trained ResNet-50 artifacts. Build and publish the public image only after Kaggle generates real weights and metrics. Kaggle metadata is in `kaggle/kernel-metadata.json` and must reference actual account datasets.

**Screenshot 5 — Dockerfile and kernel metadata.** [Capture these files in the editor.] **PENDING**

## Console log
Paste or capture the real Jenkins console for one complete retraining build, including batch detection, Kaggle status, measured accuracy comparison, and final outcome. Redact credentials and tokens.

**Screenshot 6 — Complete console log.** [Insert genuine Jenkins console capture.] **PENDING**

## Speedup
| Measurement | 1 GPU | 2 GPUs | Source |
|---|---:|---:|---|
| First-run epoch time | PENDING | PENDING | Kaggle logs |
| Full first training | — | PENDING minutes | Kaggle logs |
| Batch retraining | — | PENDING minutes | Jenkins/Kaggle logs |
| Speedup (1 GPU / 2 GPUs) | — | PENDING x | Calculated from epoch times |

**Screenshot 7 — First training run and GPU count.** [Insert genuine Kaggle output.] **PENDING**

**Screenshot 8 — One-GPU/two-GPU timing comparison.** [Insert genuine Kaggle timing evidence.] **PENDING**

**Screenshot 9 — Live API and public image.** [Capture `/accuracy`, one `/predict` response, and public Docker Hub tags.] **PENDING**

**Screenshot 10 — Test split evaluation.** [Capture measured predictions/evaluation on 200 test images.] **PENDING**

The report must describe measured values only. Do not infer speedup, accuracy, runtime, deployment state, or build success from the source code. Submit the completed, evidence-filled PDF as `FA23-BCS-138.pdf` after confirming all sections fit within six pages.
