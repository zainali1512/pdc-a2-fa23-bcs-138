# CSC334 PDC Assignment 2 — FA23-BCS-138

Prepared for ZAIN ALI. Configuration: seed `955086399`, dataset `dansbecker/food-101`, split `70/20/10`, GitHub repo `pdc-a2-fa23-bcs-138`, Docker Hub repo `fa23-bcs-138-food101`, Kaggle account `zainali1512`.

## Repository contents
`config/FA23-BCS-138.json`, instructor-specified root `split.py`, ID-only `data/`, `kaggle/train.py`, `kaggle/kernel-metadata.json`, Flask `app/`, root `Dockerfile`, `Jenkinsfile`, and `scripts/jenkins-build.sh`. Generated images, credentials, and model files are excluded from Git.

## 1. Generate and publish split IDs
Obtain Food-101 as a Kaggle input dataset. Run `python split.py config/FA23-BCS-138.json /path/to/food-101 .` where the folder directly contains `meta/` and `images/`. The result should contain 70,700 training IDs and 20,200 test IDs; the remaining 10% is not written or used. Do not modify `split.py` or commit image data.

## 2. Create Kaggle input datasets
Install the Kaggle CLI and authenticate locally using your account. Never commit `kaggle.json`. Run `scripts/prepare-kaggle-inputs.sh` from the repository root. This creates private batch and checkpoint datasets under the configured `zainali1512` slugs. If Kaggle reports that a slug already exists, update that dataset with `kaggle datasets version -p <folder> -m "Initial data" -r zip` instead of creating a duplicate. Add Food-101 and both private datasets to the kernel's input panel. The trainer regenerates the same deterministic stratified split from Food-101 `meta/` and writes `train.txt` and `test.txt` to kernel output. The repository's root `split.py` remains the instructor-specified script for local split generation.

Run `kaggle kernels push -p kaggle/ --accelerator NvidiaTeslaT4 --timeout 7200`. Kaggle documents `NvidiaTeslaT4` as GPU T4 x2. The first run trains the pretrained ResNet-50 for 15 epochs, evaluates only `test.txt`, and writes `model.pt`, `classes.txt`, and measured `metrics.json` to kernel output. Download those outputs. Create a first checkpoint dataset version from the three artifacts. Copy the artifacts into `app/` before building Docker. The app deliberately refuses to start on placeholder metrics or missing weights.

The assignment separately requires single-GPU versus two-GPU epoch timing. For a timing-only run, set `PROFILE_ONLY = True` and `GPU_LIMIT = 1` near the top of `train.py`, push/run and record the logged epoch seconds. Repeat with `GPU_LIMIT = 2`. These runs write a `benchmark-only-do-not-deploy` model version; discard their outputs. Restore `PROFILE_ONLY = False` and `GPU_LIMIT = 0` before the real full training. Confirm the actual run uses two GPUs and takes the instructor's stated 30–90-minute range. Increase epochs to 20 if needed for course compliance, then rerun and preserve the actual result.

## 3. Build and deploy the API
`app/metrics.json` starts as an explicit placeholder and is not valid serving evidence. After replacing it with actual training output and adding `model.pt` and `classes.txt`, run `docker build -t <dockerhub-user>/fa23-bcs-138-food101:latest .`. Push both `latest` and a unique build tag to a public Docker Hub repository. On a cloud VM with at least 2 GB RAM, run `docker run -d --restart always --name food101 -p 8000:8000 <image>`. Check `GET /accuracy` and submit test images to `POST /predict` using multipart field `image`.

## 4. Configure Jenkins Freestyle
Use a dedicated Jenkins VM (at least 4 GB RAM if hosting both Jenkins and app). Create a **Freestyle project** with GitHub SCM and Build Trigger “GitHub hook trigger for GITScm polling”. Add `http://<jenkins-ip>:8080/github-webhook/` as the GitHub webhook. Add an Execute shell step containing `bash scripts/jenkins-build.sh` (or its full workspace path). The root `Jenkinsfile` is included for Pipeline installations, but the Freestyle job and shell step are the assignment path.

Expose these as masked Jenkins environment variables / credentials: `KAGGLE_CONFIG` (credential file path), `KAGGLE_KERNEL=zainali1512/fa23-bcs-138-food101`, `DOCKER_REPO=fa23-bcs-138-food101`, `DOCKER_USER`, `DOCKER_TOKEN`, `APP_URL=http://<public-vm-ip>:8000`, `VM_HOST`, `VM_USER`, `VM_SSH_KEY` (credential file path), `BUILD_NUMBER`, `WORKSPACE`. The agent needs Git, Kaggle CLI, Python, Docker, curl, SSH and SCP. Configure the VM so the Jenkins SSH user can run Docker. Test with an authorized sample batch before submission. The script versions the new CSV, waits for dataset readiness, requests T4x2, polls up to 40 minutes, downloads artifacts, compares accuracy (down app is 0), and on improvement versions the checkpoint, pushes both tags, and deploys the same versioned image. Rejections finish successfully without deployment.

Create the initial public image and baseline service before Jenkins batches. Grant `qasimalik@gmail.com` repository collaborator access so the instructor can push grading batches. Configure Jenkins anonymous read access only on a dedicated assignment instance and only as specified by the course; never expose credentials or unrelated jobs.

## 5. Report and final submission
`../FA23-BCS-138.pdf` is a six-page report template with 12 clearly labeled screenshot slots. Replace each pending slot with genuine screenshots, fill speedup and accuracy from run logs, and retain the five required headings: Architecture, Jenkins, Dockerfile, Console log, Speedup. No service actions, training values, or screenshots have been fabricated. Submit the completed PDF on the CUI portal and complete the course form: https://forms.gle/n4GBNzmZHY3wXANq5.

## External steps that cannot be done from this package
Your accounts must create the private Kaggle datasets, run GPU training, create/publish the GitHub repo and webhook, push the public Docker Hub image, provision the cloud/Jenkins VM, and capture real runtime evidence. Keep the API and Jenkins available until grading ends. Do not submit pending `metrics.json` or the unfilled report as final evidence.
