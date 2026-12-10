# SETUP: steps that need your own accounts (do them in this order)

Each 📸 line is a screenshot for the report. Save it in `report/screenshots/` under the exact file name
shown, then re-run the report builder. It drops each screenshot into its slot automatically.
Free Kaggle GPU quota is about 30 h/week. The whole plan uses about 2.5 h.

---
## 0. Accounts (about 15 min)
- **Kaggle:** phone-verify your account (Settings → Phone verification), because GPU and internet need it.
  Then go to Settings → API → *Create New Token*. This downloads `kaggle.json` (username + key). Never commit it.
- **Docker Hub:** create the repository `fa23-bcs-138-food101` as **Public**.
  Then go to Account settings → Personal access tokens → create a *Read & Write* token.
- **GitHub:** create the repository `pdc-a2-fa23-bcs-138` (private or public) and add **qasimalik@gmail.com** as a
  collaborator with *Write* access.
- **AWS:** launch an EC2 **t3.medium** (2 vCPU, 4 GB RAM) with Ubuntu 24.04 and a **30 GB** disk.
  Security group inbound rules: 22, 80, 8080 from anywhere. Use an Elastic IP so the address never changes.

## 1. Push this repo to GitHub
```
git remote add origin https://github.com/<github-user>/pdc-a2-fa23-bcs-138.git
git push -u origin main
```

## 2. Kaggle datasets and the first training run (Part-I, about 1 h of GPU)
On your PC, or later on the VM: `pip install kaggle`, then put `kaggle.json` in `~/.kaggle/` (on Windows: `%USERPROFILE%\.kaggle\`).
1. In `kaggle/kernel-metadata.json`, replace `YOUR_KAGGLE_USERNAME` (3 places) with your Kaggle username, then commit and push.
2. Create the two private datasets that the kernel mounts:
   `KAGGLE_USERNAME=<you> bash scripts/create_kaggle_datasets.sh`
3. Run `kaggle kernels push --help` and check the accelerator option.
   - The value for **GPU T4 x2** is expected to be `NvidiaTeslaT4`.
   - If the help text shows a different name, use that. In Jenkins, also set the job environment variable `KAGGLE_ACCELERATOR`.
4. Start the first run: `kaggle kernels push -p kaggle/ --accelerator NvidiaTeslaT4`
5. Open the kernel on kaggle.com → *Logs*. Check `GPU COUNT = 2` at the top.
   - **If it says 1, stop the run**: the accelerator was wrong. Fix it and push again.
6. Wait about 60 min, until the status is COMPLETE. The end of the log shows `TEST TOP-1 ACCURACY = 0.8...`.
   - 📸 `kaggle_first_run.png`: the log showing `GPU COUNT = 2`, the epoch times and the final accuracy.
   - `metrics.json` (kernel *Output* tab) must show `gpus: 2` and `train_minutes` between 30 and 90. Keep the
     numbers `epoch_time_1gpu_s`, `epoch_time_2gpu_s`, `speedup`, `train_minutes` and `first_run_kaggle_minutes`
     for the Speedup table.
   - If `train_minutes` is outside 30–90: change `EPOCHS` at the top of train.py (15–20) and run again.

## 3. EC2 VM: Docker, Jenkins, first deploy (about 30 min)
```
ssh ubuntu@<vm-ip>
git clone https://github.com/<github-user>/pdc-a2-fa23-bcs-138.git && cd pdc-a2-fa23-bcs-138
bash scripts/vm_setup.sh                # installs Docker, Jenkins, Kaggle CLI, 2 GB swap; prints the Jenkins password
export KAGGLE_USERNAME=<you> KAGGLE_KEY=<key> DOCKERHUB_USER=<user> DOCKERHUB_TOKEN=<token>
sudo usermod -aG docker ubuntu && newgrp docker
bash scripts/deploy.sh                  # checkpoint dataset v1, docker build/push :latest + :build-0, run on :80
APP_URL=http://127.0.0.1 DOCKERHUB_USER=<user> bash scripts/validate.sh some_food.jpg
```
- 📸 `app_endpoints.png`: a browser on your PC showing `http://<vm-ip>/accuracy`, plus `http://<vm-ip>/docs` → POST /predict → *Try it out* with a food photo.
- 📸 `dockerhub_tags.png`: the Docker Hub repository page with the tags `latest` and `build-0` (public).
- **Grader simulation (recommended):** in a new Kaggle notebook with food-101 attached and internet on, upload `test.txt` and `scripts/grader_check.py`, then run:
  `!python grader_check.py --url http://<vm-ip> --images /kaggle/input/food-101/food-101/food-101/images --test test.txt`
  It must print `ALL CHECKS PASSED`. The images path can differ; find it with `!ls /kaggle/input/food-101`.

## 4. Jenkins job (about 20 min)
Open `http://<vm-ip>:8080`, unlock it with the printed password and install the suggested plugins.
1. **Credentials** (Manage Jenkins → Credentials → System → Global → Add):
   - *Username with password*, ID `kaggle-api`: username = your Kaggle username, password = your Kaggle key.
   - *Username with password*, ID `dockerhub`: your Docker Hub user + access token.
2. **New Item** → `pdc-a2-fa23-bcs-138` → *Freestyle project*:
   - *Source Code Management:* Git, the repository URL (if the repo is private, add a GitHub token credential), branch `*/main`.
     📸 `jenkins_scm.png`
   - *Build Triggers:* tick **GitHub hook trigger for GITScm polling**.
   - *Build Environment:* tick **Use secret text(s) or file(s)** and add two bindings:
     - *Username and password (separated)* for `kaggle-api`: variables `KAGGLE_USERNAME` / `KAGGLE_KEY`.
     - *Username and password (separated)* for `dockerhub`: variables `DOCKERHUB_USER` / `DOCKERHUB_TOKEN`.

     📸 `jenkins_trigger.png` (the trigger and the bindings in one screenshot)
   - *Build Steps:* add **Execute shell** with:
     ```
     export APP_PORT=80 APP_URL=http://127.0.0.1:80
     bash scripts/jenkins-build.sh
     ```
     📸 `jenkins_build_step.png`
3. **Security** (Manage Jenkins → Security → Authorization): choose **Logged-in users can do anything** and tick
   **Allow anonymous read access**. Save. Then open the job in a private browser window without logging in to check that it works.
4. **GitHub webhook** (repository → Settings → Webhooks → Add): Payload URL `http://<vm-ip>:8080/github-webhook/`,
   content type `application/json`, *Just the push event*. After saving it must show a green tick.
   📸 `github_webhook.png`

## 5. Test the whole loop yourself (about 15 min of GPU)
On your PC: run `python split.py config/FA23-BCS-138.json <food-101 dir> .`. You need Food-101's `meta/` folder: download it from the
dataset page, or run split.py inside a Kaggle notebook and download `train.txt`. Then:
```
python scripts/make_batch.py train.txt data/batch_test.csv 1000
git add data/batch_test.csv && git commit -m "test batch" && git push
```
- Jenkins must start by itself ("Started by GitHub push") and end with `model deployed` or `model rejected`, then *Finished: SUCCESS*.
- 📸 `console_top.png` and `console_end.png` from *Console Output*. Copy the full console text into the report's Console log box.
- 📸 `kaggle_versions.png`: the kernel's *Versions* list showing the run time of the first run vs. this retrain.
  The retrain's `metrics.json` has `kaggle_run_minutes` for the Speedup table.
- **Before the grader comes, make sure the app reports the model you want graded.**
  - If the test batch was *deployed*, `/accuracy` now says `trained_on_batch: batch_test`. That is fine: the grader only checks for consistency after *its* push.
  - Keep the VM, Jenkins and the app running until grading is over.

## 6. Report
```
python scripts/build_report.py . ../report/FA23-BCS-138.docx ../report/screenshots
```
1. Open the DOCX, paste the console log text and fill in the 6 numbers of the Speedup table.
2. Check that the document has at most 6 pages, then *Save as PDF* → `FA23-BCS-138.pdf` → upload it to the CUI portal and fill in the Google form.
