#!/usr/bin/env bash
set -Eeuo pipefail
required=(KAGGLE_CONFIG KAGGLE_KERNEL DOCKER_REPO DOCKER_USER DOCKER_TOKEN APP_URL VM_HOST VM_USER VM_SSH_KEY BUILD_NUMBER WORKSPACE)
for key in "${required[@]}"; do [[ -n "${!key:-}" ]] || { echo "Missing Jenkins environment: $key" >&2; exit 2; }; done
export KAGGLE_CONFIG_DIR="${WORKSPACE}/.kaggle"
mkdir -p "$KAGGLE_CONFIG_DIR"
cp "$KAGGLE_CONFIG" "$KAGGLE_CONFIG_DIR/kaggle.json"
chmod 600 "$KAGGLE_CONFIG_DIR/kaggle.json"
BATCH=$(git diff --name-only HEAD~1 HEAD -- data/ | grep -E '^data/batch_[0-9]+\.csv$' | tail -1 || true)
if [[ -z "$BATCH" ]]; then echo 'No batch file changed; stopping successfully.'; exit 0; fi
rm -rf batch-upload checkpoint-upload
mkdir -p batch-upload checkpoint-upload
cp data/dataset-metadata.json batch-upload/dataset-metadata.json
cp "$BATCH" batch-upload/"$(basename "$BATCH")"
kaggle datasets version -p batch-upload -m "Jenkins build ${BUILD_NUMBER}: ${BATCH}" -r zip
dataset_deadline=$((SECONDS+900))
while (( SECONDS < dataset_deadline )); do
  dataset_status=$(kaggle datasets status zainali1512/fa23-bcs-138-batches 2>&1 || true)
  echo "$dataset_status"
  if grep -Eqi 'ready|complete' <<<"$dataset_status"; then break; fi
  if grep -Eqi 'error|failed' <<<"$dataset_status"; then exit 1; fi
  sleep 15
done
(( SECONDS < dataset_deadline )) || { echo 'Batch dataset update timed out'; exit 1; }
kaggle kernels push -p kaggle/ --accelerator NvidiaTeslaT4 --timeout 2400
deadline=$((SECONDS+2400))
while (( SECONDS < deadline )); do
  status=$(kaggle kernels status "$KAGGLE_KERNEL" 2>&1) || { echo "$status"; sleep 20; continue; }
  echo "$status"
  if grep -Eqi 'complete' <<<"$status"; then break; fi
  if grep -Eqi 'error|failed' <<<"$status"; then exit 1; fi
  sleep 30
done
(( SECONDS < deadline )) || { echo 'Kaggle run timed out after 40 minutes' >&2; exit 1; }
mkdir -p artifacts
kaggle kernels output "$KAGGLE_KERNEL" -p artifacts
python -c 'import json,sys,pathlib; m=json.load(open(sys.argv[1])); assert 0 <= m["accuracy"] <= 1 and m["student_id"] == "FA23-BCS-138" and m["trained_on_batch"] == pathlib.Path(sys.argv[2]).stem' artifacts/metrics.json "$BATCH"
new_accuracy=$(python -c 'import json; print(json.load(open("artifacts/metrics.json"))["accuracy"])')
old_accuracy=$(curl -fsS --max-time 8 "$APP_URL/accuracy" | python -c 'import json,sys; print(json.load(sys.stdin)["accuracy"])' 2>/dev/null || echo 0)
if ! python -c 'import sys; sys.exit(float(sys.argv[1]) > float(sys.argv[2]))' "$new_accuracy" "$old_accuracy"; then echo 'model rejected'; exit 0; fi
cp artifacts/model.pt artifacts/metrics.json artifacts/classes.txt app/
cp kaggle/checkpoint-dataset-metadata.json checkpoint-upload/dataset-metadata.json
cp artifacts/model.pt artifacts/metrics.json artifacts/classes.txt checkpoint-upload/
kaggle datasets version -p checkpoint-upload -m "Checkpoint from build ${BUILD_NUMBER}" -r zip
checkpoint_deadline=$((SECONDS+900))
while (( SECONDS < checkpoint_deadline )); do
  checkpoint_status=$(kaggle datasets status zainali1512/fa23-bcs-138-checkpoint 2>&1 || true)
  echo "$checkpoint_status"
  if grep -Eqi 'ready|complete' <<<"$checkpoint_status"; then break; fi
  if grep -Eqi 'error|failed' <<<"$checkpoint_status"; then exit 1; fi
  sleep 15
done
(( SECONDS < checkpoint_deadline )) || { echo 'Checkpoint dataset update timed out'; exit 1; }
docker build -t "$DOCKER_USER/$DOCKER_REPO:build-$BUILD_NUMBER" -t "$DOCKER_USER/$DOCKER_REPO:latest" .
echo "$DOCKER_TOKEN" | docker login -u "$DOCKER_USER" --password-stdin
docker push "$DOCKER_USER/$DOCKER_REPO:build-$BUILD_NUMBER"
docker push "$DOCKER_USER/$DOCKER_REPO:latest"
ssh -i "$VM_SSH_KEY" -o StrictHostKeyChecking=accept-new "$VM_USER@$VM_HOST" "docker pull '$DOCKER_USER/$DOCKER_REPO:build-$BUILD_NUMBER' && (docker rm -f food101 >/dev/null 2>&1 || true) && docker run -d --restart always --name food101 -p 8000:8000 '$DOCKER_USER/$DOCKER_REPO:build-$BUILD_NUMBER'"
echo 'model deployed'
