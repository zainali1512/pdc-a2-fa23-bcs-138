#!/usr/bin/env bash
# =====================================================================================
#  Jenkins "Execute shell" build step - PDC Assignment 2 - FA23-BCS-138
#  Freestyle job, SCM = GitHub repo pdc-a2-fa23-bcs-138, trigger = GitHub hook (GITScm polling)
#
#  Secrets come from Jenkins Credentials (Build Environment -> "Use secret text(s) or file(s)"):
#     KAGGLE_JSON                         (Secret file credential "kaggle-json" = kaggle.json)
#       or KAGGLE_USERNAME / KAGGLE_KEY   (Username and password credential)
#     DOCKERHUB_USER  / DOCKERHUB_TOKEN   (Username and password credential "dockerhub")
#  Plain settings (edit here or set as job env vars):
#     APP_URL  - where the running app answers, e.g. http://127.0.0.1:80
#     APP_PORT - host port the container is published on
# =====================================================================================
set -euo pipefail

if [ -n "${KAGGLE_JSON:-}" ]; then              # secret file -> env vars, never printed
  KAGGLE_USERNAME=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['username'])" "$KAGGLE_JSON")
  KAGGLE_KEY=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['key'])" "$KAGGLE_JSON")
fi

ROLL="fa23-bcs-138"
APP_PORT="${APP_PORT:-80}"
APP_URL="${APP_URL:-http://127.0.0.1:${APP_PORT}}"
IMAGE="${DOCKERHUB_USER}/${ROLL}-food101"
CONTAINER="food101-app"
BATCH_DS="${KAGGLE_USERNAME}/${ROLL}-batches"
CKPT_DS="${KAGGLE_USERNAME}/${ROLL}-checkpoint"
KERNEL="${KAGGLE_USERNAME}/${ROLL}-food101-train"
ACCELERATOR="${KAGGLE_ACCELERATOR:-NvidiaTeslaT4}"   # GPU T4 x2 (see: kaggle kernels push --help)
KAGGLE="${KAGGLE_BIN:-kaggle}"
export KAGGLE_USERNAME KAGGLE_KEY

wait_dataset_ready () {                       # $1 = owner/slug; Kaggle may be slow: wait up to 2 h
  local last="" s
  for i in $(seq 1 720); do
    s=$($KAGGLE datasets status "$1" 2>&1 || true)
    [ "$s" != "$last" ] && echo "  dataset $1 status: $s"; last="$s"
    echo "$s" | grep -qi "ready" && return 0
    echo "$s" | grep -qi "error" && { echo "ERROR: Kaggle reports dataset $1 failed"; return 1; }
    sleep 10
  done
  echo "ERROR: dataset $1 not ready after 2 h"; return 1
}

echo "=== [0] build #${BUILD_NUMBER} commit $(git rev-parse --short HEAD) ==="

# ---------------------------------------------------------------- (1) find new batch
BATCH=$(git diff --name-only HEAD~1 HEAD -- data/ | grep -E '\.csv$' | while read -r f; do
          [ -f "$f" ] && echo "$f"; done | tail -n 1 || true)
if [ -z "${BATCH}" ]; then
  echo "No data batch added/changed in the latest commit - nothing to do."
  exit 0
fi
BATCH_NAME=$(basename "$BATCH" .csv)
echo "=== [1] new batch: $BATCH ($(($(wc -l < "$BATCH") - 1)) rows) ==="

STAGE=$(mktemp -d)
cp "$BATCH" "$STAGE/"
cat > "$STAGE/dataset-metadata.json" <<EOF
{"id": "${BATCH_DS}", "title": "${ROLL}-batches", "licenses": [{"name": "CC0-1.0"}]}
EOF
$KAGGLE datasets version -p "$STAGE" -m "Jenkins build ${BUILD_NUMBER}: ${BATCH_NAME}"
sleep 15
wait_dataset_ready "$BATCH_DS"

# ---------------------------------------------------------------- (2) start retraining on Kaggle
echo "=== [2] kaggle kernels push (accelerator=${ACCELERATOR}) ==="
sed -i "s#YOUR_KAGGLE_USERNAME#${KAGGLE_USERNAME}#g" kaggle/kernel-metadata.json
$KAGGLE kernels push -p kaggle/ --accelerator "$ACCELERATOR"

# ---------------------------------------------------------------- (3) poll until finished (queued/running: wait up to 12 h)
echo "=== [3] waiting for kernel ${KERNEL} ==="
sleep 30
WAIT_HOURS=${KAGGLE_WAIT_HOURS:-12}
DEADLINE=$(( $(date +%s) + WAIT_HOURS*3600 ))
LAST=""; N=0
while true; do
  ST=$($KAGGLE kernels status "$KERNEL" 2>&1 || true)
  # print only when the status changes (or every 30 min) to keep a 12 h console log short
  if [ "$ST" != "$LAST" ] || [ $((N % 60)) -eq 0 ]; then echo "  $(date +%T) $ST"; fi
  LAST="$ST"; N=$((N + 1))
  if echo "$ST" | grep -qi 'has status.*complete'; then break; fi
  # QUEUED / RUNNING -> keep waiting. Only a status Kaggle reports as ERROR fails the build
  # (a transient CLI/network error is not a Kaggle status and is retried)
  if echo "$ST" | grep -qiE 'has status.*error'; then
    echo "ERROR: Kaggle run failed"; $KAGGLE kernels output "$KERNEL" -p kaggle_log >/dev/null 2>&1 || true
    tail -n 60 kaggle_log/*.log 2>/dev/null || true; exit 1
  fi
  if [ "$(date +%s)" -gt "$DEADLINE" ]; then echo "ERROR: Kaggle run still not finished after ${WAIT_HOURS} h"; exit 1; fi
  sleep 30
done

# ---------------------------------------------------------------- (4) download model.pt + metrics.json
echo "=== [4] downloading kernel output ==="
rm -rf out && mkdir -p out
$KAGGLE kernels output "$KERNEL" -p out/
test -f out/model.pt && test -f out/metrics.json
grep -E "GPU COUNT|TEST TOP-1|MODE =" out/*.log 2>/dev/null || true
cat out/metrics.json

# ---------------------------------------------------------------- (5) gate
NEW_ACC=$(python3 -c "import json;print(json.load(open('out/metrics.json'))['accuracy'])")
CUR_ACC=$(curl -fsS --max-time 10 "${APP_URL}/accuracy" \
          | python3 -c "import sys,json;print(json.load(sys.stdin)['accuracy'])" 2>/dev/null || echo 0)
echo "=== [5] gate: new accuracy=${NEW_ACC}  running app accuracy=${CUR_ACC} ==="

if python3 -c "import sys; sys.exit(0 if float('${NEW_ACC}') > float('${CUR_ACC}') else 1)"; then
  # stamp the version that is about to be served
  python3 - <<EOF
import json; p = "out/metrics.json"; m = json.load(open(p))
m["model_version"] = "build-${BUILD_NUMBER}"; json.dump(m, open(p, "w"), indent=2)
EOF
  # checkpoint dataset gets the new model (next retrain starts from it)
  CK=$(mktemp -d); cp out/model.pt out/metrics.json "$CK/"
  echo "{\"id\": \"${CKPT_DS}\", \"title\": \"${ROLL}-checkpoint\", \"licenses\": [{\"name\": \"CC0-1.0\"}]}" > "$CK/dataset-metadata.json"
  $KAGGLE datasets version -p "$CK" -m "build-${BUILD_NUMBER} acc=${NEW_ACC} batch=${BATCH_NAME}"

  cp out/model.pt out/metrics.json app/
  echo "$DOCKERHUB_TOKEN" | docker login -u "$DOCKERHUB_USER" --password-stdin
  docker build -t "${IMAGE}:latest" -t "${IMAGE}:build-${BUILD_NUMBER}" .
  docker push "${IMAGE}:build-${BUILD_NUMBER}"
  docker push "${IMAGE}:latest"

  docker rm -f "$CONTAINER" || true
  docker run -d --name "$CONTAINER" --restart always -p "${APP_PORT}:8000" "${IMAGE}:build-${BUILD_NUMBER}"
  for i in $(seq 1 30); do curl -fsS "${APP_URL}/accuracy" && break; sleep 3; done
  echo
  echo "model deployed"
else
  echo "model rejected"
fi
