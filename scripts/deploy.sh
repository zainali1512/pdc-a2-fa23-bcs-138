#!/usr/bin/env bash
# Part-I: after the FIRST Kaggle run finished, run this once on the VM.
#   DOCKERHUB_USER=<user> bash scripts/deploy.sh   (or as a Jenkins job with the same credential bindings)
# Kaggle credentials come from ~/.kaggle/kaggle.json (or KAGGLE_USERNAME/KAGGLE_KEY).
# Docker Hub: either `docker login` beforehand, or export DOCKERHUB_TOKEN.
set -euo pipefail
ROLL=fa23-bcs-138
if [ -n "${KAGGLE_JSON:-}" ]; then              # Jenkins "Secret file" credential
  KAGGLE_USERNAME=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['username'])" "$KAGGLE_JSON")
  KAGGLE_KEY=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['key'])" "$KAGGLE_JSON")
  export KAGGLE_USERNAME KAGGLE_KEY
fi
KAGGLE_USERNAME="${KAGGLE_USERNAME:-$(python3 -c "import json,os;print(json.load(open(os.path.expanduser('~/.kaggle/kaggle.json')))['username'])")}"
DOCKERHUB_USER="${DOCKERHUB_USER:?set DOCKERHUB_USER}"
KERNEL="$KAGGLE_USERNAME/$ROLL-food101-train"
IMAGE="$DOCKERHUB_USER/$ROLL-food101"

echo "== download first-run output of $KERNEL"
rm -rf out && mkdir out && kaggle kernels output "$KERNEL" -p out/
test -f out/model.pt && test -f out/metrics.json
cat out/metrics.json

echo "== checkpoint dataset gets the first model (retrains start from it)"
CK=$(mktemp -d); cp out/model.pt out/metrics.json "$CK/"
echo "{\"id\": \"$KAGGLE_USERNAME/$ROLL-checkpoint\", \"title\": \"$ROLL-checkpoint\", \"licenses\": [{\"name\": \"CC0-1.0\"}]}" > "$CK/dataset-metadata.json"
kaggle datasets version -p "$CK" -m "build-0 first training run"

echo "== docker build + push :build-0 and :latest"
cp out/model.pt out/metrics.json app/
if [ -n "${DOCKERHUB_TOKEN:-}" ]; then echo "$DOCKERHUB_TOKEN" | docker login -u "$DOCKERHUB_USER" --password-stdin; fi
docker build -t "$IMAGE:latest" -t "$IMAGE:build-0" .
docker push "$IMAGE:build-0" && docker push "$IMAGE:latest"

echo "== run the container"
docker rm -f food101-app || true
docker run -d --name food101-app --restart always -p 80:8000 "$IMAGE:build-0"
for i in $(seq 1 40); do curl -fsS http://127.0.0.1/accuracy && break; sleep 3; done; echo
