#!/usr/bin/env bash
# Part-I: after the FIRST Kaggle run finished, run this once on the VM.
# Needs: KAGGLE_USERNAME, KAGGLE_KEY, DOCKERHUB_USER, DOCKERHUB_TOKEN exported in the shell.
set -euo pipefail
ROLL=fa23-bcs-138
KERNEL="$KAGGLE_USERNAME/$ROLL-food101-train"
IMAGE="$DOCKERHUB_USER/$ROLL-food101"
rm -rf out && mkdir out && kaggle kernels output "$KERNEL" -p out/
cat out/metrics.json
# checkpoint dataset gets the first model (retrains start from it)
CK=$(mktemp -d); cp out/model.pt out/metrics.json "$CK/"
echo "{\"id\": \"$KAGGLE_USERNAME/$ROLL-checkpoint\", \"title\": \"$ROLL-checkpoint\", \"licenses\": [{\"name\": \"CC0-1.0\"}]}" > "$CK/dataset-metadata.json"
kaggle datasets version -p "$CK" -m "build-0 first training run"
cp out/model.pt out/metrics.json app/
echo "$DOCKERHUB_TOKEN" | docker login -u "$DOCKERHUB_USER" --password-stdin
docker build -t "$IMAGE:latest" -t "$IMAGE:build-0" .
docker push "$IMAGE:build-0" && docker push "$IMAGE:latest"
docker rm -f food101-app || true
docker run -d --name food101-app --restart always -p 80:8000 "$IMAGE:build-0"
sleep 20; curl -s http://127.0.0.1/accuracy; echo
