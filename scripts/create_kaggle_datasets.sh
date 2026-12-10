#!/usr/bin/env bash
# One-time: create the two PRIVATE Kaggle datasets the kernel mounts.
set -euo pipefail
ROLL=fa23-bcs-138
for DS in batches checkpoint; do
  D=$(mktemp -d)
  echo "placeholder for $ROLL-$DS (filled by Jenkins)" > "$D/README.txt"
  echo "{\"id\": \"$KAGGLE_USERNAME/$ROLL-$DS\", \"title\": \"$ROLL-$DS\", \"licenses\": [{\"name\": \"CC0-1.0\"}]}" > "$D/dataset-metadata.json"
  kaggle datasets create -p "$D"          # private by default
done
