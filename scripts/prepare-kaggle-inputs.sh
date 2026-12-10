#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p checkpoint-upload
cp kaggle/checkpoint-dataset-metadata.json checkpoint-upload/dataset-metadata.json
cp kaggle/README-checkpoint.txt checkpoint-upload/README.md
kaggle datasets create -p data
kaggle datasets create -p checkpoint-upload
echo 'Created the private batch and checkpoint datasets. The kernel regenerates the exact deterministic split from Food-101 metadata. Next run kaggle kernels push -p kaggle/ --accelerator NvidiaTeslaT4.'
