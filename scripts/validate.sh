#!/usr/bin/env bash
# Quick health check of the deployed service + Docker Hub tags.
#   APP_URL=http://<vm-ip> DOCKERHUB_USER=<user> bash scripts/validate.sh [some_food.jpg]
set -uo pipefail
APP_URL="${APP_URL:-http://127.0.0.1}"
IMG="${1:-}"
fail=0

echo "== GET $APP_URL/accuracy"
ACC=$(curl -fsS --max-time 10 "$APP_URL/accuracy") || { echo "FAIL app not reachable"; exit 1; }
echo "$ACC"
python3 - "$ACC" <<'EOF' || fail=1
import json, sys
a = json.loads(sys.argv[1])
need = {"accuracy": (int, float), "model_version": str, "trained_on_batch": str,
        "gpus": int, "train_minutes": (int, float), "student_id": str}
bad = [k for k, t in need.items() if k not in a or not isinstance(a[k], t)]
assert not bad, f"bad/missing fields: {bad}"
assert 0 <= a["accuracy"] <= 1, "accuracy must be a fraction"
assert a["student_id"] == "FA23-BCS-138", "wrong student_id"
print(f"PASS fields ok | accuracy={a['accuracy']} (>=0.70: {a['accuracy'] >= 0.70}) "
      f"gpus={a['gpus']} train_minutes={a['train_minutes']} (30-90: {30 <= a['train_minutes'] <= 90})")
EOF

if [ -n "$IMG" ]; then
  echo "== POST $APP_URL/predict  ($IMG)"
  curl -fsS --max-time 30 -F "image=@${IMG}" "$APP_URL/predict" || fail=1; echo
  echo "== POST /predict with a non-image (expect HTTP 400)"
  code=$(echo "not an image" | curl -s -o /dev/null -w '%{http_code}' -F "image=@-;filename=x.jpg" "$APP_URL/predict")
  [ "$code" = "400" ] && echo "PASS invalid image -> 400" || { echo "FAIL got $code"; fail=1; }
fi

if [ -n "${DOCKERHUB_USER:-}" ]; then
  echo "== Docker Hub tags of $DOCKERHUB_USER/fa23-bcs-138-food101"
  curl -fsS "https://hub.docker.com/v2/repositories/${DOCKERHUB_USER}/fa23-bcs-138-food101/tags?page_size=50" \
    | python3 -c "import sys,json; t=[r['name'] for r in json.load(sys.stdin)['results']]; print(t); \
assert 'latest' in t and any(x.startswith('build-') for x in t), 'need latest + build-N'; print('PASS tags')" || fail=1
fi
[ $fail = 0 ] && echo "ALL CHECKS PASSED" || { echo "SOME CHECKS FAILED"; exit 1; }
