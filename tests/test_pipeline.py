"""Runs the REAL scripts/jenkins-build.sh with stub kaggle/docker/curl binaries and checks
both gate outcomes + the 'no batch' early exit."""
import json, os, shutil, subprocess, sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
BASH = shutil.which("bash")
pytestmark = pytest.mark.skipif(BASH is None, reason="bash not available")

STUB_KAGGLE = r'''#!/usr/bin/env bash
echo "kaggle $*" >> "$STUB_LOG"
case "$1 $2" in
  "datasets status") echo "ready" ;;
  "kernels status")  st="${KSTATUS:-COMPLETE}"
                     if [ -n "$KSTATUS_SEQ" ]; then   # e.g. "QUEUED,QUEUED,RUNNING,COMPLETE": one entry per poll
                       n=$(cat "$STUB_LOG.n" 2>/dev/null || echo 0); echo $((n + 1)) > "$STUB_LOG.n"
                       IFS=, read -ra seq <<< "$KSTATUS_SEQ"; i=$(( n < ${#seq[@]} ? n : ${#seq[@]} - 1 )); st="${seq[$i]}"
                     fi
                     echo "$3 has status \"KernelWorkerStatus.${st}\"" ;;
  "kernels output")  d="${@: -1}"; printf 'fake-model' > "$d/model.pt";
                     printf '{"accuracy": %s, "model_version": "build-0", "trained_on_batch": "batch_01", "gpus": 2, "train_minutes": 52.3, "student_id": "FA23-BCS-138"}' "$NEW_ACC" > "$d/metrics.json";
                     echo "GPU COUNT = 2" > "$d/train.log" ;;
esac
exit 0
'''
STUB_DOCKER = '#!/usr/bin/env bash\necho "docker $*" >> "$STUB_LOG"\nexit 0\n'
STUB_CURL = r'''#!/usr/bin/env bash
if [ "$CUR_ACC" = "down" ]; then exit 7; fi
echo "{\"accuracy\": $CUR_ACC, \"model_version\": \"build-0\"}"
'''
STUB_SLEEP = '#!/usr/bin/env bash\nexit 0\n'


def setup_repo(tmp, with_batch=True):
    repo = tmp / "repo"; (repo / "scripts").mkdir(parents=True); (repo / "kaggle").mkdir(); (repo / "data").mkdir()
    (repo / "app").mkdir()
    shutil.copy(ROOT / "scripts" / "jenkins-build.sh", repo / "scripts")
    shutil.copy(ROOT / "kaggle" / "kernel-metadata.json", repo / "kaggle")
    g = lambda *a: subprocess.run(["git", *a], cwd=repo, check=True, capture_output=True)
    g("init", "-q"); g("config", "user.email", "t@t"); g("config", "user.name", "t")
    (repo / "data" / ".gitkeep").write_text(""); g("add", "-A"); g("commit", "-qm", "init")
    if with_batch:
        (repo / "data" / "batch_01.csv").write_text("image_id,label\napple_pie/1005649,apple_pie\n")
    else:
        (repo / "README.md").write_text("x")
    g("add", "-A"); g("commit", "-qm", "push")
    bin_ = tmp / "bin"; bin_.mkdir()
    py = Path(sys.executable).as_posix()
    for name, body in {"kaggle": STUB_KAGGLE, "docker": STUB_DOCKER, "curl": STUB_CURL, "sleep": STUB_SLEEP,
                       "python3": f'#!/usr/bin/env bash\nexec "{py}" "$@"\n'}.items():
        (bin_ / name).write_text(body, newline="\n")
    return repo, bin_


def run(tmp, cur, new, with_batch=True, kstatus="COMPLETE", kseq=""):
    repo, bin_ = setup_repo(tmp, with_batch)
    log = tmp / "stub.log"; log.write_text("")
    env = dict(os.environ, KAGGLE_USERNAME="zain", KAGGLE_KEY="x", DOCKERHUB_USER="zain", DOCKERHUB_TOKEN="x",
               BUILD_NUMBER="7", CUR_ACC=str(cur), NEW_ACC=str(new), STUB_LOG=log.as_posix(), APP_PORT="80", KSTATUS=kstatus, KSTATUS_SEQ=kseq)
    cmd = (f'B=$(cygpath -u "{bin_.as_posix()}" 2>/dev/null || echo "{bin_.as_posix()}"); '
           f'export PATH="$B:$PATH"; cd "{repo.as_posix()}" && bash scripts/jenkins-build.sh')
    p = subprocess.run([BASH, "-c", cmd], env=env, capture_output=True, text=True, timeout=120)
    return p, log.read_text(), repo


def test_better_model_is_deployed(tmp_path):
    p, calls, repo = run(tmp_path, cur=0.80, new=0.81)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "model deployed" in p.stdout and "model rejected" not in p.stdout
    assert "docker push zain/fa23-bcs-138-food101:build-7" in calls
    assert "docker push zain/fa23-bcs-138-food101:latest" in calls
    assert "docker rm -f food101-app" in calls
    assert "--restart always -p 80:8000" in calls
    assert "kernels push -p kaggle/ --accelerator NvidiaTeslaT4" in calls
    m = json.loads((repo / "app" / "metrics.json").read_text())
    assert m["model_version"] == "build-7" and m["trained_on_batch"] == "batch_01"
    assert m["gpus"] == 2 and m["train_minutes"] == 52.3


def test_worse_or_equal_model_is_rejected(tmp_path):
    for i, new in enumerate((0.79, 0.80)):
        p, calls, _ = run(tmp_path / str(i), cur=0.80, new=new)
        assert p.returncode == 0, p.stdout + p.stderr
        assert "model rejected" in p.stdout and "model deployed" not in p.stdout
        assert "docker" not in calls and "datasets version" in calls   # only the batch upload


def test_app_down_counts_as_zero(tmp_path):
    p, _, _ = run(tmp_path, cur="down", new=0.5)
    assert p.returncode == 0 and "model deployed" in p.stdout


def test_no_batch_in_commit_stops(tmp_path):
    p, calls, _ = run(tmp_path, cur=0.8, new=0.9, with_batch=False)
    assert p.returncode == 0 and "nothing to do" in p.stdout and calls == ""


def test_kaggle_error_fails_build_without_deploying(tmp_path):
    p, calls, _ = run(tmp_path, cur=0.5, new=0.9, kstatus="ERROR")
    assert p.returncode != 0 and "Kaggle run failed" in p.stdout
    assert "docker" not in calls and "model deployed" not in p.stdout


def test_queued_kaggle_run_is_waited_for_then_deployed(tmp_path):
    # Kaggle may queue the GPU run for a long time: QUEUED/RUNNING must never fail the build
    seq = ",".join(["QUEUED"] * 150 + ["RUNNING"] * 50 + ["COMPLETE"])
    p, calls, _ = run(tmp_path, cur=0.5, new=0.9, kseq=seq)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "KernelWorkerStatus.QUEUED" in p.stdout and "model deployed" in p.stdout
    assert calls.count("kernels status") == 201


def test_kaggle_json_secret_file_is_used(tmp_path):
    """Jenkins 'Secret file' credential: KAGGLE_JSON points at kaggle.json instead of USERNAME/KEY vars."""
    kj = tmp_path / "kaggle.json"; kj.write_text('{"username": "fromfile", "key": "abc"}')
    repo, bin_ = setup_repo(tmp_path)
    log = tmp_path / "stub.log"; log.write_text("")
    env = {k: v for k, v in os.environ.items() if k not in ("KAGGLE_USERNAME", "KAGGLE_KEY")}
    env.update(KAGGLE_JSON=kj.as_posix(), DOCKERHUB_USER="zain", DOCKERHUB_TOKEN="x", BUILD_NUMBER="3",
               CUR_ACC="0.9", NEW_ACC="0.5", STUB_LOG=log.as_posix(), KSTATUS="COMPLETE")
    cmd = (f'B=$(cygpath -u "{bin_.as_posix()}" 2>/dev/null || echo "{bin_.as_posix()}"); '
           f'export PATH="$B:$PATH"; cd "{repo.as_posix()}" && bash scripts/jenkins-build.sh')
    p = subprocess.run([BASH, "-c", cmd], env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "kernels status fromfile/fa23-bcs-138-food101-train" in log.read_text()
    assert "model rejected" in p.stdout and "abc" not in p.stdout
