# Food-101 classifier service - FA23-BCS-138  (Docker Hub: <user>/fa23-bcs-138-food101)
# Before `docker build`, app/model.pt and app/metrics.json are copied from the Kaggle run output
# (scripts/jenkins-build.sh or scripts/deploy.sh), so the image always carries the model AND the
# metrics that describe it.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2 \
    TORCH_THREADS=2 \
    MODEL_DIR=/srv/app

WORKDIR /srv

# CPU-only PyTorch: inference needs no GPU and the image stays ~1 GB instead of ~6 GB
RUN pip install --no-cache-dir torch==2.5.1 torchvision==0.20.1 \
        --index-url https://download.pytorch.org/whl/cpu
COPY app/requirements.txt /srv/app/requirements.txt
RUN pip install --no-cache-dir -r /srv/app/requirements.txt

COPY app/__init__.py app/app.py app/model.py /srv/app/
# explicit COPY -> the build fails if the trained model or its metrics are missing
COPY app/model.pt app/metrics.json /srv/app/

RUN useradd -r -u 10001 svc && chown -R svc /srv
USER svc
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s \
    CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1
CMD ["uvicorn", "app.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
