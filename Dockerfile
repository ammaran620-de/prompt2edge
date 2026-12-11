# CPU-only image: no GPU, no CUDA. Runs the multi-camera engine and HTTP service.
FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 YOLO_OFFLINE=1
RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
COPY p2e ./p2e
COPY configs ./configs
RUN useradd -m p2e && mkdir -p /data /models && chown -R p2e /app /data
USER p2e
ENV P2E_SITE=/app/configs/site.example.yaml
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 CMD curl -fsS http://localhost:8080/health || exit 1
CMD ["uvicorn", "p2e.service:app", "--host", "0.0.0.0", "--port", "8080"]
