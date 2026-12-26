# Prompt2Edge runtime image: CPU only, no PyTorch. ~10 MB INT8 model and a sample clip are bundled.
# ffmpeg is there so alert clips are saved as MP4, which every phone can play.
#   docker run -p 8080:8080 prompt2edge                                  -> demo on the sample clip
#   docker run -p 8080:8080 -v $PWD/site.yaml:/config/site.yaml prompt2edge  -> your cameras
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends curl ffmpeg && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY p2e ./p2e
RUN pip install --no-cache-dir . && useradd -m p2e && mkdir -p /data /config && chown -R p2e /app /data
USER p2e
WORKDIR /data
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 CMD curl -fsS http://localhost:8080/health || exit 1
CMD ["sh", "-c", "if [ -f /config/site.yaml ]; then exec p2e serve --site /config/site.yaml; else exec p2e demo; fi"]
