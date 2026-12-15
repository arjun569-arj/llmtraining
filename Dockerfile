# MedTune Studio for Linux servers with NVIDIA GPUs (client data centre or a US cloud account).
#   docker compose up -d        (see docker-compose.yml and DEPLOYMENT.md)
# Needs the NVIDIA driver and the NVIDIA Container Toolkit on the host.
FROM nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    GRADIO_ANALYTICS_ENABLED=False HF_HUB_DISABLE_TELEMETRY=1 USE_HUB_KERNELS=0 \
    MEDTUNE_HOME=/data/workspace HF_HOME=/data/hf-cache MEDTUNE_REQUIRE_LOGIN=1

RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-venv python3-pip git \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
WORKDIR /app
COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip install torch --index-url https://download.pytorch.org/whl/cu126 \
    && pip install -r requirements.txt

COPY . .
RUN rm -rf workspace .venv && useradd --create-home --uid 10001 medtune && mkdir -p /data \
    && chown -R medtune /data /app
USER medtune
VOLUME ["/data"]
EXPOSE 7860
HEALTHCHECK --interval=60s --timeout=10s --start-period=120s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/', timeout=5)" || exit 1
CMD ["python", "app.py", "--host", "0.0.0.0", "--port", "7860"]
