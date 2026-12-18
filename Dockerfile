# Multi-stage Dockerfile for the NPC Detection Pipeline.
# Targets:
#   runtime-cli : Headless batch/single-case CLI screening (CPU or host CUDA via base override)
#   runtime-ui  : Streamlit web UI with PDF report generation
#   train-gpu   : CUDA 11.8 training environment (Pascal Titan Xp compatible)

FROM python:3.10-slim-bookworm AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        fonts-liberation \
        git \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml requirements.txt README.md ./
COPY utils ./utils
COPY pacs ./pacs
COPY discrimination_module ./discrimination_module
COPY localisation_module ./localisation_module
COPY cli_inference.py inference_api.py attention_render.py data_preparation.py ./

RUN pip install --upgrade pip \
    && pip install --no-cache-dir -e ".[pacs,report]"


FROM base AS runtime-cli

RUN useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app
USER appuser

ENTRYPOINT ["npc-screen"]
CMD ["--help"]


FROM base AS runtime-ui

COPY ui ./ui
RUN pip install --no-cache-dir -e ".[ui,pacs,report]" \
    && useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8501 11112
CMD ["streamlit", "run", "ui/app_streamlit.py", "--server.address=0.0.0.0", "--server.port=8501"]


FROM nvidia/cuda:11.8.0-runtime-ubuntu22.04 AS train-gpu

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        fonts-liberation \
        git \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
        python3 \
        python3-dev \
        python3-pip \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . .

RUN python3 -m pip install --no-cache-dir --upgrade pip \
    && python3 -m pip install --no-cache-dir -e ".[train,report]"

CMD ["bash"]
