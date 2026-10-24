FROM python:3.11-slim AS dependencies
RUN python -m venv /opt/venv
ENV VIRTUAL_ENV=/opt/venv PATH="/opt/venv/bin:$PATH" \
    PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
COPY services/api/requirements.txt /tmp/dependencies/api/requirements.txt
COPY services/inference/requirements.txt /tmp/dependencies/inference/requirements.txt
ARG TARGETARCH
ARG TORCH_VARIANT=cpu
RUN case "$TORCH_VARIANT/$TARGETARCH" in \
      cpu/amd64) set -- --extra-index-url https://download.pytorch.org/whl/cpu \
        torch==2.5.1+cpu torchvision==0.20.1+cpu ;; \
      cpu/arm64) set -- torch==2.5.1 torchvision==0.20.1 ;; \
      cuda/amd64) set -- --extra-index-url https://download.pytorch.org/whl/cu124 \
        torch==2.5.1+cu124 torchvision==0.20.1+cu124 ;; \
      *) echo "Supported variants: cpu/amd64, cpu/arm64, cuda/amd64" >&2; exit 1 ;; \
    esac && python -m pip install --no-cache-dir --no-compile "$@" -r /tmp/dependencies/inference/requirements.txt

FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    VIRTUAL_ENV=/opt/venv PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH=/app/services/inference/model_code \
    HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY --from=dependencies /opt/venv /opt/venv
COPY services/inference/ ./services/inference/
COPY services/common/ ./services/common/
RUN mkdir -p /data/jobs && chown 10001:10001 /data/jobs
USER 10001:10001
CMD ["uvicorn", "services.inference.app:app", "--host", "0.0.0.0", "--port", "8001"]
