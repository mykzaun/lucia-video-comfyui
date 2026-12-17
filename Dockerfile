FROM python:3.12-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        ffmpeg \
        libgl1 \
        libglib2.0-0 \
        ca-certificates \
        curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install PyTorch CUDA 13.0 (native Blackwell sm_120 + int8_convrot / nvfp4 support)
RUN pip install --no-cache-dir \
        torch torchvision torchaudio \
        --index-url https://download.pytorch.org/whl/cu130

# Clone latest ComfyUI (includes native MiniMaxH3ImageToVideo, SaveVideo, CreateVideo, Wan 2.2, LTX-2.5)
RUN git clone --depth 1 https://github.com/Comfy-Org/ComfyUI.git /app/ComfyUI \
    && grep -vE '^(torch|torchvision|torchaudio)([=<>!~ ]|$)' /app/ComfyUI/requirements.txt > /tmp/comfy_reqs.txt \
    && pip install --no-cache-dir -r /tmp/comfy_reqs.txt \
    && pip install --no-cache-dir runpod requests huggingface-hub hf_transfer \
    && rm -f /tmp/comfy_reqs.txt

RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev && rm -rf /var/lib/apt/lists/*

COPY extra_model_paths.yaml /app/extra_model_paths.yaml
COPY handler.py /app/handler.py

CMD ["python", "-u", "/app/handler.py"]
