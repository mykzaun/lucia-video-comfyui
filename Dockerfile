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

# Clone latest ComfyUI (includes native MiniMaxH3ImageToVideo, WanImageToVideo, Wan22FunControlToVideo, SaveVideo, CreateVideo)
RUN git clone --depth 1 https://github.com/Comfy-Org/ComfyUI.git /app/ComfyUI \
    && grep -vE '^(torch|torchvision|torchaudio)([=<>!~ ]|$)' /app/ComfyUI/requirements.txt > /tmp/comfy_reqs.txt \
    && pip install --no-cache-dir -r /tmp/comfy_reqs.txt \
    && pip install --no-cache-dir runpod requests huggingface-hub hf_transfer \
    && rm -f /tmp/comfy_reqs.txt

RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev g++ && rm -rf /var/lib/apt/lists/*

# Install pro-creator ComfyUI custom nodes:
# 1. ComfyUI-MMAudio (44kHz synced audio for Wan 2.2)
# 2. ComfyUI-Frame-Interpolation (RIFE 4.9 -> 60fps)
# 3. comfyui_controlnet_aux (DWPreprocessor + DepthAnythingV2Preprocessor for motion transfer)
# 4. ComfyUI-VideoHelperSuite (VHS_LoadVideo for driving videos)
RUN set -e \
    && mkdir -p /app/ComfyUI/custom_nodes \
    && git clone --depth 1 https://github.com/kijai/ComfyUI-MMAudio.git /app/ComfyUI/custom_nodes/ComfyUI-MMAudio \
    && git clone --depth 1 https://github.com/Fannovel16/ComfyUI-Frame-Interpolation.git /app/ComfyUI/custom_nodes/ComfyUI-Frame-Interpolation \
    && git clone --depth 1 https://github.com/Fannovel16/comfyui_controlnet_aux.git /app/ComfyUI/custom_nodes/comfyui_controlnet_aux \
    && git clone --depth 1 https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git /app/ComfyUI/custom_nodes/ComfyUI-VideoHelperSuite \
    && for req in \
        /app/ComfyUI/custom_nodes/ComfyUI-MMAudio/requirements.txt \
        /app/ComfyUI/custom_nodes/ComfyUI-Frame-Interpolation/requirements-no-cupy.txt \
        /app/ComfyUI/custom_nodes/comfyui_controlnet_aux/requirements.txt \
        /app/ComfyUI/custom_nodes/ComfyUI-VideoHelperSuite/requirements.txt; do \
        if [ -f "$req" ]; then \
            grep -viE '^(torch|torchvision|torchaudio|opencv-python-headless|onnxruntime)([=<>!~ ]|$)' "$req" > /tmp/node_req.txt || true; \
            pip install --no-cache-dir -r /tmp/node_req.txt || true; \
        fi; \
    done \
    && pip install --no-cache-dir opencv-python-headless onnxruntime-gpu timm einops scipy open-clip-torch accelerate safetensors \
    && mkdir -p /app/ComfyUI/custom_nodes/ComfyUI-Frame-Interpolation/ckpts/rife \
    && curl -fSL -o /app/ComfyUI/custom_nodes/ComfyUI-Frame-Interpolation/ckpts/rife/rife49.pth \
        https://huggingface.co/Isi99999/Frame_Interpolation_Models/resolve/main/rife49.pth \
    && rm -f /tmp/node_req.txt

COPY extra_model_paths.yaml /app/extra_model_paths.yaml
COPY handler.py /app/handler.py

CMD ["python", "-u", "/app/handler.py"]
