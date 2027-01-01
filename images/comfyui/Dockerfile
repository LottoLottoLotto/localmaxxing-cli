ARG PYTORCH
FROM ${PYTORCH}
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends ffmpeg libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/* \
  && git clone -q --depth 1 --branch v0.50.0 https://github.com/comfyanonymous/ComfyUI /opt/ComfyUI \
  && grep -vE '^(torch|torchvision|torchaudio)([^a-z]|$)' /opt/ComfyUI/requirements.txt > /tmp/requirements.txt \
  && pip install --no-cache-dir -q -r /tmp/requirements.txt && rm /tmp/requirements.txt \
  && python -c "import torchvision, torchaudio" 2>/dev/null || pip install --no-cache-dir -q --no-deps torchaudio
COPY comfyui/start.sh /opt/lmx/start.sh
EXPOSE 22 8188 8888
