FROM ghcr.io/tenstorrent/tt-metal/tt-metalium-ubuntu-22.04-release-amd64:latest
LABEL org.opencontainers.image.source="https://github.com/LottoLottoLotto/localmaxxing-cli"
ENV PIP_BREAK_SYSTEM_PACKAGES=1 PIP_ROOT_USER_ACTION=ignore HF_XET_HIGH_PERFORMANCE=1
COPY tools.sh /tmp/tools.sh
RUN sh /tmp/tools.sh && rm /tmp/tools.sh \
  && uv pip install --no-cache --python /opt/venv/bin/python \
       --index-url https://download.pytorch.org/whl/cpu \
       --extra-index-url https://pypi.org/simple \
       --index-strategy unsafe-best-match \
       "numpy<2" pip torch tt-smi jupyterlab ipywidgets \
       huggingface_hub transformers safetensors \
  && ln -sf /opt/venv/bin/tt-smi /usr/local/bin/tt-smi
WORKDIR /workspace
EXPOSE 22 8000 8888
