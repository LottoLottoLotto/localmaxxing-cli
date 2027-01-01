FROM pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime
LABEL org.opencontainers.image.source="https://github.com/LottoLottoLotto/localmaxxing-cli"
# A pod is one environment: pip may install into it.
ENV PIP_BREAK_SYSTEM_PACKAGES=1 PIP_ROOT_USER_ACTION=ignore
COPY tools.sh /tmp/tools.sh
RUN sh /tmp/tools.sh && rm /tmp/tools.sh \
  && pip install --no-cache-dir -q jupyterlab ipywidgets uv "huggingface_hub[cli]" hf_transfer \
       transformers accelerate datasets safetensors matplotlib
ENV HF_HUB_ENABLE_HF_TRANSFER=1
WORKDIR /workspace
EXPOSE 22 8888
