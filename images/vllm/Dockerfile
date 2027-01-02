FROM vllm/vllm-openai:v0.36.0
LABEL org.opencontainers.image.source="https://github.com/LottoLottoLotto/localmaxxing-cli"
# A pod is one environment: pip may install into it.
ENV PIP_BREAK_SYSTEM_PACKAGES=1 PIP_ROOT_USER_ACTION=ignore
COPY tools.sh /tmp/tools.sh
RUN sh /tmp/tools.sh && rm /tmp/tools.sh && pip install --no-cache-dir -q hf_transfer
ENV LMX_ENGINE=vllm HF_HUB_ENABLE_HF_TRANSFER=1
COPY serve.sh /opt/lmx/start.sh
WORKDIR /workspace
EXPOSE 22 8000
