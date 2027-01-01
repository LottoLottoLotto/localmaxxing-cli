FROM vllm/vllm-openai:v0.36.0
LABEL org.opencontainers.image.source="https://github.com/LottoLottoLotto/localmaxxing-cli"
COPY tools.sh /tmp/tools.sh
RUN sh /tmp/tools.sh && rm /tmp/tools.sh
COPY vllm/start.sh /opt/lmx/start.sh
WORKDIR /workspace
EXPOSE 22 8000
