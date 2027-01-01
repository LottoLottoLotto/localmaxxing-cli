FROM ghcr.io/ggml-org/llama.cpp:server-cuda12-b13880
LABEL org.opencontainers.image.source="https://github.com/LottoLottoLotto/localmaxxing-cli"
USER root
COPY tools.sh /tmp/tools.sh
RUN sh /tmp/tools.sh && rm /tmp/tools.sh && ln -sf /app/llama-* /usr/local/bin/
COPY llama-cpp/start.sh /opt/lmx/start.sh
WORKDIR /workspace
EXPOSE 22 8000
