FROM ghcr.io/ggml-org/llama.cpp:server-cuda12-b13880
LABEL org.opencontainers.image.source="https://github.com/LottoLottoLotto/localmaxxing-cli"
USER root
# A pod is one environment: pip may install into it.
ENV PIP_BREAK_SYSTEM_PACKAGES=1 PIP_ROOT_USER_ACTION=ignore
COPY tools.sh /tmp/tools.sh
# The programs look for their libraries in the current directory only.
RUN sh /tmp/tools.sh && rm /tmp/tools.sh && ln -sf /app/llama-* /usr/local/bin/ \
  && echo /app > /etc/ld.so.conf.d/llama.conf && ldconfig
COPY llama-cpp/start.sh /opt/lmx/start.sh
WORKDIR /workspace
EXPOSE 22 8000
