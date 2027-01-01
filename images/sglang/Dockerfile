# Upstream's image is an 18 GB download; its package with what it needs is less than half of that.
FROM ubuntu:24.04
LABEL org.opencontainers.image.source="https://github.com/LottoLottoLotto/localmaxxing-cli"
ENV PIP_BREAK_SYSTEM_PACKAGES=1 PIP_ROOT_USER_ACTION=ignore PIP_NO_CACHE_DIR=1 HOME=/root
COPY tools.sh /tmp/tools.sh
RUN sh /tmp/tools.sh && rm /tmp/tools.sh \
  && apt-get update -qq && apt-get install -y -qq --no-install-recommends python3 python3-venv python3-pip libnuma1 libgl1 libglib2.0-0 \
  && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /root/.local/share/emx/venvs/sglang \
  && /root/.local/share/emx/venvs/sglang/bin/pip install -q "sglang[all]==1.0.1"
ENV LMX_ENGINE=sglang
COPY serve.sh /opt/lmx/start.sh
WORKDIR /workspace
EXPOSE 22 8000
