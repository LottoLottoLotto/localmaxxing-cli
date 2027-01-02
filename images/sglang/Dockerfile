# Upstream's image is an 18 GB download; its package with what it needs is less than half of that.
FROM ubuntu:24.04
LABEL org.opencontainers.image.source="https://github.com/LottoLottoLotto/localmaxxing-cli"
ENV PIP_BREAK_SYSTEM_PACKAGES=1 PIP_ROOT_USER_ACTION=ignore PIP_NO_CACHE_DIR=1 HOME=/root
COPY tools.sh /tmp/tools.sh
RUN sh /tmp/tools.sh && rm /tmp/tools.sh \
  && apt-get update -qq && apt-get install -y -qq --no-install-recommends python3 python3-dev python3-venv python3-pip libnuma1 libgl1 libglib2.0-0 \
  && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /root/.local/share/emx/venvs/sglang \
  && /root/.local/share/emx/venvs/sglang/bin/pip install -q "sglang[all]==1.0.1" "cuda-toolkit[nvcc,curand]" hf_transfer
# SGLang compiles kernels when it starts. Its CUDA toolkit comes from pip, without the names compilers look for.
RUN venv=/root/.local/share/emx/venvs/sglang && cuda=$(ls -d $venv/lib/python3*/site-packages/nvidia/cu13) \
  && ln -s "$cuda" /usr/local/cuda && ln -s lib "$cuda/lib64" && ln -s libcudart.so.13 "$cuda/lib/libcudart.so" \
  && ln -s libcuda.so.1 /usr/lib/x86_64-linux-gnu/libcuda.so && ln -s "$venv/bin/ninja" /usr/local/bin/ninja
ENV LMX_ENGINE=sglang HF_HUB_ENABLE_HF_TRANSFER=1
COPY serve.sh /opt/lmx/start.sh
WORKDIR /workspace
EXPOSE 22 8000
