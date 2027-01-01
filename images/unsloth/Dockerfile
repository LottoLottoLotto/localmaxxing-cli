FROM unsloth/unsloth:core-v0.1.945-beta
LABEL org.opencontainers.image.source="https://github.com/LottoLottoLotto/localmaxxing-cli"
USER root
COPY tools.sh /tmp/tools.sh
RUN sh /tmp/tools.sh && rm /tmp/tools.sh \
  && (command -v jupyter >/dev/null || python -m pip install --no-cache-dir -q jupyterlab || uv pip install --system -q jupyterlab)
WORKDIR /workspace
EXPOSE 22 8888
