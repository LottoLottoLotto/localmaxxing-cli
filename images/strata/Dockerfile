FROM ghcr.io/niko1221/strata:0.2.43-cuda13
LABEL org.opencontainers.image.source="https://github.com/LottoLottoLotto/localmaxxing-cli"
USER root
COPY tools.sh /tmp/tools.sh
RUN sh /tmp/tools.sh && rm /tmp/tools.sh
COPY strata/start.sh /opt/lmx/start.sh
WORKDIR /workspace
EXPOSE 22 8000
