#!/bin/sh
# What every pod image has on top of its base: an SSH server (lmx compute host starts it) and the usual tools.
set -eu
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq --no-install-recommends \
  openssh-server ca-certificates curl wget git git-lfs tmux htop nano vim less rsync unzip zip procps iproute2 build-essential
rm -rf /var/lib/apt/lists/*
# Keys made while building would be the same in every pod. The host gives each pod its own.
rm -f /etc/ssh/ssh_host_*
mkdir -p /run/sshd /workspace
# emx runs the engines: one set of options for all of them (https://github.com/LottoLottoLotto/endpointmaxxing).
curl -fsSL -o /tmp/emx.tar.gz https://github.com/LottoLottoLotto/endpointmaxxing/releases/download/v0.3.11/emx_0.3.11_linux_amd64.tar.gz
echo "65e8b228b79449ed0106a5827d16ff54e3b046d574ccba170f3bc769f7c07b57  /tmp/emx.tar.gz" | sha256sum -c - >/dev/null
tar -xzf /tmp/emx.tar.gz -C /usr/local/bin emx
rm /tmp/emx.tar.gz
