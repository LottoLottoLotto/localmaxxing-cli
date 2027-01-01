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
