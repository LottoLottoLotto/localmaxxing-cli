#!/usr/bin/env bash
# Builds and checks one pod image: images/build.sh <name>.
# The checks run without a GPU. A tag is never pushed twice (see .github/workflows/pod-images.yml): raise -rN.
set -euo pipefail
cd "$(dirname "$0")"
name=$1
repo=ghcr.io/lottolottolotto/localmaxxing-compute
image=$repo:$(cat "$name/TAG")
docker build --progress plain -f "$name/Dockerfile" --build-arg "PYTORCH=$repo:$(cat pytorch/TAG)" -t "$image" .

run() { docker run --rm --user 0 --entrypoint bash "$image" -lc "$1"; }
run 'set -e; /usr/sbin/sshd -V 2>&1 | head -1; for c in git curl tmux rsync gcc emx; do command -v $c >/dev/null; done; ! ls /etc/ssh/ssh_host_* 2>/dev/null; if [ -e /opt/lmx/start.sh ]; then test -x /opt/lmx/start.sh; bash -n /opt/lmx/start.sh; fi'
case $name in
  pytorch) run 'set -e; jupyter lab --version; python -c "import torch, transformers, datasets; print(torch.__version__, torch.version.cuda, transformers.__version__)"' ;;
  comfyui) run 'set -e; cd /opt/ComfyUI; timeout 180 python main.py --cpu --quick-test-for-ci --base-directory /tmp/c 2>&1 | tail -3' ;;
  llama-cpp) run 'llama-server --version 2>&1 | grep version' ;;
  vllm) run 'python3 -c "import vllm; print(vllm.__version__)"; command -v vllm' ;;
  sglang) run '~/.local/share/emx/venvs/sglang/bin/python -c "import sglang, torch; print(sglang.__version__, torch.__version__)"; emx engine list | grep sglang; cd /usr/local/cuda && ls include/curand.h lib64/libcudart.so bin/nvcc' ;;
  strata) run '/opt/strata/terminal/bin/strata --help 2>&1 | head -2; test -x /opt/lmx/start.sh' ;;
  unsloth) run 'set -e; jupyter lab --version; python -c "import importlib.metadata as m; print(m.version(\"unsloth\"), m.version(\"torch\"))"' ;;
  tenstorrent-metal) run 'set -e; test "$(command -v pip)" = /opt/venv/bin/pip; tt-smi -h >/dev/null; jupyter lab --version; python3 -c "import numpy, torch, ttnn, transformers; assert numpy.__version__.startswith(\"1.\"); print(torch.__version__, numpy.__version__, ttnn.__file__)"' ;;
esac
echo "$image"
