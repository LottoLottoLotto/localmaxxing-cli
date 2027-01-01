#!/bin/bash -l
# ComfyUI on port 8188. Models, custom nodes, inputs and outputs are in /workspace/ComfyUI, which a volume keeps.
mkdir -p /workspace/ComfyUI/{models/checkpoints,custom_nodes,input,output,user}
cd /opt/ComfyUI && exec python main.py --listen 0.0.0.0 --port 8188 --base-directory /workspace/ComfyUI ${COMFYUI_ARGS:-}
