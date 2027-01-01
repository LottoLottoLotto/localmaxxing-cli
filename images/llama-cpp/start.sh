#!/bin/bash
# An OpenAI-compatible llama.cpp server with a chat page on port 8000, for MODEL: a GGUF repository on Hugging Face
# with its quantization (owner/name-GGUF:Q4_K_M) or a file in /workspace. Extra options: LLAMA_ARGS.
if [ -z "${MODEL:-}" ]; then
  echo "No MODEL was given: start one with  llama-server -hf <owner/name-GGUF:Q4_K_M> --host 0.0.0.0 --port 8000 -ngl 999"
  exit 0
fi
if [ -f "$MODEL" ]; then source=(-m "$MODEL"); else source=(-hf "$MODEL"); fi
exec llama-server "${source[@]}" --host 0.0.0.0 --port 8000 -ngl 999 ${LLAMA_ARGS:-}
