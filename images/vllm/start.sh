#!/bin/bash
# An OpenAI-compatible server for MODEL (a Hugging Face id) on port 8000. Extra options: VLLM_ARGS.
if [ -z "${MODEL:-}" ]; then
  echo "No MODEL was given: start one with  vllm serve <model> --host 0.0.0.0 --port 8000"
  exit 0
fi
exec vllm serve "$MODEL" --host 0.0.0.0 --port 8000 ${VLLM_ARGS:-}
