#!/bin/bash
# Serves MODEL (a Hugging Face id, or a path) with the image's engine through emx, on port 8000.
#   CONTEXT       context length in tokens
#   ENGINE_ARGS   more options of the engine itself
#   API_KEY       the key clients must send (without one the pod's secret address is what protects it)
if [ -z "${MODEL:-}" ]; then
  echo "No MODEL was given: start one with  emx run <model> --engine $LMX_ENGINE --host 0.0.0.0 --port 8000"
  exit 0
fi
options=(--engine "$LMX_ENGINE" --id pod --host 0.0.0.0 --port 8000)
[ -n "${CONTEXT:-}" ] && options+=(--ctx "$CONTEXT")
[ -n "${API_KEY:-}" ] && options+=(--api-key "$API_KEY")
# The engine writes to emx's log; what follows it here is what `lmx compute logs` shows.
emx run "$MODEL" "${options[@]}" --no-wait -- ${ENGINE_ARGS:-} || exit 1
exec emx logs pod -f
