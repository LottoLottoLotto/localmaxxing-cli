#!/bin/bash
# Strata on port 8000: MoE models larger than the card's memory. FAMILY and MODEL choose one (qwen + IQ3_XXS; without them
# Strata takes what suits the card), CONTEXT, API_KEY and the other settings are those of Strata's own image:
# https://github.com/Niko1221/Strata/blob/main/docs/DOCKER.md. Models are kept in /data, which a volume does not save.
export PORT=8000
mkdir -p /data
if [ -z "${API_KEY:-}" ]; then
  # Strata does not serve without one.
  [ -s /data/pod-key ] || (umask 077; openssl rand -hex 24 > /data/pod-key)
  API_KEY=$(cat /data/pod-key); export API_KEY
  # Once it serves: the lines of the download would push it out of the logs.
  (until curl -sf -m 5 http://127.0.0.1:8000/health >/dev/null; do sleep 5; done
   echo "API key of this pod (also in /data/pod-key; set API_KEY to choose it): $API_KEY") &
fi
# A download that broke off goes on where it was.
for pause in 15 30 60 120 300; do
  /opt/strata/entrypoint.sh && exit
  echo "Strata stopped; trying again in $pause seconds"
  sleep $pause
done
exec /opt/strata/entrypoint.sh
