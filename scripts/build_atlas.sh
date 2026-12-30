#!/usr/bin/env bash
# Optional map rebuild. This is the only map step that needs network access.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/atlas
docker image inspect mcs-jax:record >/dev/null 2>&1 || RECORD_IMAGE=mcs-jax:record scripts/record.sh build
docker build -t mcs-jax:atlas docker/atlas
exec docker run --rm --read-only --tmpfs /tmp:exec,size=1g --cap-drop ALL --security-opt no-new-privileges \
  --user "$(id -u):$(id -g)" -v "$PWD/docker/atlas:/code:ro" -v "$PWD/runs/atlas:/work" \
  -w /work mcs-jax:atlas "$@"
