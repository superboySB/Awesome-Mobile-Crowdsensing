#!/usr/bin/env bash
# Encode a saved, self-contained replay. No GPU, host browser or video codec required.
set -euo pipefail
cd "$(dirname "$0")/.."
image=${RECORD_IMAGE:-mcs-jax:record}
if [[ ${1:-} == build ]]; then
  exec docker build -t "$image" docker/record
fi
source=${1:-showcase}
out=${2:-runs/record}
test -s "$source/replay.html"
test -s "$source/trace.json"
mkdir -p "$out"
exec docker run --rm --read-only --network none --user "$(id -u):$(id -g)" \
  --cap-drop ALL --security-opt no-new-privileges --shm-size 512m --tmpfs /tmp:size=1g,exec \
  -v "$PWD/docker/record:/work/docker/record:ro" \
  -v "$(realpath "$source"):/input:ro" -v "$(realpath "$out"):/output" "$image"
