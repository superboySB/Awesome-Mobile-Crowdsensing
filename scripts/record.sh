#!/usr/bin/env bash
# Encode a saved, self-contained replay. No GPU, host browser or video codec required.
set -euo pipefail
cd "$(dirname "$0")/.."
image=${RECORD_IMAGE:-mcs-jax:record}
if [[ ${1:-} == build ]]; then
  exec docker build -t "$image" docker/record
fi
options=()
if [[ ${1:-} == preview ]]; then
  options=(--preview)
  shift
elif [[ ${1:-} == report ]]; then
  options=(--report)
  shift
fi
source=${1:-showcase}
out=${2:-runs/record}
if [[ ${options[0]:-} == --preview ]]; then
  test -s "$source/replay.mp4"
  test -s "$source/recording.json"
elif [[ ${options[0]:-} == --report ]]; then
  test -s "$source/replay.html"
  test -s "$source/summary.json"
else
  test -s "$source/replay.html"
  test -s "$source/trace.json"
fi
mkdir -p "$out"
exec docker run --rm --read-only --network none --user "$(id -u):$(id -g)" \
  --cap-drop ALL --security-opt no-new-privileges --shm-size 512m --tmpfs /tmp:size=1g,exec \
  -v "$PWD/docker/record:/work/docker/record:ro" \
  -v "$(realpath "$source"):/input:ro" -v "$(realpath "$out"):/output" "$image" "${options[@]}"
