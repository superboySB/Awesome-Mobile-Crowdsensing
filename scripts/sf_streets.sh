#!/usr/bin/env bash
# Fine-tune the published free-motion actors on the directed SF graph.
set -euo pipefail
cd "$(dirname "$0")/.."
root=${OUT:-runs/streets}
options=(--city sf --road --drones 4 --cars 4)
case ${1:-} in
  train)
    for method in pg8 mappo; do
      algo=mappo
      args=()
      if [[ $method = pg8 ]]; then algo=mabptt; args=(--team-pg 8); fi
      ./mcs-docker -m mcs train "${options[@]}" --algo "$algo" --seed 73 --batch 64 \
        --updates 2000 --every 100 --validation 128 --init-actor "release/sf/$method/31/best.npz" \
        --out "$root/road-sf/$method/73" "${args[@]}"
    done ;;
  eval)
    models=${MODELS:-release}
    ./mcs-docker -m mcs eval "${options[@]}" --count 256 --seed 513401 --out "$root/report/road-sf" \
        --policies PG8-transfer=release/sf/pg8/31/best.npz PG8="$models/road-sf/pg8/73/best.npz" \
        MAPPO-transfer=release/sf/mappo/31/best.npz MAPPO="$models/road-sf/mappo/73/best.npz" greedy ;;
  *) echo "Usage: $0 train|eval" >&2; exit 2 ;;
esac
