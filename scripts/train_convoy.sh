#!/usr/bin/env bash
# One process owns one device. Each training configuration has its own directory.
set -euo pipefail
cd "$(dirname "$0")/.."
export BACKEND=${BACKEND:-gpu}
run() {
    local size=$1 method=$2 seed=$3
    local drones=${size%d*} cars=${size#*d}
    cars=${cars%c}
    local out=${ROOT:-runs/long}/$size/$method/$seed
    local args=(--algo mabptt --team-pg 8)
    case "$method" in
        mappo) args=(--algo mappo) ;;
        pg8) ;;
        relay) args+=(--dispatch relay) ;;
        peers) args+=(--dispatch relay --peers) ;;
        *) echo "Bad method $method" >&2; exit 2 ;;
    esac
    if [[ -s $out/last.npz ]]; then args+=(--resume); fi
    ./mcs-docker -u -m mcs train --drones "$drones" --cars "$cars" --road --staging connected \
      --pd --charging --radio scheduled --updates 10000 --batch 128 --validation 256 --every 200 \
      --seed "$seed" --out "$out" "${args[@]}"
}
if [[ $# == 3 ]]; then run "$@"; exit; fi
if [[ $# != 0 ]]; then echo "Usage: $0 [SIZE METHOD SEED]" >&2; exit 2; fi
for size in 4d4c 6d3c 8d8c; do run "$size" pg8 73; done
run 6d3c mappo 73
run 6d3c relay 73
for seed in 31 73 211; do run 4d4c relay "$seed"; done
run 4d4c peers 73
for seed in 31 73 211; do
    out=${ROOT:-runs/long}/shared/relay/$seed
    args=()
    if [[ -s $out/last.npz ]]; then args+=(--resume); fi
    ./mcs-docker -u -m mcs.mixed --seed "$seed" --out "$out" "${args[@]}"
done
