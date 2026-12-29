#!/usr/bin/env bash
# Run each seed on a single assigned GPU. Run the two groups on separate devices if available.
set -euo pipefail
cd "$(dirname "$0")/.."
export BACKEND=${BACKEND:-gpu}
root=${ROOT:-runs/suite}
train() {
    local scenario=$1 algo=$2 seed=$3 updates=$4 batch=$5
    shift 5
    local dest=$root/$scenario/${METHOD_DIR:-$algo}/$seed
    local -a resume=()
    if [[ -f $dest/last.npz ]]; then resume=(--resume); fi
    ./mcs-docker -m mcs train --algo "$algo" --seed "$seed" --out "$dest" \
      --batch "$batch" --updates "$updates" --every 100 --validation 128 "${resume[@]}" "$@"
}
case "${1:-all}" in
  ppo)
    for s in 31 73 211; do
      train kaist mappo "$s" 3000 128
      train kaist ippo "$s" 3000 128
    done ;;
  bptt)
    for s in 31 73 211; do train kaist mabptt "$s" 3000 128; done ;;
  radio)
    for profile in sinr scheduled; do train "$profile" mappo 31 2500 96 --radio "$profile"; done ;;
  hybrid)
    train hybrid mabptt 31 1500 128 --road --lr 0.0005 --init-actor "$root/road/mappo/31/best.npz" ;;
  roads)
    for method in mappo mabptt; do train road "$method" 31 3000 128 --road; done ;;
  fleet)
    args=(--road --drones 4 --cars 4 --radio scheduled)
    train fleet mabptt 31 4000 96 "${args[@]}"
    for s in 31 73 211; do train fleet mappo "$s" 4000 96 "${args[@]}"; done
    for weight in 1 8; do
      for s in 31 73 211; do
        if [[ $weight == 1 && $s != 31 ]]; then continue; fi
        METHOD_DIR=pg$weight train fleet mabptt "$s" 4000 96 --team-pg "$weight" "${args[@]}"
      done
    done ;;
  sf)
    for method in mappo mabptt; do train sf "$method" 31 2000 64 --city sf --drones 4 --cars 4; done ;;
  all) for suite in ppo bptt roads sf radio hybrid fleet; do "$0" "$suite"; done ;;
  *) echo "Use ppo, bptt, roads, sf, radio, hybrid, fleet or all" >&2; exit 2 ;;
esac
