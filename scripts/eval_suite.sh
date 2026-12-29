#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export BACKEND=${BACKEND:-gpu}
source_root=${ROOT:-release}
output=${OUTPUT:-runs/report}
kaist=$source_root/kaist
evaluate_mcs() {
  local task=$1
  shift
  ./mcs-docker -m mcs eval --out "$output/$task" --count 256 "$@"
}
case "${1:-all}" in
  main)
    policies=(greedy random hold)
    for algo in mappo ippo mabptt; do
      for s in 31 73 211; do
        policies+=("$algo-$s=$kaist/$algo/$s/best.npz")
      done
    done
    evaluate_mcs kaist --policies "${policies[@]}" ;;
  stress)
    policies=(greedy random "MAPPO=$kaist/mappo/31/best.npz" "MA-BPTT=$kaist/mabptt/31/best.npz")
    evaluate_mcs larger --drones 4 --cars 4 --policies "${policies[@]}"
    evaluate_mcs sinr --radio sinr --policies "${policies[@]}"
    evaluate_mcs static --mode static --interval 0 --policies "${policies[@]}"
    evaluate_mcs transfer --city sf --drones 4 --cars 4 --policies "${policies[@]}" ;;
  radio)
    for profile in sinr scheduled; do
      evaluate_mcs "$profile-fit" --radio "$profile" --policies greedy random "MAPPO=$source_root/$profile/mappo/31/best.npz"
    done ;;
  hybrid)
    evaluate_mcs hybrid --road --policies "MAPPO=$source_root/road/mappo/31/best.npz" \
      "MAPPO+MA-BPTT=$source_root/hybrid/mabptt/31/best.npz" ;;
  road|sf)
    if [[ $1 == road ]]; then args=(--road); else args=(--city sf --drones 4 --cars 4); fi
    evaluate_mcs "$1" "${args[@]}" --policies greedy random \
      "MAPPO=$source_root/$1/mappo/31/best.npz" "MA-BPTT=$source_root/$1/mabptt/31/best.npz" ;;
  replay)
    evaluate_mcs replay --replay --policies "MAPPO=$kaist/mappo/31/best.npz" greedy \
       "MA-BPTT=$kaist/mabptt/31/best.npz" "IPPO=$kaist/ippo/31/best.npz" random ;;
  all) for suite in main stress road sf radio hybrid replay; do "$0" "$suite"; done ;;
  *) echo 'Use main, stress, road, sf, radio, hybrid, replay or all' >&2; exit 2 ;;
esac
