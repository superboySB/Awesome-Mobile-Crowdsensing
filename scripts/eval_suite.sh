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
  a2c)
    evaluate_mcs a2c --policies greedy "A2C=$kaist/a2c/31/best.npz" \
      "IPPO=$kaist/ippo/31/best.npz" "MAPPO=$kaist/mappo/31/best.npz" ;;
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
  fleet)
    group=$source_root/fleet
    methods=("MAPPO-31=$group/mappo/31/best.npz" "PG8-31=$group/pg8/31/best.npz"
      greedy random "Transfer=$kaist/mappo/31/best.npz"
      "Road=$source_root/road/mappo/31/best.npz" "MA-BPTT=$group/mabptt/31/best.npz"
      "PG1=$group/pg1/31/best.npz")
    for s in 73 211; do
      methods+=("MAPPO-$s=$group/mappo/$s/best.npz" "PG8-$s=$group/pg8/$s/best.npz")
    done
    evaluate_mcs fleet --road --radio scheduled --drones 4 --cars 4 --replay --policies "${methods[@]}"
    ./mcs-docker -m mcs.fleet "$output/fleet" ;;
  hybrid)
    evaluate_mcs hybrid --road --policies "MAPPO=$source_root/road/mappo/31/best.npz" \
      "MAPPO+MA-BPTT=$source_root/hybrid/mabptt/31/best.npz" ;;
  road|sf)
    if [[ $1 == road ]]; then args=(--road); else args=(--city sf --drones 4 --cars 4); fi
    evaluate_mcs "$1" "${args[@]}" --policies greedy random \
      "MAPPO=$source_root/$1/mappo/31/best.npz" "MA-BPTT=$source_root/$1/mabptt/31/best.npz"
    evaluate_mcs "$1-pg8" "${args[@]}" --policies "MAPPO=$source_root/$1/mappo/31/best.npz" \
      "MA-BPTT=$source_root/$1/mabptt/31/best.npz" "PG8=$source_root/$1/pg8/31/best.npz" ;;
  field|staged|area)
    setup=()
    if [[ $1 == staged ]]; then setup=(--staging connected); fi
    if [[ $1 == area ]]; then setup=(--staging area); fi
    for map in 0 1 2 3; do
      if [[ $1 == staged && $map == 3 ]]; then setup+=(--replay); fi
      evaluate_mcs "$1-$map" "${setup[@]}" --drones 4 --cars 4 --pd --charging --radio scheduled \
        --road --road-map "$map" --policies "MAPPO=$source_root/field/mappo/31/best.npz" \
        "PG8=$source_root/field/pg8/31/best.npz" "Transfer=$source_root/fleet/pg8/31/best.npz" greedy
      BACKEND=cpu ./mcs-docker -m mcs.deployment "$output/$1-$map"
    done ;;
  holdout)
    for map in 1 2 3; do
      for mode in central connected; do
        evaluate_mcs "new-$map-$mode" --staging "$mode" --seed 772049 \
          --drones 4 --cars 4 --pd --charging --radio scheduled --road --road-map "$map" \
          --policies "MAPPO=$source_root/field/mappo/31/best.npz" "PG8=$source_root/field/pg8/31/best.npz"
      done
    done ;;
  replay)
    evaluate_mcs replay --replay --policies "MAPPO=$kaist/mappo/31/best.npz" greedy \
       "MA-BPTT=$kaist/mabptt/31/best.npz" "IPPO=$kaist/ippo/31/best.npz" random ;;
  all) for suite in main stress road sf radio hybrid replay fleet field staged area holdout a2c; do "$0" "$suite"; done ;;
  *) echo 'Use main, stress, road, sf, radio, hybrid, replay, fleet, field, staged, area, holdout, a2c or all' >&2; exit 2 ;;
esac
