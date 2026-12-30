#!/usr/bin/env bash
# Check immutable Git snapshots in fresh locations. Never switch the caller's tree.
set -euo pipefail
cd "$(dirname "$0")/.."
export BACKEND=cpu
target=${1:-all}
base=${CHECK_ROOT:-runs/branch-checks}
jobs=${CHECK_JOBS:-1}
if [[ ! $jobs =~ ^[1-9][0-9]*$ ]]; then echo "CHECK_JOBS must be a positive integer" >&2; exit 2; fi
mkdir -p "$base"
session=$(mktemp -d "$base/session.XXXXXXXX")
printf 'Snapshot directory %s\n' "$session"

check_snapshot() {
  local branch=$1 revision=$2 suite=$3 directory=$session/$1
  mkdir -p "$directory"
  printf '\n%s  %s  %s\n' "$branch" "$revision" "$directory"
  git archive --format=tar "$revision" | tar -x -C "$directory"
  # The simulator and learner must agree with the base. Task policies, task
  # data and their recordings are checked separately below.
  for file in mcs/{__main__,atlas,tracks,data,deployment,episode,learn,mixed,policy,radio,recording,replay,report,rllib_env,train,world}.py \
      mcs/maps/* datasets/Sanfrancisco/{build_streets.py,streets.csv.gz,streets.npz} \
      docker/atlas/{Dockerfile,build.py} scripts/build_atlas.sh docs/{maps,sf-roads}.md; do
    cmp "$file" "$directory/$file"
  done
  (
    cd "$directory"
    test -s docs/reproduce.md
    case "$branch" in
      jax-hi-madrl) ./hi-fetch ;;
      jax-human-drone-sc) ./human-drone fetch ;;
      jax-gcrl-min-aoi) ./fetch-traces ;;
      jax-madrl-posvcs) ./posvcs fetch ;;
      jax-drl-ucs-aoi-threshold) ./threshold fetch ;;
    esac
    read -r -a paths <<< "$suite"
    ./mcs-docker -m pytest -q -p no:cacheprovider "${paths[@]}"
    ./mcs-docker -m mcs.verify
    if [[ $branch == jax-drl-ucs-aoi-threshold ]]; then
      ./replay-task --city sf runs/replay-sf
      ./mcs-docker -m mcs.verify --city sf
      ./mcs-docker -m mcs.recording "$branch" --variant sf \
        --regenerated runs/replay-sf >runs/recording-sf.json
    fi
    ./replay-task runs/replay-check
    ./mcs-docker -m mcs.recording "$branch" --regenerated runs/replay-check >runs/recording-check.json
  ) </dev/null
}

# Resolve missing refs in the parent so parallel workers never race on FETCH_HEAD.
workers=()
failed=0
count=0
wait_for_batch() {
  local pid
  for pid in "${workers[@]}"; do
    wait "$pid" || failed=1
  done
  workers=()
}
while IFS=$'\t' read -r branch revision suite; do
  if [[ $target != all && $target != "$branch" ]]; then continue; fi
  if ! git cat-file -e "$revision^{commit}" 2>/dev/null; then
    git fetch -q origin "$branch"
    git cat-file -e "$revision^{commit}"
  fi
  check_snapshot "$branch" "$revision" "$suite" </dev/null &
  workers+=("$!")
  if (( ${#workers[@]} >= jobs )); then wait_for_batch; fi
  count=$((count + 1))
done < scripts/branches.tsv
wait_for_batch
if (( failed )); then echo "One or more snapshots failed in $session" >&2; exit 1; fi
if (( !count )); then echo "Unknown experiment $target" >&2; exit 2; fi
args=()
if [[ ${EXPORT_INDEX:-0} == 1 ]]; then args+=(--export); fi
docker run --rm --user "$(id -u):$(id -g)" --network none --read-only --tmpfs /tmp \
  -v "$PWD:/work:ro" -v "$(realpath "$session"):/check" -w /work \
  --entrypoint python "${MCS_IMAGE:-mcs-jax:cpu}" -m scripts.verify_recordings /check \
  --branch "$target" "${args[@]}"
printf 'Open %s/index.html\n' "$session"
