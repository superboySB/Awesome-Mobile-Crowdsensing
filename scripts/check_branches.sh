#!/usr/bin/env bash
# Verify the published, pinned experiments without switching the caller's working tree.
set -euo pipefail
cd "$(dirname "$0")/.."
target=${1:-all}
base=${CHECK_ROOT:-runs/branch-checks}
mkdir -p "$base"
count=0
while IFS=$'\t' read -r branch revision suite; do
  if [[ $target != all && $target != "$branch" ]]; then continue; fi
  if ! git cat-file -e "$revision^{commit}" 2>/dev/null; then
    git fetch -q origin "$branch"
    git cat-file -e "$revision^{commit}"
  fi
  directory=$(mktemp -d "$base/$branch.XXXXXX")
  printf '\n%s  %s  %s\n' "$branch" "$revision" "$directory"
  git archive --format=tar "$revision" | tar -x -C "$directory"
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
  ) </dev/null
  count=$((count + 1))
done < scripts/branches.tsv
if (( !count )); then echo "Unknown experiment $target" >&2; exit 2; fi
echo "Verified $count experiment snapshots"
