#!/usr/bin/env bash
# Run the data flow or the training flow as a Job in the cluster and follow it to the end.
#
#   infra/training/run_job.sh data                    [git commit]   # CPU, a few minutes
#   infra/training/run_job.sh trial|full              [git commit]   # L4; SEED and DATASET come from the environment
#
# The Job runs the code of this repo at that commit, so it must be pushed. Needs kubectl access to the `release`
# namespace (the GitHub Actions role has exactly that). Called by data.yml and train.yml; can also be run by hand.
set -euo pipefail

MODE=${1:?usage: $0 data|trial|full [git commit]}
case "$MODE" in data) KIND=data ;; trial|full) KIND=train ;; *) echo "bad mode: $MODE" >&2; exit 2 ;; esac
GIT_COMMIT=${2:-${GITHUB_SHA:-$(git rev-parse HEAD)}}
SEED=${SEED:-42}
DATASET=${DATASET:-latest}
[[ "$GIT_COMMIT" =~ ^[0-9a-f]{40}$ ]] || { echo "bad commit: $GIT_COMMIT" >&2; exit 2; }
[[ "$SEED" =~ ^[0-9]{1,6}$ ]] || { echo "bad seed: $SEED" >&2; exit 2; }
[[ "$DATASET" =~ ^(latest|[a-z0-9]{1,20}-v[0-9]{1,5})$ ]] || { echo "bad dataset version: $DATASET" >&2; exit 2; }
REQUESTED_BY=$(printf '%s' "${REQUESTED_BY:-}" | tr -cd 'A-Za-z0-9._-' | cut -c1-40)
GITHUB_REPO=${GITHUB_REPOSITORY:-YouttyLe-DSAI/AIO-MLOPS-Apollo}
NAMESPACE=${RELEASE_NAMESPACE:-release}
HERE=$(cd "$(dirname "$0")" && pwd)
JOB_NAME="$KIND-$([ "$KIND" = train ] && echo "$MODE-")$(date +%s)"
export JOB_NAME NAMESPACE MODE SEED DATASET GIT_COMMIT REQUESTED_BY GITHUB_REPO

echo "::group::$MODE at ${GIT_COMMIT:0:12} (Job ${JOB_NAME})"
python3 - "$HERE/$KIND-job.yaml" <<'EOF' | kubectl -n "$NAMESPACE" apply -f -
import os, re, sys
keys = ("JOB_NAME", "NAMESPACE", "MODE", "SEED", "DATASET", "GIT_COMMIT", "REQUESTED_BY", "GITHUB_REPO")
print(re.sub(r"\$\{(%s)\}" % "|".join(keys), lambda m: os.environ[m[1]], open(sys.argv[1]).read()))
EOF
echo "::endgroup::"

# The Job's activeDeadlineSeconds ends it (status.failed) if it hangs or never gets a node.
job() { kubectl -n "$NAMESPACE" get job "$JOB_NAME" -o jsonpath="{.status.conditions[?(@.type==\"$1\")].status}"; }
until kubectl -n "$NAMESPACE" logs "job/$JOB_NAME" --tail=1 >/dev/null 2>&1; do
  [ "$(job Failed)" = True ] && { echo "::error::Job ${JOB_NAME} never started"; exit 1; }
  sleep 10
done
while [ "$(job Complete)" != True ] && [ "$(job Failed)" != True ]; do
  kubectl -n "$NAMESPACE" logs -f "job/$JOB_NAME" --since=10s 2>/dev/null || true
  sleep 10
done

LOG=$(kubectl -n "$NAMESPACE" logs "job/$JOB_NAME" 2>/dev/null || true)
SUMMARY=$(printf '%s\n' "$LOG" | sed -n '/^----- SUMMARY -----$/,/^----- END SUMMARY -----$/p' | sed '1d;$d')
[ -n "${GITHUB_STEP_SUMMARY:-}" ] && [ -n "$SUMMARY" ] && printf '%s\n' "$SUMMARY" >> "$GITHUB_STEP_SUMMARY"
if [ "$(job Complete)" = True ]; then
  printf '%s\n' "$SUMMARY"
else
  echo "::group::Last lines"; printf '%s\n' "$LOG" | tail -60; echo "::endgroup::"
  echo "::error::Job ${JOB_NAME} failed"; exit 1
fi
