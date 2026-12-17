#!/usr/bin/env bash
# Build compressed variants of the baseline on the L4 and register them in MLflow.
#
#   infra/compression/run_compress.sh all|fp16|int8|pruned|distilled[,...] [git commit]
#
# The Job runs the code of this repo at that commit, so it must be pushed. Variants whose model_version_id is
# already registered are skipped. Needs kubectl access to the `release` namespace (the GitHub Actions role has
# exactly that). Called by .github/workflows/compress.yml; can also be run by hand.
set -euo pipefail

VARIANTS=${1:?usage: $0 all|fp16|int8|pruned|distilled[,...] [git commit]}
[ "$VARIANTS" = all ] && VARIANTS=fp16,int8,pruned,distilled
[[ "$VARIANTS" =~ ^(fp16|int8|pruned|distilled)(,(fp16|int8|pruned|distilled))*$ ]] || { echo "bad variants: $VARIANTS" >&2; exit 2; }
GIT_COMMIT=${2:-${GITHUB_SHA:-$(git rev-parse HEAD)}}
[[ "$GIT_COMMIT" =~ ^[0-9a-f]{40}$ ]] || { echo "bad commit: $GIT_COMMIT" >&2; exit 2; }
REQUESTED_BY=$(printf '%s' "${REQUESTED_BY:-}" | tr -cd 'A-Za-z0-9._-' | cut -c1-40)
GITHUB_REPO=${GITHUB_REPOSITORY:-YouttyLe-DSAI/AIO-MLOPS-Apollo}
NAMESPACE=${RELEASE_NAMESPACE:-release}
TIMEOUT_S=${COMPRESS_TIMEOUT_S:-19800}
HERE=$(cd "$(dirname "$0")" && pwd)
JOB_NAME="compress-$(printf '%s' "$VARIANTS" | tr ',' '-')-$(date +%s)"
export JOB_NAME NAMESPACE VARIANTS GIT_COMMIT REQUESTED_BY GITHUB_REPO

echo "::group::Compress ${VARIANTS} at ${GIT_COMMIT:0:12} (Job ${JOB_NAME})"
python3 - "$HERE/compress-job.yaml" <<'EOF' | kubectl -n "$NAMESPACE" apply -f -
import os, re, sys
keys = ("JOB_NAME", "NAMESPACE", "VARIANTS", "GIT_COMMIT", "REQUESTED_BY", "GITHUB_REPO")
print(re.sub(r"\$\{(%s)\}" % "|".join(keys), lambda m: os.environ[m[1]], open(sys.argv[1]).read()))
EOF
echo "::endgroup::"

# Stream the Job's progress lines (GPU node scale-up and the image pull come first).
deadline=$(( $(date +%s) + TIMEOUT_S ))
until kubectl -n "$NAMESPACE" logs "job/$JOB_NAME" --tail=1 >/dev/null 2>&1; do
  [ "$(date +%s)" -ge "$deadline" ] && { echo "::error::the compress pod never started"; exit 1; }
  sleep 10
done
while :; do
  kubectl -n "$NAMESPACE" logs -f "job/$JOB_NAME" --pod-running-timeout=20m --since=15s 2>/dev/null || true
  succeeded=$(kubectl -n "$NAMESPACE" get job "$JOB_NAME" -o jsonpath='{.status.succeeded}')
  failed=$(kubectl -n "$NAMESPACE" get job "$JOB_NAME" -o jsonpath='{.status.failed}')
  [ "${succeeded:-0}" -ge 1 ] || [ "${failed:-0}" -ge 1 ] && break
  [ "$(date +%s)" -ge "$deadline" ] && break
  sleep 10
done

LOG=$(kubectl -n "$NAMESPACE" logs "job/$JOB_NAME")
SUMMARY=$(printf '%s\n' "$LOG" | sed -n '/^----- SUMMARY -----$/,/^----- END SUMMARY -----$/p' | sed '1d;$d')
[ -n "${GITHUB_STEP_SUMMARY:-}" ] && [ -n "$SUMMARY" ] && printf '%s\n' "$SUMMARY" >> "$GITHUB_STEP_SUMMARY"
if [ "${succeeded:-0}" -ge 1 ]; then
  printf '%s\n' "$SUMMARY"
else
  echo "::group::Last lines"; printf '%s\n' "$LOG" | tail -60; echo "::endgroup::"
  echo "::error::compress Job ${JOB_NAME} failed or timed out"; exit 1
fi
