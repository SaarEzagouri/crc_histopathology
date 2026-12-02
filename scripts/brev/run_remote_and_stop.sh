#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPOSITORY_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
INSTANCE="${BREV_INSTANCE:?BREV_INSTANCE is required.}"
RUN_ID="${BREV_RUN_ID:?BREV_RUN_ID is required.}"
ARCHIVE="${BREV_RESULT_ARCHIVE:-/home/ubuntu/brev-results.tar.gz}"
API_KEY_FILE="${BREV_API_KEY_FILE:?BREV_API_KEY_FILE is required.}"
cd "${REPOSITORY_ROOT}"
export PATH="${HOME}/.local/bin:${PATH}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

chmod 600 "${API_KEY_FILE}"
export BREV_API_KEY
BREV_API_KEY="$(cat "${API_KEY_FILE}")"
export BREV_API_KEY
rm -f "${API_KEY_FILE}"

if [[ -z "${BREV_API_KEY:-}" ]]; then
  echo "BREV_API_KEY is required for detached completion." >&2
  exit 2
fi
if [[ "${BREV_API_KEY}" != bak-* ]]; then
  echo "BREV_API_KEY must begin with bak-." >&2
  exit 2
fi

PIPELINE_STATUS=0
scripts/brev/run_pilot.sh || PIPELINE_STATUS=$?

if ! grep -Fx "run_id=${RUN_ID}" "${ARCHIVE}.done" >/dev/null 2>&1; then
  mkdir -p reports/brev_pilot
  echo \
    "Pipeline completed without a valid archive marker; instance kept running." \
    >&2
  printf '%s\n' \
    "run_id=${RUN_ID}" \
    "pipeline_status=${PIPELINE_STATUS}" \
    "stop_requested=false" \
    "failure=completion-marker-missing" \
    > reports/brev_pilot/stop_request.txt
  exit 1
fi

printf '%s\n' \
  "run_id=${RUN_ID}" \
  "pipeline_status=${PIPELINE_STATUS}" \
  "stop_requested=true" \
  "stop_requested_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
  > reports/brev_pilot/stop_request.txt

archive_temporary="${ARCHIVE}.stop-request.partial"
rm -f "${archive_temporary}"
if ! tar -czf "${archive_temporary}" reports/brev_pilot; then
  echo "Failed to add stop request to archive; instance kept running." >&2
  exit 1
fi
mv -f "${archive_temporary}" "${ARCHIVE}"
sha256sum "${ARCHIVE}" > "${ARCHIVE}.sha256"
printf 'run_id=%s\n' "${RUN_ID}" > "${ARCHIVE}.done"

if ! brev stop "${INSTANCE}"; then
  echo "brev stop ${INSTANCE} failed; instance may still be running." >&2
  printf '%s\n' \
    "run_id=${RUN_ID}" \
    "pipeline_status=${PIPELINE_STATUS}" \
    "stop_requested=true" \
    "stop_result=failed" \
    > reports/brev_pilot/stop_request.txt
  exit 1
fi

echo "Stop request accepted for ${INSTANCE}"
exit 0
