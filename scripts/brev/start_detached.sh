#!/usr/bin/env bash
set -euo pipefail

SESSION_NAME="${BREV_TMUX_SESSION:-crc-medgemma-pilot}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPOSITORY_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
API_KEY_FILE="${BREV_API_KEY_FILE:?BREV_API_KEY_FILE is required.}"
INSTANCE="${BREV_INSTANCE:?BREV_INSTANCE is required.}"
RUN_ID="${BREV_RUN_ID:?BREV_RUN_ID is required.}"

if tmux has-session -t "${SESSION_NAME}" 2>/dev/null; then
  echo "tmux session ${SESSION_NAME} already exists; refusing to start another run." >&2
  exit 2
fi

chmod 600 "${API_KEY_FILE}"
export PATH="${HOME}/.local/bin:${PATH}"

cleanup_failed_launch() {
  status="$?"
  if [[ "${status}" -ne 0 ]]; then
    rm -f "${API_KEY_FILE}"
  fi
}
trap cleanup_failed_launch EXIT

tmux new-session -d -s "${SESSION_NAME}" \
  -e BREV_API_KEY_FILE="${API_KEY_FILE}" \
  -e BREV_INSTANCE="${INSTANCE}" \
  -e BREV_RUN_ID="${RUN_ID}" \
  "cd '${REPOSITORY_ROOT}' && scripts/brev/run_remote_and_stop.sh"

trap - EXIT
echo "Started tmux session ${SESSION_NAME} for run ${RUN_ID}"
