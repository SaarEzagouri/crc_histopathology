#!/usr/bin/env bash
set -euo pipefail

INSTANCE="${1:-hadassah-rtxpro-bench}"
REMOTE_REPOSITORY="${2:-/home/ubuntu/crc_histopathology}"
SESSION_NAME="${3:-crc-medgemma-pilot}"
API_KEY="${BREV_API_KEY:-}"

if [[ -z "${API_KEY}" ]]; then
  echo "BREV_API_KEY must be set in this WSL shell." >&2
  exit 2
fi
if [[ "${API_KEY}" != bak-* ]]; then
  echo "BREV_API_KEY must begin with bak-." >&2
  exit 2
fi

RUN_ID="$(cat /proc/sys/kernel/random/uuid)"
REMOTE_KEY_FILE="/home/ubuntu/.brev-api-key-${RUN_ID}"
LOCAL_KEY_FILE="$(mktemp)"
trap 'rm -f "${LOCAL_KEY_FILE}"' EXIT

printf '%s' "${API_KEY}" > "${LOCAL_KEY_FILE}"
chmod 600 "${LOCAL_KEY_FILE}"

brev copy "${LOCAL_KEY_FILE}" "${INSTANCE}:${REMOTE_KEY_FILE}"
brev exec "${INSTANCE}" "chmod 600 '${REMOTE_KEY_FILE}'"
brev exec "${INSTANCE}" \
  "cd '${REMOTE_REPOSITORY}' && \
  BREV_API_KEY_FILE='${REMOTE_KEY_FILE}' \
  BREV_RUN_ID='${RUN_ID}' \
  BREV_INSTANCE='${INSTANCE}' \
  BREV_TMUX_SESSION='${SESSION_NAME}' \
  scripts/brev/start_detached.sh"

echo "Detached Brev run started: ${RUN_ID}"
echo "tmux session: ${SESSION_NAME}"
echo "You may close VS Code Remote-SSH and shut down WSL/the local computer."
unset BREV_API_KEY
