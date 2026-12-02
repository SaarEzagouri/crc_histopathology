#!/usr/bin/env bash
set -euo pipefail

INSTANCE="${1:-hadassah-rtxpro-bench}"
ARCHIVE_DIRECTORY="${2:-$(pwd)/brev-transfer}"
REMOTE_REPOSITORY="${3:-/home/ubuntu/crc_histopathology}"
REMOTE_ARCHIVE_DIRECTORY="${4:-/home/ubuntu/brev-transfer}"

ARCHIVE_DIRECTORY="$(cd "${ARCHIVE_DIRECTORY}" && pwd)"
STARTED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
STARTED_SECONDS="$(date +%s)"

brev exec "${INSTANCE}" \
  "mkdir -p '${REMOTE_ARCHIVE_DIRECTORY}' '${REMOTE_REPOSITORY}/reports/brev_pilot'"

for filename in \
  crc-medgemma-code.tar.gz \
  medgemma-sft-english.tar.gz \
  medgemma-sft-hebrew.tar.gz \
  SHA256SUMS \
  package_timing.json
do
  brev copy \
    "${ARCHIVE_DIRECTORY}/${filename}" \
    "${INSTANCE}:${REMOTE_ARCHIVE_DIRECTORY}/${filename}"
done

COMPLETED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
COMPLETED_SECONDS="$(date +%s)"
ELAPSED=$((COMPLETED_SECONDS - STARTED_SECONDS))
TOTAL_BYTES="$(
  find "${ARCHIVE_DIRECTORY}" -maxdepth 1 -type f -printf '%s\n' \
    | awk '{ sum += $1 } END { print sum + 0 }'
)"

brev exec "${INSTANCE}" \
  "cat > '${REMOTE_REPOSITORY}/reports/brev_pilot/transfer_timing.json' <<EOF
{
  \"started_at\": \"${STARTED_AT}\",
  \"completed_at\": \"${COMPLETED_AT}\",
  \"elapsed_seconds\": ${ELAPSED},
  \"bytes_transferred\": ${TOTAL_BYTES},
  \"source\": \"WSL brev copy loop\",
  \"files\": 5,
  \"local_archive_timing\": $(cat "${ARCHIVE_DIRECTORY}/package_timing.json")
}
EOF"

echo "Transferred ${TOTAL_BYTES} bytes in ${ELAPSED} seconds"
