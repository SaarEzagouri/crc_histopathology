#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPOSITORY_ROOT="${1:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
OUTPUT_DIRECTORY="${2:-$(pwd)/brev-transfer}"
REPOSITORY_ROOT="$(cd "${REPOSITORY_ROOT}" && pwd)"
STARTED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
STARTED_SECONDS="$(date +%s)"
mkdir -p "${OUTPUT_DIRECTORY}"
OUTPUT_DIRECTORY="$(cd "${OUTPUT_DIRECTORY}" && pwd)"

rm -f \
  "${OUTPUT_DIRECTORY}/crc-medgemma-code.tar.gz" \
  "${OUTPUT_DIRECTORY}/medgemma-sft-english.tar.gz" \
  "${OUTPUT_DIRECTORY}/medgemma-sft-hebrew.tar.gz" \
  "${OUTPUT_DIRECTORY}/SHA256SUMS"

tar -czf "${OUTPUT_DIRECTORY}/crc-medgemma-code.tar.gz" \
  -C "${REPOSITORY_ROOT}" \
  pyproject.toml \
  README.md \
  src \
  requirements \
  experiments \
  scripts \
  data/preprocessed/medgemma_sft/build_summary.json

tar -czf "${OUTPUT_DIRECTORY}/medgemma-sft-english.tar.gz" \
  -C "${REPOSITORY_ROOT}/data/preprocessed/medgemma_sft" \
  english

tar -czf "${OUTPUT_DIRECTORY}/medgemma-sft-hebrew.tar.gz" \
  -C "${REPOSITORY_ROOT}/data/preprocessed/medgemma_sft" \
  hebrew

(
  cd "${OUTPUT_DIRECTORY}"
  sha256sum ./*.tar.gz > SHA256SUMS
  du -h ./*.tar.gz SHA256SUMS
  cat > package_timing.json <<EOF
{
  "started_at": "${STARTED_AT}",
  "completed_at": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "elapsed_seconds": $(( $(date +%s) - STARTED_SECONDS )),
  "archive_bytes": $(
    find . -maxdepth 1 -name '*.tar.gz' -printf '%s\n' |
      awk '{sum += $1} END {print sum + 0}'
  )
}
EOF
)

echo "Transfer directory: ${OUTPUT_DIRECTORY}"
