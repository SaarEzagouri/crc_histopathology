#!/usr/bin/env bash
set -euo pipefail

ARCHIVE_DIR="${1:-${HOME}/brev-transfer}"
DESTINATION="${2:-${HOME}/crc_histopathology}"
STARTED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
STARTED_SECONDS="$(date +%s)"

mkdir -p "${DESTINATION}"
cd "${ARCHIVE_DIR}"
sha256sum --check SHA256SUMS

tar -xzf crc-medgemma-code.tar.gz -C "${DESTINATION}"
mkdir -p "${DESTINATION}/data/preprocessed/medgemma_sft"
tar -xzf medgemma-sft-english.tar.gz \
  -C "${DESTINATION}/data/preprocessed/medgemma_sft"
tar -xzf medgemma-sft-hebrew.tar.gz \
  -C "${DESTINATION}/data/preprocessed/medgemma_sft"

du -sh \
  "${DESTINATION}/src" \
  "${DESTINATION}/data/preprocessed/medgemma_sft/english" \
  "${DESTINATION}/data/preprocessed/medgemma_sft/hebrew"

echo "Extracted repository: ${DESTINATION}"
echo "Keep archives until crc-medgemma-preflight passes."

mkdir -p "${DESTINATION}/reports/brev_pilot"
cat > "${DESTINATION}/reports/brev_pilot/unpack_timing.json" <<EOF
{
  "started_at": "${STARTED_AT}",
  "completed_at": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "elapsed_seconds": $(( $(date +%s) - STARTED_SECONDS ))
}
EOF
