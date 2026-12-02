#!/usr/bin/env bash
set -euo pipefail

INSTANCE="${1:-hadassah-rtxpro-bench}"
REMOTE_ARCHIVE="${2:-/home/ubuntu/brev-results.tar.gz}"
RESULTS_DIRECTORY="${3:-reports/brev_results/manual-fetch}"

mkdir -p "${RESULTS_DIRECTORY}"
brev copy "${INSTANCE}:${REMOTE_ARCHIVE}" \
  "${RESULTS_DIRECTORY}/brev-results.tar.gz"
brev copy "${INSTANCE}:${REMOTE_ARCHIVE}.sha256" \
  "${RESULTS_DIRECTORY}/brev-results.tar.gz.sha256"

(
  cd "${RESULTS_DIRECTORY}"
  expected="$(
    awk 'NR == 1 { print $1 }' brev-results.tar.gz.sha256
  )"
  actual="$(sha256sum brev-results.tar.gz | awk '{print $1}')"
  if [[ "${expected}" != "${actual}" ]]; then
    echo \
      "Checksum mismatch: expected ${expected}, received ${actual}" \
      >&2
    exit 1
  fi
  tar -xzf brev-results.tar.gz
)

echo "Verified Brev results extracted to ${RESULTS_DIRECTORY}"
echo "Review the report, then stop again with: brev stop ${INSTANCE}"
