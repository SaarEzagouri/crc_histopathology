#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPOSITORY_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPOSITORY_ROOT}"

: "${HF_TOKEN:?Set HF_TOKEN to a Hugging Face token with accepted MedGemma access.}"
export HF_HOME="${HF_HOME:-${REPOSITORY_ROOT}/cache/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export HF_HUB_ENABLE_HF_TRANSFER=1

.venv/bin/crc-medgemma-prefetch \
  --config experiments/medgemma_brev/pilot_config.json \
  --output reports/brev_pilot/model_downloads.json
