#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPOSITORY_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPOSITORY_ROOT}"

RESULT_ARCHIVE="${BREV_RESULT_ARCHIVE:-/home/ubuntu/brev-results.tar.gz}"
PIPELINE_STARTED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
BREV_RUN_ID="${BREV_RUN_ID:-${PIPELINE_STARTED_AT}-$$}"
mkdir -p reports/brev_pilot
rm -f "${RESULT_ARCHIVE}.done" "${RESULT_ARCHIVE}.sha256"
nvidia-smi -q -x > reports/brev_pilot/gpu_health_start.xml || true
(dmesg --color=never 2>/dev/null | grep -E 'Xid|NVRM') \
  > reports/brev_pilot/kernel_gpu_events_start.txt || true
cat > reports/brev_pilot/pipeline_timing.json <<EOF
{
  "started_at": "${PIPELINE_STARTED_AT}",
  "instance": "hadassah-rtxpro-bench",
  "hourly_rate_usd": ${BREV_HOURLY_RATE:-29},
  "instance_billing_started_at": "${BREV_INSTANCE_STARTED_AT:-}"
}
EOF

finalize_results() {
  pipeline_exit_code="$1"
  trap - EXIT
  set +e
  mkdir -p reports/brev_pilot
  cat > reports/brev_pilot/completion.txt <<EOF
pipeline_started_at=$PIPELINE_STARTED_AT
pipeline_completed_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)
pipeline_exit_code=$pipeline_exit_code
run_id=$BREV_RUN_ID
result_archive=$RESULT_ARCHIVE
EOF

  archive_temporary="${RESULT_ARCHIVE}.partial"
  rm -f "${archive_temporary}" "${RESULT_ARCHIVE}.done"
  tar -czf "${archive_temporary}" reports/brev_pilot
  archive_status=$?
  if [[ "${archive_status}" -eq 0 ]]; then
    mv -f "${archive_temporary}" "${RESULT_ARCHIVE}"
    sha256sum "${RESULT_ARCHIVE}" > "${RESULT_ARCHIVE}.sha256"
    printf 'run_id=%s\n' "${BREV_RUN_ID}" \
      > "${RESULT_ARCHIVE}.done"
  else
    echo "Failed to archive Brev results; instance must not be stopped." >&2
  fi
  exit "${pipeline_exit_code}"
}
trap 'finalize_results $?' EXIT

export HF_HOME="${HF_HOME:-${REPOSITORY_ROOT}/cache/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

.venv/bin/crc-medgemma-preflight \
  --repository-root "${REPOSITORY_ROOT}" \
  --dataset data/preprocessed/medgemma_sft/english/dataset \
  --dataset data/preprocessed/medgemma_sft/hebrew/dataset \
  --output reports/brev_pilot/preflight.json

PILOT_STATUS=0
.venv/bin/crc-medgemma-pilot \
  --repository-root "${REPOSITORY_ROOT}" \
  --config experiments/medgemma_brev/pilot_config.json \
  --results-dir reports/brev_pilot \
  --max-workers 4 \
  --gpu-indices 0,1,2,3 || PILOT_STATUS=$?

EVALUATION_STATUS=0
.venv/bin/crc-medgemma-evaluate-matrix \
  --repository-root "${REPOSITORY_ROOT}" \
  --config experiments/medgemma_brev/pilot_config.json \
  --results-dir reports/brev_pilot \
  --max-workers 4 \
  --gpu-indices 0,1,2,3 || EVALUATION_STATUS=$?

REPORT_ARGS=(
  --results-dir reports/brev_pilot
  --output reports/brev_pilot/technical_report.md
  --dataset-summary data/preprocessed/medgemma_sft/build_summary.json
  --planned-epochs 1
)
REPORT_ARGS+=(--hourly-rate "${BREV_HOURLY_RATE:-29}")
if [[ -n "${BREV_STORAGE_RATE_GIB_MONTH:-}" ]]; then
  REPORT_ARGS+=(
    --storage-rate-per-gib-month "${BREV_STORAGE_RATE_GIB_MONTH}"
  )
fi
if [[ -f reports/brev_pilot/pipeline_timing.json ]]; then
  PIPELINE_COMPLETED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  PIPELINE_COMPLETED_SECONDS="$(date +%s)"
  PIPELINE_STARTED_SECONDS="$(
    date -u -d "${PIPELINE_STARTED_AT}" +%s
  )"
  sed -i '$d' reports/brev_pilot/pipeline_timing.json
  cat >> reports/brev_pilot/pipeline_timing.json <<EOF
  ,"completed_at": "${PIPELINE_COMPLETED_AT}",
  "elapsed_seconds": $((PIPELINE_COMPLETED_SECONDS - PIPELINE_STARTED_SECONDS))
}
EOF
fi

nvidia-smi -q -x > reports/brev_pilot/gpu_health_end.xml || true
(dmesg --color=never 2>/dev/null | grep -E 'Xid|NVRM') \
  > reports/brev_pilot/kernel_gpu_events_end.txt || true
.venv/bin/crc-medgemma-report "${REPORT_ARGS[@]}"

echo "Review reports/brev_pilot/technical_report.md and all eight conditions."
if [[ "${PILOT_STATUS}" -ne 0 || "${EVALUATION_STATUS}" -ne 0 ]]; then
  echo "Pilot or evaluation is incomplete; inspect the blocked/failed artifacts." >&2
  exit 1
fi
