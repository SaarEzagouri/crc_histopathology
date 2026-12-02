#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPOSITORY_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPOSITORY_ROOT}"
BOOTSTRAP_STARTED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
BOOTSTRAP_STARTED_SECONDS="$(date +%s)"

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi is required on the Brev GPU instance." >&2
  exit 2
fi
nvidia-smi

if ! command -v uv >/dev/null 2>&1; then
  python3 -m pip install --user uv
  export PATH="${HOME}/.local/bin:${PATH}"
fi

if ! command -v tmux >/dev/null 2>&1; then
  sudo apt-get update
  sudo apt-get install -y tmux
fi

if ! command -v brev >/dev/null 2>&1; then
  curl -fsSL \
    https://raw.githubusercontent.com/brevdev/brev-cli/main/bin/install-latest.sh \
    | bash
  export PATH="${HOME}/.local/bin:${PATH}"
fi

if ! command -v tmux >/dev/null 2>&1; then
  echo "tmux installation was not available after bootstrap." >&2
  exit 2
fi
if ! command -v brev >/dev/null 2>&1; then
  echo "Brev CLI installation was not available after bootstrap." >&2
  exit 2
fi

export UV_LINK_MODE="${UV_LINK_MODE:-copy}"
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements/brev-pilot.txt
uv pip install --python .venv/bin/python --no-deps -e .

mkdir -p reports/brev_pilot
uv pip freeze --python .venv/bin/python \
  > reports/brev_pilot/requirements-frozen.txt
.venv/bin/python -c \
  'import torch; assert torch.cuda.is_available(); assert torch.cuda.is_bf16_supported(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'

echo "Environment ready: ${REPOSITORY_ROOT}/.venv"
BOOTSTRAP_COMPLETED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
BOOTSTRAP_COMPLETED_SECONDS="$(date +%s)"
cat > reports/brev_pilot/bootstrap_timing.json <<EOF
{
  "started_at": "${BOOTSTRAP_STARTED_AT}",
  "completed_at": "${BOOTSTRAP_COMPLETED_AT}",
  "elapsed_seconds": $((BOOTSTRAP_COMPLETED_SECONDS - BOOTSTRAP_STARTED_SECONDS))
}
EOF
