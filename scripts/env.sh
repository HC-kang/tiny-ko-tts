# 모든 스크립트가 먼저 읽는다. 모델 캐시를 프로젝트 안에 두고 전역 설정을 건드리지 않는다.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-${(%):-%x}}")/.." && pwd)"
export HF_HOME="$ROOT/.hf" HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=0
PY="$ROOT/.venv/bin/python"
