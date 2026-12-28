#!/bin/bash
# 학습에 쓰는 공개 모델을 정해진 리비전으로 받는다. 다시 실행하면 빠진 것만 받는다.
set -euo pipefail
cd "$(dirname "$0")/.."; source scripts/env.sh
hf() { .venv/bin/hf download "$@"; }
hf mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16 --revision 7d3824abff87e49756bb0f83fb5411de75d160c4
hf mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16 --revision a6eb4f68e4b056f1215157bb696209bc82a6db48
hf kresnik/wav2vec2-large-xlsr-korean config.json model.safetensors preprocessor_config.json tokenizer_config.json vocab.json special_tokens_map.config \
  --revision 629c9a3501c10ba128bf3fa1eebb12af3be03f61
hf mlx-community/whisper-large-v3-turbo --revision a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb
