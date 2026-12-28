#!/bin/sh
# 본 학습을 정한 스텝까지 돌리고, 과적합과 받아쓰기를 검증 문장으로 잰다.
#   sh scripts/segment.sh 20000      다음 구간은 40000, 60000, ... 로 같은 명령을 쓴다. 앞 구간에서 그대로 이어진다.
# 끝난 단계는 건너뛴다. 결과: runs/full, runs/full/overfit.jsonl, runs/validation/scores.json, runs/validation-clinic/scores.json(의료와 숫자)
set -eu
STEPS=$1 NAME=${2:-full}
PY=.venv/bin/python
D=data/$NAME/annotations
STEP=$(printf %08d "$STEPS")
[ -e "runs/$NAME/step-$STEP.pt" ] || sh scripts/train.sh "$NAME" --config config.json --train "$D/train.jsonl" --validation "$D/validation.jsonl" \
  --steps "$STEPS" --batch-frames 9000 --max-batch 32 --pad-multiple 32 --reuse-wave-gradient --gan-start 8000 \
  --save-every 1000 --keep-every 5000 --log-every 50 --validation-size 192
[ -e "runs/$NAME/step-$STEP.pt" ] || { echo "$STEPS 스텝에 닿지 않고 멈췄다"; exit 3; }
$PY scripts/gpu.py --name "overfit-$NAME" -- env PYTHONPATH=scripts $PY scripts/overfit.py --run "runs/$NAME" --annotations "$D"
cp "runs/$NAME/inference.pt" "runs/$NAME/inference-$STEP.pt"
SETS="data/sentences/validation.jsonl=runs/validation data/sentences/validation-clinic.jsonl=runs/validation-clinic" \
  sh scripts/assess.sh "runs/$NAME/inference-$STEP.pt" "$NAME-$STEPS" int8 "$D/validation.jsonl"
