#!/bin/sh
# 체크포인트 하나를 말 길이를 보정해 ONNX로 바꾸고 고정한 평가 문장으로 잰다.
#   sh scripts/assess.sh runs/pilot/inference.pt pilot "int8 fp32" data/pilot/annotations/validation.jsonl
# 결과: runs/onnx/<이름>.pt(보정한 체크포인트), runs/onnx/<이름>-fp32.onnx, runs/onnx/<이름>-int8.onnx, runs/eval/<이름>-{int8,fp32}-<목소리>/, runs/eval/scores.json
# 재는 문장은 SETS에 「문장 파일=결과 폴더」로 적는다. 체크포인트를 고를 때는 평가 문장을 쓰지 않고 검증 문장으로 잰다:
#   SETS="data/sentences/validation.jsonl=runs/validation data/sentences/validation-clinic.jsonl=runs/validation-clinic" sh scripts/assess.sh ...
set -eu
SETS=${SETS:-"data/sentences/test.jsonl=runs/eval data/sentences/test-clinic.jsonl=runs/eval-clinic"}
CHECKPOINT=$1 NAME=$2 KINDS=${3:-"int8 fp32"} VALIDATION=${4:-data/pilot/annotations/validation.jsonl}
PY=.venv/bin/python
export PYTHONPATH=scripts
VOICES="C E H"
mkdir -p runs/onnx
$PY -m tiny_ko_tts.calibrate --checkpoint "$CHECKPOINT" --validation "$VALIDATION" --output "runs/onnx/$NAME.pt"
$PY -m tiny_ko_tts.export --checkpoint "runs/onnx/$NAME.pt" --output "runs/onnx/$NAME-fp32.onnx"
$PY -m tiny_ko_tts.quantize --input "runs/onnx/$NAME-fp32.onnx" --output "runs/onnx/$NAME-int8.onnx"
ls -l runs/onnx/"$NAME"-*.onnx
names= pids= jobs=
for kind in $KINDS; do for v in $VOICES; do names="$names $NAME-$kind-$v"; done; done
for set in $SETS; do     # 문장 묶음은 차례로, 한 묶음의 목소리는 함께 합성한다
  pids=
  for kind in $KINDS; do
    for v in $VOICES; do
      $PY scripts/evaluate.py synth --sentences "${set%%=*}" --output "${set#*=}" --name "$NAME-$kind-$v" --system "ours:runs/onnx/$NAME-$kind.onnx@$v" & pids="$pids $!"
    done
  done
  for p in $pids; do wait "$p"; done
  jobs="$jobs $PY scripts/evaluate.py score --sentences ${set%%=*} --output ${set#*=} --names $names &&"
done
first=${SETS%% *}
$PY scripts/gpu.py --name "assess-$NAME" -- sh -c "$jobs $PY scripts/evaluate.py voices --output ${first#*=} --names $names"
