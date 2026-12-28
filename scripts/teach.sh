#!/bin/sh
# 고른 목소리들로 문장을 읽히고 잰다. 끝난 문장은 건너뛰므로 같은 명령으로 이어간다.
#   .venv/bin/python scripts/gpu.py --name teach -- sh scripts/teach.sh pilot
# 첫 인자: pilot(학습 문장 앞쪽의 파일럿 묶음) 또는 full(학습 문장 전부)
set -eu
PY=.venv/bin/python
export PYTHONPATH=scripts
# 기준 음성은 data/voices/picked/<목소리>.wav다(scripts/voices.py pick).
VOICES="C E H"
case "$1" in pilot) ONLY=--pilot ;; full) ONLY= ;; *) echo "pilot 또는 full" >&2; exit 2 ;; esac
for v in $VOICES; do
  name=$v ref=data/voices/picked/$v.wav
  $PY scripts/teacher.py make $ONLY --reference "$ref" --sentences data/sentences/train.jsonl --output "data/teacher/$name"
  $PY scripts/teacher.py make --reference "$ref" --sentences data/sentences/validation.jsonl --output "data/teacher/$name"
  # 평가 문장은 학습 폴더와 섞이지 않게 따로 둔다.
  for set in test=runs/eval test-clinic=runs/eval-clinic; do
    out=${set#*=}
    [ -e "$out/teacher-$name/.done" ] || { $PY scripts/evaluate.py synth --sentences "data/sentences/${set%%=*}.jsonl" --output "$out" --name "teacher-$name" --system "teacher:$ref" && touch "$out/teacher-$name/.done"; }
  done
done
for v in $VOICES; do
  $PY scripts/qc.py measure --folder "data/teacher/$v" --sentences data/sentences/train.jsonl
done
