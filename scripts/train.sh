#!/bin/sh
# 학습을 돌리고, 끊기면 마지막 체크포인트에서 스스로 이어 간다.
#   sh scripts/train.sh <이름> <학습 옵션...>     결과: runs/<이름>
# last.pt가 있으면 이어서 시작한다. 실패하면 다시 시도하되, 체크포인트가 나아가지 않은 채로 세 번 끊기면 멈춘다.
# 멈추려면 runs/<이름>.stop 파일을 만든다. 하던 스텝을 끝내고 저장한 뒤 끝난다. 이어 가려면 그 파일을 치우고 같은 명령을 쓴다.
set -u
NAME=$1; shift
OUT=${RUNS:-runs}/$NAME
PY=.venv/bin/python
saved() { [ -e "$OUT/last.pt" ] && $PY -c 'import sys, torch; print(torch.load(sys.argv[1], map_location="cpu", mmap=True, weights_only=True)["step"])' "$OUT/last.pt" || echo 0; }
stuck=0
while :; do
  before=$(saved)
  resume=; [ -e "$OUT/last.pt" ] && resume="--resume $OUT/last.pt"
  # NO_GPU=1은 시험용이다. GPU 순서를 기다리지 않는다.
  if [ -n "${NO_GPU:-}" ]; then
    $PY -m tiny_ko_tts.train --output "$OUT" --stop-file "$OUT.stop" $resume "$@"
  else
    $PY scripts/gpu.py --name "train-$NAME" -- $PY -m tiny_ko_tts.train --output "$OUT" --stop-file "$OUT.stop" $resume "$@"
  fi
  code=$?
  [ "$code" -eq 0 ] && exit 0
  after=$(saved)
  echo "$(date '+%F %T') 학습이 코드 ${code}로 끊겼다. 저장된 스텝 $before -> $after"
  [ "$after" -gt "$before" ] && stuck=0 || stuck=$((stuck + 1))
  [ "$stuck" -ge 3 ] && { echo "세 번 나아가지 못해 멈춘다"; exit "$code"; }
  sleep "${WAIT:-60}"
done
