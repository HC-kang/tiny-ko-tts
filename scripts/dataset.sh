#!/bin/sh
# 교사 음성을 거르고, 음향 특징과 정렬을 만든다. 끝난 단계는 건너뛰므로 같은 명령으로 이어간다.
#   sh scripts/dataset.sh pilot      결과: data/teacher/<목소리>/*.qc.json, data/<이름>/features, data/<이름>/annotations
# GPU가 필요한 단계만 scripts/gpu.py를 거친다.
set -eu
NAME=$1
# 문장을 더 넣는 동안 멈춰 두려면 이 파일을 만든다.
[ -e "data/$NAME.hold" ] && { echo "data/$NAME.hold가 있어 시작하지 않는다"; exit 0; }
PY=.venv/bin/python
export PYTHONPATH=scripts
S=data/sentences
VOICES="C E H"

finish() {    # 목소리마다 따로, 함께 돌린다
  pids=
  for v in $VOICES; do
    n=$v
    (for split in train validation; do $PY scripts/qc.py finish --folder "data/teacher/$n" --sentences "$S/$split.jsonl" --voice "$n" --workers 5 --others $(for o in $VOICES; do [ "$o" = "$n" ] || echo "data/teacher/$o"; done); done) & pids="$pids $!"
  done
  for p in $pids; do wait "$p"; done
}

finish
for attempt in 1 2 3; do     # 버린 문장은 씨앗을 바꿔 세 번까지 다시 읽힌다
  [ -e "data/$NAME/retried-$attempt" ] && continue
  $PY scripts/gpu.py --name "retry-$NAME" -- sh -c '
    set -eu
    for v in '"$VOICES"'; do
      n=$v
      for split in train validation; do
        '$PY' scripts/teacher.py make --ids data/teacher/$n/$split.retry.json --attempt '$attempt' --reference data/voices/picked/$n.wav --sentences '$S'/$split.jsonl --output data/teacher/$n
      done
      '$PY' scripts/qc.py measure --folder data/teacher/$n --sentences '$S'/train.jsonl
    done'
  finish
  mkdir -p "data/$NAME" && touch "data/$NAME/retried-$attempt"
done

pids=
for split in train validation; do
  [ "$split" = train ] && workers=12 || workers=3
  resume=; [ -e "data/$NAME/features/$split.preparation.json" ] && resume=--resume
  $PY -m tiny_ko_tts.prepare --config config.json --split "$split" --output "data/$NAME/features" --workers $workers $resume \
    --inputs $(for v in $VOICES; do echo "data/teacher/$v/$split.jsonl"; done) & pids="$pids $!"
done
for p in $pids; do wait "$p"; done

resume=; [ -e "data/$NAME/annotations/annotations.json" ] && resume=--resume
$PY scripts/gpu.py --name "annotate-$NAME" -- $PY -m tiny_ko_tts.annotate --config config.json --features "data/$NAME/features" --output "data/$NAME/annotations" --dataset-revision "$NAME" $resume
