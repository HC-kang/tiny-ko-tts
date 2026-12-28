# 재현 방법

Apple Silicon Mac에서 돌린 순서다. 학습과 음성 생성은 MPS와 MLX를 쓴다. 모든 명령은 저장소 폴더에서 실행한다.

## 준비

```sh
uv sync --group train
bash scripts/fetch-models.sh        # 교사 모델 2개, 정렬 모델, 받아쓰기 모델
```

모델은 저장소의 `.hf` 폴더에 받는다. 리비전은 스크립트에 고정돼 있다.

GPU 작업은 `scripts/gpu.py`를 거친다. 한 번에 하나만 돌고, 기록은 `logs/`에 남는다. 아래의 `GPU`는 `.venv/bin/python scripts/gpu.py --name <이름> --`를 줄여 쓴 것이다.

## 목소리

```sh
GPU .venv/bin/python scripts/voices.py design --seeds 3
GPU .venv/bin/python scripts/voices.py clone --picks '{"C": 0, "E": 2, "H": 2}'
.venv/bin/python scripts/voices.py pick --picks '{"C": 0, "E": 2, "H": 2}' --extend '{"C": [["<C로 읽은 음성>", "<읽은 글>"]]}'
```

C의 뒤에 붙인 음성은 처음 만든 학습 음성 가운데 하나다(문장 id `qw-d3d24ab16b0d`). 무작위 생성이므로 같은 소리가 다시 나오지 않는다. 새로 만들 때는 읽는 도중 목소리가 바뀌는지 `qc.py`의 「목소리 옮겨 감」 수로 확인한다.

## 문장

`data/sentences/`의 파일은 다시 만들지 않는다. 만든 과정과 버린 수는 [data.md](data.md)에 있다. 의료와 상담 문장은 `scripts/sentences_clinic.py`의 `write`, `build --dry`, `write --missing`, `score`, `build`로 더했다.

## 학습 자료

```sh
GPU sh scripts/teach.sh pilot       # 파일럿 1,300문장. 전부 만들 때는 full
sh scripts/dataset.sh pilot         # 거르기, 다시 읽히기, 음향 특징, 정렬. 결과는 data/pilot/annotations
.venv/bin/python scripts/alignment_page.py page --annotations data/pilot/annotations
GPU env PYTHONPATH=scripts .venv/bin/python scripts/alignment_page.py cuts --annotations data/pilot/annotations --per-voice 14
```

`teach.sh`와 `dataset.sh`는 중단하면 같은 명령으로 이어간다.

## 학습

```sh
GPU .venv/bin/python -m tiny_ko_tts.train --config config.json \
  --train data/pilot/annotations/train.jsonl --validation data/pilot/annotations/validation.jsonl --output runs/pilot \
  --steps 20000 --batch-frames 4800 --pad-multiple 32 --reuse-wave-gradient --keep-every 4000 --stop-file runs/pilot.stop
```

검증하고 내보내는 가중치는 최근 스텝의 평균이다(`--average`, 기본 0.999). 평균을 쓰지 않으면 저장한 시점에 따라 말 길이가 몇 퍼센트씩 달라진다.

`runs/pilot.stop` 파일을 만들면 저장하고 멈춘다. 파일을 치우고 `--resume runs/pilot/last.pt`를 붙이면 이어간다.

오래 걸리는 학습은 `sh scripts/train.sh <이름> <학습 옵션>`으로 돌린다. 끊기면 `runs/<이름>/last.pt`에서 스스로 이어 간다.

본 학습은 20,000스텝씩 끊어 돌리고, 구간마다 과적합과 받아쓰기를 검증 문장으로 잰다. 학습 자료는 `teach.sh full`, `dataset.sh full`로 만든다.

```sh
sh scripts/segment.sh 20000         # 다음은 40000, 60000, ... 앞 구간에서 그대로 이어진다
PYTHONPATH=scripts .venv/bin/python scripts/segment_page.py --steps 20000 40000 --output listen/segments.html
```

이어 갈지는 검증 문장의 길이 손실, 음높이 오차, 멜로 정한다. 2% 넘게 좋아진 것이 하나도 없으면 멈춘다. 80,000스텝에서 멈췄고, 그 체크포인트를 쓴다. 평가 문장은 고른 체크포인트에만 쓴다.

## 브라우저 데모

```sh
gzip -9 -n -c models/tiny-ko-tts-int8.onnx > web/assets/tiny-ko-tts-int8.onnx.gz
python3 -m http.server 8799 --directory web
```

`web/js/tables.js`는 파이썬의 정규식과 사전을 뽑은 파일이다. 발음 규칙이나 사전을 고치면 다시 만들고, 두 쪽의 결과가 같은지 본다. 규칙의 흐름은 `web/js/frontend.js`에 따로 적혀 있으므로 함께 고친다.

```sh
PYTHONPATH=src .venv/bin/python scripts/web_tables.py > web/js/tables.js
PYTHONPATH=src .venv/bin/python scripts/web_parity.py data/sentences/*.jsonl --fuzz 60000
```

GitHub Pages에는 `.github/workflows/pages.yml`이 올린다. 모델은 릴리스에서 받아 함께 싣는다.

## 변환과 평가

```sh
sh scripts/assess.sh runs/pilot/inference.pt pilot "int8 fp32" data/pilot/annotations/validation.jsonl
PYTHONPATH=scripts .venv/bin/python scripts/evaluate.py speed --names ours:runs/onnx/pilot-int8.onnx@C
.venv/bin/python scripts/compare_int8.py --fp32 runs/onnx/pilot-fp32.onnx --int8 runs/onnx/pilot-int8.onnx
```

최종 모델은 아래로 만들고 쟀다. `models/tiny-ko-tts-int8.onnx`는 `runs/onnx/full-80000-int8.onnx`의 사본이다.

```sh
sh scripts/assess.sh runs/full/inference-00080000.pt full-80000 "int8 fp32" data/full/annotations/validation.jsonl
.venv/bin/python scripts/listen_page.py blind --count 18 --output listen/blind.html --systems teacher-C,teacher-E,teacher-H=교사 \
  full-80000-int8-C,full-80000-int8-E,full-80000-int8-H="tiny-ko-tts INT8"
```

`assess.sh`는 먼저 `tiny_ko_tts.calibrate`로 말 길이를 맞춘다. 길이 예측기는 평균보다 짧게 치우치므로, 검증 음성의 길이 합과 같아지는 배율을 목소리마다 하나씩 구해 넣는다. 평가 문장은 쓰지 않는다.

모든 모델은 숫자와 영어를 한글로 푼 같은 평가 문장 160개를 읽는다. 소리는 Whisper large-v3-turbo로 받아쓰고, 양쪽을 발음으로 바꿔 음절 오류율을 잰다.
