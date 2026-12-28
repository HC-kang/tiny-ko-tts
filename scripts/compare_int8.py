"""FP32와 INT8 ONNX가 낸 소리를 견준다.

    .venv/bin/python scripts/compare_int8.py --fp32 runs/onnx/full-20000-fp32.onnx --int8 runs/onnx/full-20000-int8.onnx

모델은 잡음을 매번 새로 만들므로 FP32로 두 번 합성해도 소리가 다르다. 그 차이를 바닥값으로 함께 적는다.
두 값 모두 시간을 맞춘(DTW) 뒤, 말하는 프레임의 80칸 로그 멜 차이(dB)를 평균한 것이다. 길이 차이의 단위는 프레임(10.67 ms)이다.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import librosa
import numpy as np

from tiny_ko_tts.onnx_infer import Synthesizer

HOP, RATE = 256, 24000


def mel(wave):
    return librosa.power_to_db(librosa.feature.melspectrogram(y=wave, sr=RATE, n_fft=1024, hop_length=HOP, n_mels=80), amin=1e-8, top_db=None)


def distance(a, b):
    a, b = mel(a), mel(b)
    loud = a.mean(0) > a.mean(0).max() - 40
    _, path = librosa.sequence.dtw(a, b, metric="euclidean")
    path = path[loud[path[:, 0]]]
    return float(np.abs(a[:, path[:, 0]] - b[:, path[:, 1]]).mean())


def one(job):
    fp32, int8, voice, texts = job
    full, small = Synthesizer(fp32, 1), Synthesizer(int8, 1)
    lengths, floor, changed = [], [], []
    for text in texts:
        a, again, b = full.speak(text, voice), full.speak(text, voice), small.speak(text, voice)
        lengths.append((len(b) - len(a)) / HOP)
        floor.append(distance(a, again))
        changed.append(distance(a, b))
    lengths = np.array(lengths)
    return {"voice": voice, "sentences": len(texts), "mel_db_fp32_twice": round(float(np.mean(floor)), 2), "mel_db_int8": round(float(np.mean(changed)), 2),
            "length_frames_mean": round(float(lengths.mean()), 2), "length_frames_abs_mean": round(float(np.abs(lengths).mean()), 2), "length_frames_max": float(np.abs(lengths).max())}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fp32", type=Path, required=True)
    p.add_argument("--int8", type=Path, required=True)
    p.add_argument("--sentences", type=Path, default=Path("data/sentences/test.jsonl"))
    p.add_argument("--count", type=int, default=40)
    a = p.parse_args()
    texts = [json.loads(line)["spoken"] for line in a.sentences.read_text(encoding="utf-8").split("\n") if line.strip()][:a.count]
    voices = Synthesizer(a.fp32, 1).voices
    with ProcessPoolExecutor(len(voices)) as pool:
        for row in pool.map(one, [(a.fp32, a.int8, v, texts) for v in voices]):
            print(json.dumps(row, ensure_ascii=False))
