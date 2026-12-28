"""가짜 발화 16개로 처음부터 끝까지 한 번 돌린다.

음향 특징 추출, 학습(GAN 전후), 신호로 중단, 재개, ONNX 변환, INT8 변환, torch 없는 합성까지 실제 명령을 그대로 쓴다.
교사 음성과 정렬 대신 사인파와 정해 둔 길이를 쓴다.
"""

import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import soundfile as sf

from tiny_ko_tts.config import Config
from tiny_ko_tts.onnx_infer import Synthesizer
from tiny_ko_tts.text import PHONE_IDS, VOWEL_IDS, frontend_fingerprint, tokenize
from tests.helpers import small_config

SAID = ("안녕하세요.", "방갑씀니다.", "오늘 날씨가 조아요.", "어디 가세요?", "네, 알겓씀니다.", "정말 고마워요!", "내일 다시 올께요.", "물 한 잔 주세요.")


def utterance(c, phones, pitch):
    """Vowels and voiced sounds are harmonic tones, the rest is quiet noise."""
    durations = [9 if t in VOWEL_IDS else 5 if t in PHONE_IDS else 4 for t in phones.ids]
    active = np.repeat([t in VOWEL_IDS for t in phones.ids], np.array(durations) * c.hop)
    time = np.arange(len(active)) / c.sample_rate
    tone = sum(np.sin(2 * np.pi * pitch * k * time) / k for k in range(1, 6))
    noise = np.random.default_rng(int(pitch)).standard_normal(len(active))
    return durations, (0.1 * tone * active + 0.003 * noise).astype(np.float32)


def write_corpus(root, c):
    """WAV files with a JSONL per split, prepared by the real command, and an
    annotation layer in the format of ``tiny_ko_tts.annotate``."""
    durations = {}
    for split, texts in (("train", SAID[:6]), ("validation", SAID[6:])):
        rows = []
        for i, text in enumerate(texts):
            for take, pitch in enumerate((140 + 10 * i, 230 + 10 * i)):
                name = f"{split}-{i}-{take}"
                durations[name], wave = utterance(c, tokenize(text), pitch)
                sf.write(root / f"{name}.wav", wave, c.sample_rate)
                rows.append({"id": name, "text": text, "voice_id": "ko", "audio": f"{name}.wav", "normalized_key": text})
        (root / f"{split}.source.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        run("prepare", "--inputs", root / f"{split}.source.jsonl", "--output", root / "features", "--split", split, "--config", root / "config.json")
    annotations = root / "annotations"
    annotations.mkdir()
    identity = {"test": "pipeline", "frontend": frontend_fingerprint()}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    for split in ("train", "validation"):
        with (annotations / f"{split}.jsonl").open("w", encoding="utf-8") as stream:
            for line in (root / f"features/{split}.jsonl").read_text(encoding="utf-8").splitlines():
                row, phones = json.loads(line), tokenize(json.loads(line)["text"])
                stream.write(json.dumps({
                    **{key: row[key] for key in ("id", "speaker", "text", "text_hash", "path", "frames", "provenance", "normalized_key", "acoustic")},
                    "split": split, "symbols": " ".join(phones.symbols), "tokens": phones.ids, "stress": phones.stress, "unknown": phones.unknown,
                    "durations": durations[row["id"]], "qc": {}, "frontend": frontend_fingerprint(), "annotation": fingerprint}, ensure_ascii=False) + "\n")
    (annotations / "annotations.json").write_text(json.dumps({"identity": identity, "fingerprint": fingerprint, "complete": True,
                                                              "acoustic_root": "../features"}))
    return annotations


def run(module, *arguments):
    result = subprocess.run([sys.executable, "-W", "ignore", "-m", f"tiny_ko_tts.{module}", *map(str, arguments)], capture_output=True, text=True,
                            env={**os.environ, "OMP_NUM_THREADS": "2"}, timeout=300)
    if result.returncode:
        raise AssertionError(result.stdout + result.stderr)
    return result.stdout


class PipelineTest(unittest.TestCase):
    def test_from_recordings_to_int8_speech(self):
        c = small_config(speakers=("ko",), channels=64, max_frames=Config().max_frames)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps(c.to_dict()))
            annotations = write_corpus(root, c)
            train = ["train", "--config", root / "config.json", "--train", annotations / "train.jsonl", "--validation", annotations / "validation.jsonl",
                     "--output", root / "run", "--device", "cpu", "--batch-frames", 1200, "--max-batch", 4, "--gan-start", 6, "--gan-ramp", 2,
                     "--warmup", 2, "--teacher-hold", 2, "--teacher-ramp", 4, "--validation-size", 4, "--log-every", 1, "--reuse-wave-gradient"]
            run(*train, "--steps", 7)                 # one step past the start of the GAN phase
            run(*train, "--steps", 9, "--resume", root / "run/last.pt")
            records = [json.loads(line) for line in (root / "run/metrics.jsonl").read_text().splitlines()]
            self.assertEqual([r["step"] for r in records], list(range(1, 10)))
            self.assertTrue(all(math.isfinite(v) for r in records for v in r.values()))
            self.assertEqual(["adversarial" in r for r in records], [False] * 6 + [True] * 3)
            self.assertLess(records[-1]["stft"], records[0]["stft"])
            self.assertTrue((root / "run/step-00000006.pt").is_file())        # kept at the GAN boundary

            run("export", "--checkpoint", root / "run/inference.pt", "--output", root / "fp32.onnx")
            run("quantize", "--input", root / "fp32.onnx", "--output", root / "int8.onnx")
            self.assertLess((root / "int8.onnx").stat().st_size, (root / "fp32.onnx").stat().st_size)
            for name in ("fp32.onnx", "int8.onnx"):
                wave, durations = Synthesizer(root / name).synthesize(tokenize("안녕하세요. 방갑씀니다."))
                self.assertEqual(len(wave), int(durations.sum()) * c.hop)
                self.assertTrue(np.isfinite(wave).all())
                self.assertGreater(float(np.abs(wave).max()), 1e-3)


if __name__ == "__main__":
    unittest.main()
