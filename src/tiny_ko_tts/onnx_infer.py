"""ONNX 파일로 합성한다. numpy, onnxruntime과 이 패키지의 앞단(text.py)만 쓴다.

    python -m tiny_ko_tts.onnx_infer --model tiny-ko-tts-int8.onnx --text "안녕하세요." --output hello.wav

글을 문장으로 나누는 함수는 PyTorch 추론(infer.py)도 함께 쓴다. 문장 처리 순서는 tiny-voca-nl의
src/tiny_voca/infer.py(Apache-2.0)를 따르고, 문장 나누기는 한국어에 맞게 새로 썼다.
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import re
import wave as wavefile

import numpy as np

from .text import NothingToPronounce, frontend_fingerprint, phonemize, tokenize

PEAK = 0.99                     # 16비트로 저장할 때 잘리지 않게 하는 최대 크기
_CLOSING = "\"'”’)]」』»"        # 마침표 뒤에 올 수 있는 닫는 부호
_SENTENCE_END = re.compile(r"(?:(?<=[.!?…])|(?<=[.!?…][" + re.escape(_CLOSING) + r"]))\s+")
_NUMBER_END = re.compile(r"(?:^|\s)\d+\.$")     # "2026. 12. 25."과 "1. 첫째"는 나누지 않는다
_CLAUSE_END = re.compile(r"(?<=[,;:])\s+")


def sentences(text):
    """글을 문장으로 나눈다. 줄이 바뀌면 문장도 끝난다. 끝 부호가 없는 문장에는 마침표를 붙인다.
    끝 부호가 있어야 마지막 음절이 길어지고 음이 내려간다."""
    found = []
    for line in text.replace("\ufeff", " ").splitlines():
        current = ""
        for piece in _SENTENCE_END.split(" ".join(line.split())):
            current = f"{current} {piece}".strip()
            if not _NUMBER_END.search(current):
                found.append(current)
                current = ""
        found.append(current)
    return [finished(part) for part in found if any(char.isalnum() for char in part)]


def finished(sentence):
    return sentence if sentence.rstrip(_CLOSING)[-1:] in tuple(".!?…,") else sentence + "."


def shorter(text):
    """쉼표 뒤에서 나눈다. 쉼표가 없으면 단어 사이에서 반으로 나눈다. 한 단어면 빈 목록을 돌려준다."""
    pieces = _CLAUSE_END.split(text)
    if len(pieces) > 1:
        return pieces
    words = text.split()
    half = (len(words) + 1) // 2
    return [" ".join(words[:half]), " ".join(words[half:])] if len(words) > 1 else []


def readable(text):
    """``phonemize``와 같지만, 발음을 모르는 글자를 뺀다. 모델은 <unk>를 배운 적이 없다.
    뺀 글자는 결과의 ``unknown``에 남는다."""
    phones = phonemize(text)
    if not phones.unknown:
        return phones
    known = "".join(char for char in phones.pronounced if char not in phones.unknown)
    return replace(tokenize(known, phones.spoken), unknown=phones.unknown)


def read_text(text, synthesize, max_tokens):
    """글 전체를 문장마다 합성한다. (소리 목록, 읽은 문장의 토큰 목록)을 돌려준다.

    ``synthesize(phones, 순번)``은 소리를 돌려주고, 소리가 한 번에 만들 수 있는 길이를 넘으면 None을 돌려준다.
    그러면 문장을 쉼표 뒤나 단어 사이에서 나눈다. 읽을 글자가 없는 문장은 건너뛴다.
    """
    waves, spoken = [], []

    def read(piece):
        try:
            phones = readable(piece)
        except NothingToPronounce:
            return
        wave = synthesize(phones, len(waves)) if len(phones) <= max_tokens else None
        if wave is not None:
            waves.append(wave)
            spoken.append(phones)
            return
        pieces = shorter(piece)
        if not pieces:
            raise ValueError(f"한 단어가 너무 깁니다: {piece[:40]!r}")
        for part in pieces:
            read(part)
    for sentence in sentences(text):
        read(sentence)
    if not waves:
        raise NothingToPronounce("읽을 글자가 없습니다")
    return waves, spoken


def limit_peak(wave, peak=PEAK):
    """가장 큰 표본이 ``peak``를 넘으면 전체를 같은 비율로 줄인다. numpy와 torch 배열을 모두 받는다."""
    loudest = float(abs(wave).max()) if len(wave) else 0.0
    return wave * (peak / loudest) if loudest > peak else wave


class Synthesizer:
    def __init__(self, path, threads=0):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads      # 0이면 onnxruntime이 정한다
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        metadata = self.session.get_modelmeta().custom_metadata_map
        if metadata.get("frontend_fingerprint") != frontend_fingerprint():
            raise ValueError("모델이 이 코드와 다른 발음 처리로 학습됐습니다")
        self.voices = json.loads(metadata["voices"])
        self.sample_rate = int(metadata["sample_rate"])
        self.max_tokens, self.max_frames = int(metadata["max_tokens"]), int(metadata["max_frames"])

    def synthesize(self, phones, voice=None, speed=1.0, pitch_shift=0.0, pitch_range=1.0):
        """토큰 한 묶음 -> (float32 소리, 토큰마다의 프레임 수). 너무 길면 소리 대신 None을 돌려준다."""
        if not (0.25 <= speed <= 4 and np.isfinite(pitch_shift) and 0 <= pitch_range <= 3):
            raise ValueError("speed는 0.25-4, pitch_range는 0-3이어야 합니다")
        voice = self.voices[0] if voice is None else voice
        if voice not in self.voices:
            raise ValueError(f"목소리는 {self.voices} 중 하나여야 합니다")

        def number(value):
            return np.array([value], dtype=np.float32)
        audio, durations = self.session.run(["audio", "durations"], {
            "tokens": np.array([phones.ids], dtype=np.int64), "stress": np.array([phones.stress], dtype=np.int64),
            "voice": np.array([self.voices.index(voice)], dtype=np.int64),
            "speed": number(speed), "pitch_shift": number(pitch_shift), "pitch_range": number(pitch_range)})
        if durations.sum() > self.max_frames:       # 그래프는 max_frames에서 소리를 자른다
            return None, durations[0]
        if not np.isfinite(audio).all():
            raise RuntimeError("모델이 유한하지 않은 값을 냈습니다")
        return audio[0], durations[0]

    def speak(self, text, voice=None, speed=1.0, pitch_shift=0.0, pitch_range=1.0, peak=PEAK):
        """길이 제한 없는 글 -> float32 소리."""
        waves, _ = read_text(text, lambda phones, _: self.synthesize(phones, voice, speed, pitch_shift, pitch_range)[0], self.max_tokens)
        wave = np.concatenate(waves)
        return wave if peak is None else limit_peak(wave, peak)


def write_wav(path, wave, sample_rate):
    """16비트 모노 WAV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wavefile.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(sample_rate)
        stream.writeframes((np.clip(wave, -1, 1) * 32767).round().astype("<i2").tobytes())


def main():
    parser = argparse.ArgumentParser(description="ONNX 모델로 한국어를 읽는다")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--voice")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--pitch-shift", type=float, default=0.0, help="log F0에 더하는 값. 0.058이 반음쯤이다")
    parser.add_argument("--pitch-range", type=float, default=1.0)
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args()
    synthesizer = Synthesizer(args.model, args.threads)
    wave = synthesizer.speak(args.text, args.voice, args.speed, args.pitch_shift, args.pitch_range)
    write_wav(args.output, wave, synthesizer.sample_rate)
    print(f"{args.output}: {len(wave) / synthesizer.sample_rate:.2f}초")


if __name__ == "__main__":
    main()
