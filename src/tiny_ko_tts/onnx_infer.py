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

from .text import PUNCTUATION, SP, NothingToPronounce, frontend_fingerprint, phonemize, tokenize

HOP = 256                       # 한 프레임의 표본 수

PEAK = 0.99                     # 16비트로 저장할 때 잘리지 않게 하는 최대 크기
_CLOSING = "\"'”’)]」』»"        # 마침표 뒤에 올 수 있는 닫는 부호
_SENTENCE_END = re.compile(r"(?:(?<=[.!?…])|(?<=[.!?…][" + re.escape(_CLOSING) + r"]))\s+")
_NUMBER_END = re.compile(r"(?:^|\s)\d+\.$")     # "2026. 12. 25."과 "1. 첫째"는 나누지 않는다
_CLAUSE_END = re.compile(r"(?<=[,;:])\s+")
AHEAD = 2                       # 글이 조금씩 들어올 때 미리 보는 뒤 단어 수
_FADE, _SEARCH = 240, 144       # 조각을 10ms 겹쳐 잇고, 파형이 맞는 자리를 앞뒤 6ms에서 찾는다


def _divide(line):
    """한 줄을 (끝난 문장 목록, 아직 끝나지 않은 나머지)로 나눈다."""
    *ended, rest = _SENTENCE_END.split(line)
    found, current = [], ""
    for piece in ended:
        current = f"{current} {piece}".strip()
        if not _NUMBER_END.search(current):
            found.append(current)
            current = ""
    return found, f"{current} {rest}".strip()


def sentences(text):
    """글을 문장으로 나눈다. 줄이 바뀌면 문장도 끝난다. 끝 부호가 없는 문장에는 마침표를 붙인다.
    끝 부호가 있어야 마지막 음절이 길어지고 음이 내려간다."""
    found = []
    for line in text.replace("\ufeff", " ").splitlines():
        ended, rest = _divide(" ".join(line.split()))
        found += [*ended, rest]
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


class Incoming:
    """조금씩 들어오는 글에서 지금 읽어도 되는 단어를 고른다.

    모델은 뒤에 오는 말을 보고 길이와 억양을 정한다. 숫자를 읽는 법도 뒤 단어에 달려 있다("96 대 80").
    그래서 뒤 단어가 ``AHEAD``개 들어온 단어까지만 읽는다. 문장이 끝나면 남은 단어를 모두 읽는다.
    """

    def __init__(self):
        self.text = ""          # 아직 끝나지 않은 문장과 덜 들어온 단어
        self.start = self.said = 0      # 이 문장에서 합성에 넣을 첫 단어, 이미 읽은 단어 수

    def feed(self, piece="", last=False):
        """글을 더하고 (단어 목록, 문장이 끝났는지)를 차례로 낸다. 받은 쪽은 ``said``를 읽은 데까지 옮긴다."""
        self.text += piece.replace("\ufeff", " ")
        lines = self.text.splitlines(keepends=True) or [""]
        whole = last or lines[-1] != lines[-1].rstrip("\r\n\v\f\x1c\x1d\x1e\x85\u2028\u2029")
        self.text = "" if whole else lines.pop()
        for line in lines:
            ended, rest = _divide(" ".join(line.split()))
            yield from self._finish([*ended, rest])
        cut = max((i + 1 for i, char in enumerate(self.text) if char.isspace()), default=0)
        ended, rest = _divide(" ".join(self.text[:cut].split()) + " " * (cut > 0))
        self.text = f"{rest} {self.text[cut:]}" if rest else self.text[cut:]
        yield from self._finish(ended)
        words = rest.split()
        if len(words) - AHEAD > self.said:
            yield words, False

    def _finish(self, ended):
        for sentence in ended:
            if any(char.isalnum() for char in sentence):
                yield finished(sentence).split(), True
            self.start = self.said = 0


def _breaks(phones):
    """단어나 구두점 하나하나가 끝나는 토큰의 자리."""
    final = len(phones.symbols) - 2         # <eos> 앞
    return [i for i, symbol in enumerate(phones.symbols) if symbol == SP or symbol in PUNCTUATION or i == final]


class _Joiner:
    """따로 합성한 조각을 이어 붙인다. 다음 조각과 겹칠 끝 10ms는 내보내지 않고 들고 있는다."""

    def __init__(self):
        self.held = np.zeros(0, dtype=np.float32)

    def add(self, wave, begin, end, last):
        """``wave[begin:end]``를 앞 조각 뒤에 잇는다. begin 앞의 소리는 앞 조각과 같은 말이라서 겹치는 데 쓴다."""
        held, size = self.held, len(self.held)
        if size and begin >= size + _SEARCH:
            places = range(begin - size - _SEARCH, min(begin - size + _SEARCH, end - size) + 1, 4)
            alike = [float(held @ wave[at:at + size]) / (float(np.linalg.norm(wave[at:at + size])) + 1e-3) for at in places]
            at = places[int(np.argmax(alike))]
            rise = np.linspace(0, 1, size, dtype=np.float32)
            piece = np.concatenate([held * (1 - rise) + wave[at:at + size] * rise, wave[at + size:end]])
        else:
            piece = np.concatenate([held, wave[begin:end]])
        keep = 0 if last else min(_FADE, len(piece))
        self.held = piece[len(piece) - keep:]
        return piece[:len(piece) - keep]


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

    def stream(self, text, voice=None, speed=1.0, pitch_shift=0.0, pitch_range=1.0, peak=PEAK):
        """만드는 대로 float32 소리를 차례로 낸다. 이어 붙이면 글 전체의 소리다.

        ``text``가 글이면 문장마다 낸다. 글 조각을 차례로 내는 것(언어 모델의 출력)이면 문장이 끝나기를 기다리지 않고
        뒤 단어가 두 개 들어온 단어까지 읽는다. 조각은 단어 가운데에서 끊겨도 된다.
        """
        def render(phones):
            return self.synthesize(phones, voice, speed, pitch_shift, pitch_range)

        def keep(wave):
            return wave if peak is None else limit_peak(wave, peak)
        if isinstance(text, str):
            for sentence in sentences(text):
                try:
                    yield keep(np.concatenate(read_text(sentence, lambda phones, _: render(phones)[0], self.max_tokens)[0]))
                except NothingToPronounce:
                    pass
            return
        incoming, joiner = Incoming(), _Joiner()

        def read(words, ended):
            goal = len(words) if ended else len(words) - AHEAD
            while incoming.said < goal:
                found = None
                see = len(words)
                while found is None:
                    stop = goal if see == len(words) else max(incoming.said + 1, see - AHEAD)
                    found = self._words(words[incoming.start:see], incoming.said - incoming.start, stop - incoming.start, render)
                    if found is None and see > incoming.said + 1:       # 너무 길다. 뒤를 줄이고, 그래도 길면 앞을 버린다
                        see = max(incoming.said + 1, (incoming.said + see) // 2)
                    elif found is None and incoming.start < incoming.said:
                        incoming.start = incoming.said
                    elif found is None:
                        raise ValueError(f"한 단어가 너무 깁니다: {words[incoming.said][:40]!r}")
                incoming.said = stop
                if stop - incoming.start > 24:          # 긴 문장에서 같은 앞말을 끝없이 다시 만들지 않는다
                    incoming.start = stop - 8
                wave, begin, end = found
                piece = joiner.add(keep(wave), begin, end, ended and stop == len(words))
                if len(piece):
                    yield piece
        for piece in text:
            for words, ended in incoming.feed(piece):
                yield from read(words, ended)
        for words, ended in incoming.feed(last=True):
            yield from read(words, ended)

    def _words(self, words, said, stop, render):
        """단어들을 함께 합성하고 [said, stop)번째 단어의 자리를 (소리, 시작, 끝)으로 돌려준다. 너무 길면 None이다."""
        def count(part):
            try:
                return len(_breaks(readable(" ".join(part)))) if part else 0
            except NothingToPronounce:
                return 0
        try:
            phones = readable(" ".join(words))
        except NothingToPronounce:
            return np.zeros(0, dtype=np.float32), 0, 0
        wave, frames = render(phones) if len(phones) <= self.max_tokens else (None, None)
        if wave is None:
            return None
        ends = [0, *(np.cumsum(frames)[_breaks(phones)] * HOP).tolist()]
        begin = ends[min(count(words[:said]), len(ends) - 1)]
        return wave, begin, len(wave) if stop == len(words) else max(begin, ends[min(count(words[:stop]), len(ends) - 1)])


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
