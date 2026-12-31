"""tiny-voca-nl의 tests/test_export.py와 test_infer.py(Apache-2.0)에서 옮겼다. 고친 것: 한국어 토큰과 문장, 말 길이 보정, INT8 변환과
torch 없는 ONNX 추론 시험.
"""

import json
import logging
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import warnings

import numpy as np
import onnx
import onnxruntime as ort
import torch

from tiny_ko_tts import onnx_infer
from tiny_ko_tts.config import Config
from tiny_ko_tts.export import INPUTS, Exportable, export
from tiny_ko_tts.infer import speak, speak_text
from tiny_ko_tts.model import TinyVoca, UtteranceTooLong
from tiny_ko_tts.onnx_infer import PEAK, Synthesizer, limit_peak, read_text, readable, sentences, shorter, write_wav
from tiny_ko_tts.quantize import quantize
from tiny_ko_tts.text import SYMBOLS, NothingToPronounce, frontend_fingerprint, tokenize
from tests.helpers import small_config

SENTENCE = "안녕하세요. 오느른 날씨가 참 조아서 산채글 다녀와써요, 그런데 바라미 조금 차가워씀니다."


def random_model(config=None, frames=4):
    """Random weights with pinned durations: every token gets ``frames`` frames."""
    torch.manual_seed(0)
    model = TinyVoca(config or Config()).eval()
    with torch.no_grad():
        model.duration.out.weight.zero_()
        model.duration.out.bias.copy_(torch.tensor([math.log1p(frames), 1.0]))
        model.vocoder.harmonic.weight.normal_(std=0.05)
        model.vocoder.noise.weight.normal_(std=0.05)
    return model


def inputs(phones, voice=0, speed=1.0, pitch_shift=0.0, pitch_range=1.0):
    return (np.array([phones.ids]), np.array([phones.stress]), np.array([voice]),
            *(np.array([value], dtype=np.float32) for value in (speed, pitch_shift, pitch_range)))


def synthesize(model, phones, voice=0, **settings):
    wave, _, details = model.synthesize(torch.tensor([phones.ids]), torch.tensor([phones.stress]), torch.tensor([len(phones)]),
                                        torch.tensor([voice]), **settings)
    return wave, details["durations"]


def noise_like(wave):
    """The noise ``synthesize`` draws with its default seed."""
    return torch.randn(wave.shape[1], generator=torch.Generator().manual_seed(0))[None]


def error(actual, expected):
    actual, expected = (torch.as_tensor(x).double() for x in (actual, expected))
    return float((actual - expected).norm() / expected.norm()), float((actual - expected).abs().max() / expected.abs().max())


def session(path):
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


class ExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        warnings.filterwarnings("ignore", module="torch.onnx")
        warnings.filterwarnings("ignore", category=torch.jit.TracerWarning)
        logging.getLogger().setLevel(logging.ERROR)       # onnxruntime suggests pre-processing for every model

    def test_rewrite_matches_synthesize(self):
        settings = dict(speed=1.25, pitch_shift=0.1, pitch_range=1.3)
        phones = tokenize(SENTENCE)
        for config in (Config(speakers=("a", "b")), Config(speakers=("a", "b"), calibrated_excitation=True)):
            model = random_model(config)
            if config.calibrated_excitation:
                with torch.no_grad():       # drive the fitted head differently across the three bands
                    model.vocoder.excitation_cost.bias.copy_(torch.linspace(-0.05, 0.05, 21).roll(4))
            for voice in (0, 1):
                reference, durations = synthesize(model, phones, voice, **settings)
                with torch.no_grad():
                    audio, actual = Exportable(model)(*map(torch.from_numpy, inputs(phones, voice, **settings)), noise_like(reference))
                self.assertTrue(torch.equal(actual, durations))
                self.assertEqual(audio.shape, reference.shape)
                relative, peak = error(audio, reference)
                self.assertLess(relative, 5e-3)
                self.assertLess(peak, 1e-2)

    def test_duration_scale_belongs_to_one_voice(self):
        model, phones = random_model(Config(speakers=("a", "b")), frames=10), tokenize(SENTENCE)
        model.duration_scale.copy_(torch.tensor([1.0, 1.5]))
        with tempfile.TemporaryDirectory() as directory:
            export(model, Path(directory) / "model.onnx")
            onnx_model = Synthesizer(Path(directory) / "model.onnx", threads=1)
            for index, frames in enumerate((10, 15)):
                durations = synthesize(model, phones, index)[1][0].tolist()
                self.assertEqual(durations, [frames] * len(phones))
                self.assertEqual(onnx_model.synthesize(phones, "ab"[index])[1].tolist(), durations)

    def test_onnx_matches_pytorch_and_int8_stays_close_and_small(self):
        model = random_model()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            export(model, root / "exact.onnx", external_noise=True)
            export(model, root / "model.onnx", step=7)
            fp32 = session(root / "exact.onnx")
            for text in ("네.", SENTENCE, SENTENCE * 3):
                phones = tokenize(text)
                reference, durations = synthesize(model, phones)
                noise = np.zeros((1, model.config.hop * model.config.max_frames), dtype=np.float32)
                noise[:, :reference.shape[1]] = noise_like(reference).numpy()
                audio, actual = fp32.run(None, {**dict(zip(INPUTS, inputs(phones))), "noise": noise})
                self.assertEqual(actual.tolist(), durations.tolist())
                self.assertEqual(audio.shape, tuple(reference.shape))
                relative, peak = error(audio, reference)       # measured: about 1e-3
                self.assertLess(relative, 5e-3)
                self.assertLess(peak, 1e-2)

            counts = quantize(root / "model.onnx", root / "int8.onnx")
            self.assertEqual(counts, {"MatMul": 50, "Gather": 4})
            self.assertLess((root / "int8.onnx").stat().st_size, 9_000_000)
            graph = onnx.load(root / "int8.onnx")
            properties = {p.key: p.value for p in graph.metadata_props}
            self.assertEqual(json.loads(properties["voices"]), ["ko"])
            self.assertEqual(json.loads(properties["symbols"]), list(SYMBOLS))
            self.assertEqual((properties["sample_rate"], properties["frontend_fingerprint"], properties["step"]),
                             ("24000", frontend_fingerprint(), "7"))
            self.assertEqual([x.name for x in graph.graph.input], ["tokens", "stress", "voice", "speed", "pitch_shift", "pitch_range"])
            self.assertEqual([x.name for x in graph.graph.output], ["audio", "durations"])
            # Durations are pinned, so both files speak for the same time and about equally loud.
            phones = tokenize(SENTENCE)
            (a, da), (b, db) = (Synthesizer(root / name, threads=1).synthesize(phones) for name in ("model.onnx", "int8.onnx"))
            self.assertEqual(da.tolist(), db.tolist())
            self.assertLess(abs(20 * math.log10(float(np.sqrt((b ** 2).mean() / (a ** 2).mean())))), 1.0)

    def test_onnx_inference_needs_no_torch_and_checks_the_front_end(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.onnx"
            export(random_model(small_config()), path)
            script = ("import sys; from tiny_ko_tts.onnx_infer import Synthesizer; from tiny_ko_tts.text import tokenize; "
                      f"wave, _ = Synthesizer({str(path)!r}).synthesize(tokenize('안녕하세요.'), 'b'); "
                      "assert len(wave) > 1000; assert not {'torch', 'onnx', 'librosa', 'soundfile'} & set(sys.modules)")
            subprocess.run([sys.executable, "-c", script], check=True, timeout=120)
            synthesizer = Synthesizer(path)
            for bad in (dict(speed=0), dict(voice="none"), dict(pitch_range=float("nan"))):
                with self.assertRaises(ValueError):
                    synthesizer.synthesize(tokenize("네."), **bad)
            graph = onnx.load(path)
            onnx.helper.set_model_props(graph, {**{p.key: p.value for p in graph.metadata_props}, "frontend_fingerprint": "other"})
            onnx.save(graph, path)
            with self.assertRaisesRegex(ValueError, "발음 처리"):
                Synthesizer(path)


class TextTests(unittest.TestCase):
    """The pronunciation rules are not needed: ``tokenize`` stands in for ``phonemize``."""

    def setUp(self):
        patcher = patch.object(onnx_infer, "phonemize", tokenize)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_sentences(self):
        for text, expected in (
                ("안녕하세요. 잘 지내세요? 네!", ["안녕하세요.", "잘 지내세요?", "네!"]),
                ("첫 줄\n\n  둘째… 셋째", ["첫 줄.", "둘째…", "셋째."]),
                ("2026. 12. 25. 금요일입니다. 3.5점입니다.", ["2026. 12. 25. 금요일입니다.", "3.5점입니다."]),
                ("1. 첫째 항목입니다. 2. 둘째입니다.", ["1. 첫째 항목입니다.", "2. 둘째입니다."]),
                ("“가자!” 하고 말했다. (정말로.) 끝", ["“가자!”", "하고 말했다.", "(정말로.)", "끝."]),
                ("... !!! 좋아요 :)", ["좋아요 :)."]), ("쉼표로 끝나면,", ["쉼표로 끝나면,"]), (" \n ", [])):
            self.assertEqual(sentences(text), expected, text)
        self.assertEqual(shorter("하나, 둘; 셋"), ["하나,", "둘;", "셋"])
        self.assertEqual(shorter("하나 둘 셋"), ["하나 둘", "셋"])
        self.assertEqual(shorter("하나"), [])

    def test_unknown_letters_are_left_out(self):
        phones = readable("가 漢 나.")
        self.assertEqual(phones.ids, tokenize("가 나.").ids)
        self.assertEqual(phones.unknown, ("漢",))
        with self.assertRaises(NothingToPronounce):
            readable("漢字")

    def test_long_text_is_cut_and_joined(self):
        lengths = []

        def fake(phones, index):
            if len(phones) > 12:
                return None
            lengths.append((index, len(phones)))
            return np.ones(len(phones))
        waves, spoken = read_text("하나 둘 다리 나무 바다, 구름 일곱. 漢字. 여덜", fake, max_tokens=30)
        self.assertEqual([index for index, _ in lengths], list(range(len(waves))))
        self.assertEqual("".join(p.pronounced for p in spoken).replace(" ", ""), "하나둘다리나무바다,구름일곱.여덜.")
        with self.assertRaisesRegex(ValueError, "너무 깁니다"):
            read_text("가나다라마바사아자차카타파하", fake, max_tokens=30)
        with self.assertRaises(NothingToPronounce):
            read_text("!!! 漢字", fake, max_tokens=30)

    def test_pytorch_and_onnx_read_text_the_same_way(self):
        model = random_model(small_config(max_frames=60))
        text = "가나다라 마바사 아자차. 카타 가나, 다라."      # 4 frames a token: 15 tokens at a time
        with self.assertRaises(UtteranceTooLong):
            speak(model, "가나다라 마바사 아자차.", "a")
        wave, spoken = speak_text(model, text, "a", peak=None)
        self.assertEqual(len(spoken), 5)
        parts = [speak(model, phones.pronounced, "a", seed=seed)[0] for seed, phones in enumerate(spoken)]
        torch.testing.assert_close(wave, torch.cat(parts), rtol=0, atol=0)
        with tempfile.TemporaryDirectory() as directory, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            synthesizer = Synthesizer(export(model, Path(directory) / "model.onnx"))
            audio = synthesizer.speak(text, "a")
            self.assertEqual(len(audio), len(wave))
            write_wav(Path(directory) / "out/a.wav", audio, synthesizer.sample_rate)
            import soundfile as sf
            stored, rate = sf.read(Path(directory) / "out/a.wav")
            self.assertEqual((len(stored), rate), (len(audio), 24000))
            self.assertLess(float(np.abs(stored - audio).max()), 1e-4)

    def test_incoming_text_waits_for_two_more_words(self):
        incoming, taken = onnx_infer.Incoming(), []
        for piece in ("오늘 경", "기는 96", " 대 80으", "로 이겼습니다", ". 네", ". 2026. 12", ". 25. 금요일\n끝"):
            for words, ended in incoming.feed(piece):
                stop = len(words) if ended else len(words) - onnx_infer.AHEAD
                taken.append((piece, " ".join(words[incoming.said:stop]), ended))
                incoming.said = stop
        self.assertEqual(taken, [(" 대 80으", "오늘 경기는", False), ("로 이겼습니다", "96", False), (". 네", "대 80으로 이겼습니다.", True),
                                 (". 2026. 12", "네.", True), (". 25. 금요일\n끝", "2026. 12. 25. 금요일.", True)])
        self.assertEqual([(words, ended) for words, ended in incoming.feed(last=True)], [(["끝."], True)])

    def test_streamed_words_are_each_heard_once(self):
        class Fake(Synthesizer):        # 토큰마다 4프레임 동안 토큰 번호를 낸다
            def __init__(self, max_tokens=512):
                self.voices, self.max_tokens, self.longest = ["a"], max_tokens, 0

            def synthesize(self, phones, *_):
                self.longest = max(self.longest, len(phones))
                return np.repeat(np.array(phones.ids, dtype=np.float32), 4 * onnx_infer.HOP), np.full(len(phones), 4)

        def heard(waves):
            wave = np.concatenate(list(waves))
            runs = np.split(wave, np.flatnonzero(np.diff(wave)) + 1)
            return [int(run[0]) for run in runs if len(run) > 2 * onnx_infer.HOP]
        text = "가나 다라 마바 사아자 차카. 타파, 하거 너더 러머 버서 어저 처커 터퍼! " + " ".join(["고노", "도로", "모보,"] * 20)
        whole = heard([np.repeat(np.array(readable(sentence).ids, dtype=np.float32), 4 * onnx_infer.HOP) for sentence in sentences(text)])
        self.assertEqual(heard(Fake().stream(text, peak=None)), whole)
        for size in (1, 5, 40, len(text)):
            fake = Fake()
            waves = list(fake.stream((text[i:i + size] for i in range(0, len(text), size)), peak=None))
            self.assertEqual(heard(waves), whole, size)
            self.assertLess(fake.longest, 200 if size < 40 else 400)      # 긴 문장의 앞말을 끝없이 다시 만들지 않는다
        for limit in (20, 30, 60):      # 한 번에 만들 수 있는 길이가 짧아도 모두 읽는다
            said = [i for i in heard(Fake(limit).stream(iter([text]), peak=None)) if i > 75]
            self.assertEqual(said, [i for i in whole if i > 75], limit)
        with self.assertRaisesRegex(ValueError, "너무 깁니다"):
            list(Fake(12).stream(iter(["가나다라마바사아자차카타파하"])))
        arrived = []
        next(Fake().stream(arrived.append(word) or word + " " for word in text.split()))
        self.assertEqual(len(arrived), 1 + onnx_infer.AHEAD)
        self.assertEqual(list(Fake().stream(iter(["", " ", "!!!"]))), [])

    def test_peak_limit_scales_the_whole_signal(self):
        for wave in (np.array([0.0, 0.5, -1.077, 0.25]), torch.tensor([0.0, 0.5, -1.077, 0.25])):
            limited = limit_peak(wave)
            self.assertAlmostEqual(float(abs(limited).max()), PEAK, places=6)
            self.assertAlmostEqual(float(limited[1] / limited[3]), 2.0, places=5)
            self.assertIs(limit_peak(limited, 1.0), limited)
        self.assertEqual(len(limit_peak(np.zeros(0))), 0)


if __name__ == "__main__":
    unittest.main()
