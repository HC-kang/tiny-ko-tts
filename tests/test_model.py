"""tiny-voca-nl의 tests/test_model.py(Apache-2.0)에서 옮겼다. 고친 것: 한국어 토큰, float32 펄스, 신호 처리 시험.

MPS 시험은 GPU를 쓰므로 TINY_KO_TEST_MPS=1일 때만 돈다.
"""

import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import torch

from tiny_ko_tts.config import CHECKPOINT_FORMAT, Config
from tiny_ko_tts.data import collate
from tiny_ko_tts.infer import load_model
from tiny_ko_tts.losses import Discriminators
from tiny_ko_tts.model import SourceFilter, TinyVoca, cepstrum_response, filtered, pulse_train, pulse_train_f32, pulse_train_f64
from tiny_ko_tts.train import (WEIGHTS, TrainingSystem, atomic_save, export_model, learning_rate, load_compatible, optimize_step,
                               teacher_probability)
from tests.helpers import SYMBOLS, sample, small_config, write_annotations

RECIPE = {"learning_rate": 1e-3, "warmup": 2, "lr_half_life": 1000.0, "grad_clip": 10.0, "gan_start": 1, "crop_samples": 4096, "crops": 1,
          "teacher_hold": 1, "teacher_ramp": 1, "teacher_final": 0.0, "weights": WEIGHTS, "gan_ratio": 0.7, "gan_ramp": 2,
          "feature_matching": 30.0, "gan_scale_max": 2000.0, "branched_from": None}


def relative_rms(actual, expected):
    return float((actual.double() - expected.double()).norm() / expected.double().norm())


def pitch_tracks(frames=3000):
    """Every voice range and movement the oscillator can meet, 32 seconds long."""
    generator = torch.Generator().manual_seed(4)
    walk = torch.randn(frames, generator=generator).cumsum(0)
    walk = (walk - walk.min()) / (walk.max() - walk.min())
    steady = {f"steady {hz} Hz": torch.full((frames,), hz) for hz in (50.0, 50.013, 61.7, 99.99, 123.456, 233.3333, 350.1, 599.97, 600.0)}
    return {**steady, "rising 50-600 Hz": torch.linspace(50, 600, frames), "falling 600-50 Hz": torch.linspace(600, 50, frames),
            "random walk 50-600 Hz": 50 * 12 ** walk, "vibrato": 200 * torch.exp(0.3 * torch.sin(torch.arange(frames) / 7)),
            "unrelated frames 50-600 Hz": 50 + 550 * torch.rand(frames, generator=generator)}


def training_setup(c, seed=23):
    torch.manual_seed(seed)
    system, critics = TrainingSystem(c), Discriminators(periods=(2, 3), resolutions=((256, 64),))
    return system, critics, torch.optim.AdamW(system.parameters(), lr=1e-3), torch.optim.AdamW(critics.parameters(), lr=1e-3)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(23)

    def test_default_model_size(self):
        c = Config()
        self.assertEqual((c.language, c.speakers, c.vocab_size), ("ko-KR", ("ko",), 142))
        self.assertEqual(sum(p.numel() for p in TinyVoca(c).parameters()), 4_549_579)
        self.assertEqual(Config.from_dict(json.loads(json.dumps(c.to_dict()))), c)
        self.assertEqual(Config.from_dict({"speakers": ["one", "two"]}).speakers, ("one", "two"))
        for bad in ({"speakers": "ko"}, {"language": "nl-NL"}, {"vocab_size": 80}):
            with self.assertRaises(ValueError):
                Config.from_dict(bad)

    def test_pulse_train_has_the_requested_pitch_unit_power_and_band_limit(self):
        rate, hop = 24000, 256
        for hertz in (110.0, 220.0):
            wave = pulse_train(torch.full((1, 200), hertz), rate, hop)[0].double()
            self.assertEqual(wave.numel(), 200 * hop)
            self.assertAlmostEqual(float(wave.square().mean()), 1.0, delta=0.02)
            spectrum = torch.fft.rfft(wave * torch.hann_window(wave.numel(), dtype=torch.float64)).abs()
            frequency = torch.fft.rfftfreq(wave.numel(), 1 / rate)
            self.assertAlmostEqual(float(frequency[spectrum[:int(1.5 * hertz * wave.numel() / rate)].argmax()]), hertz, delta=1.0)
            self.assertLess(float(spectrum[frequency > 0.48 * rate].max() / spectrum.max()), 1e-3)     # nothing above the limit
            harmonic = spectrum[(frequency - 10 * hertz).abs().argmin()]
            self.assertAlmostEqual(float(harmonic / spectrum[(frequency - hertz).abs().argmin()]), 1.0, delta=0.05)  # flat source
        glide = pulse_train(torch.linspace(90, 300, 100)[None], rate, hop)
        self.assertTrue(torch.isfinite(glide).all())
        self.assertLess(float(glide.abs().max()), 40)
        shifted = pulse_train(torch.full((1, 20), 150.0), rate, hop, phase=torch.tensor([1.0]))
        self.assertFalse(torch.allclose(shifted, pulse_train(torch.full((1, 20), 150.0), rate, hop)))

    def test_float32_pulses_match_the_float64_oscillator(self):
        tracks = pitch_tracks()
        f0 = torch.stack(list(tracks.values()))
        phase = 2 * math.pi * torch.rand(len(f0))
        exact, fast = pulse_train_f64(f0, 24000, 256, phase=phase), pulse_train_f32(f0, 24000, 256, phase=phase)
        self.assertEqual(fast.dtype, torch.float32)
        self.assertEqual(fast.shape, exact.shape)
        for name, a, b in zip(tracks, fast, exact):
            # Measured on CPU: at most 2.4e-3 relative RMS and 0.07 at the peak (21), both at 50.013 Hz.
            self.assertLess(relative_rms(a, b), 5e-3, name)
            self.assertLess(float((a - b).abs().max()), 0.2, name)
        # A row does not depend on the batch around it, and the method can be chosen.
        torch.testing.assert_close(pulse_train_f32(f0[3:4], 24000, 256, phase=phase[3:4])[0], fast[3], rtol=0, atol=0)
        torch.testing.assert_close(pulse_train(f0[:1], 24000, 256, phase=phase[:1]), exact[:1], rtol=0, atol=0)
        torch.testing.assert_close(pulse_train(f0[:1], 24000, 256, phase=phase[:1], method="f32"), fast[:1], rtol=0, atol=0)
        with patch.dict(os.environ, {"TINY_KO_PULSE": "f32"}):
            torch.testing.assert_close(pulse_train(f0[:1], 24000, 256, phase=phase[:1]), fast[:1], rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "unknown pulse method"):
            pulse_train(f0[:1], 24000, 256, method="f16")

    def test_filtering_equals_torch_istft(self):
        for fft, hop in ((512, 128), (256, 64)):
            source, window = torch.randn(2, 4096 + fft // 2), torch.hann_window(fft)
            response = torch.randn(2, source.shape[1] // hop + 1, fft // 2 + 1, dtype=torch.complex64)
            spectrum = torch.stft(source, fft, hop, window=window, center=True, pad_mode="constant", return_complex=True)
            expected = torch.istft(spectrum * response.transpose(1, 2), fft, hop, window=window, center=True, length=source.shape[1])
            torch.testing.assert_close(filtered(source, response, fft, hop, window), expected, atol=2e-6, rtol=1e-5)

    def test_stft_filtering_is_transparent_for_a_flat_response(self):
        source = torch.randn(2, 4096)
        window = torch.hann_window(512)
        frames = 4096 // 128 + 1
        flat = torch.ones(2, frames, 257, dtype=torch.complex64)
        torch.testing.assert_close(filtered(source, flat, 512, 128, window), source, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(filtered(source, 0.5 * flat, 512, 128, window), 0.5 * source, atol=1e-4, rtol=1e-4)
        with self.assertRaises(ValueError):
            filtered(source, flat[:, :-1], 512, 128, window)

    def test_cepstrum_gives_gain_and_minimum_phase(self):
        zero = cepstrum_response(torch.zeros(1, 8), torch.zeros(1, 2), 64)
        torch.testing.assert_close(zero, torch.ones(1, 33, dtype=torch.complex64))
        gain = cepstrum_response(torch.tensor([[math.log(0.5), 0, 0, 0]]), None, 64)
        torch.testing.assert_close(gain.abs(), torch.full((1, 33), 0.5), atol=1e-6, rtol=1e-6)
        # A causal cepstrum is a minimum-phase filter: its impulse response is causal and front-loaded.
        response = cepstrum_response(torch.tensor([[0.0, 0.8, -0.3, 0.1]]), None, 64)
        impulse = torch.fft.irfft(response, n=64)[0]
        self.assertGreater(float(impulse[:8].square().sum() / impulse.square().sum()), 0.999)

    def test_expand_skips_zero_duration_tokens_and_marks_positions(self):
        model = TinyVoca(small_config()).eval()
        hidden = torch.arange(4, dtype=torch.float32)[None, :, None].expand(1, 4, 32).contiguous()
        durations = torch.tensor([[2, 0, 3, 1]])
        with torch.no_grad():
            model.frame_position.weight.zero_()
            model.frame_position.bias.zero_()
            model.frame_voices.weight.zero_()
            frames, mask, lengths = model.expand(hidden, durations, torch.ones(1, 4, dtype=torch.bool), torch.tensor([0]))
        self.assertEqual(lengths.tolist(), [6])
        self.assertEqual(frames[0, :, 0].tolist(), [0, 0, 2, 2, 2, 3])        # token 1 has no frame
        with self.assertRaises(ValueError):
            model.expand(hidden, torch.tensor([[1, -1, 1, 1]]), torch.ones(1, 4, dtype=torch.bool), torch.tensor([0]))
        with self.assertRaises(ValueError):
            model.expand(hidden, torch.zeros(1, 4, dtype=torch.long), torch.ones(1, 4, dtype=torch.bool), torch.tensor([0]))

    def test_padding_does_not_change_the_short_example(self):
        c = small_config()
        model = TinyVoca(c).eval()
        with torch.no_grad():        # make the heads non-trivial so the test has teeth
            for head in (model.vocoder.harmonic, model.vocoder.noise):
                head.weight.normal_(std=0.05)
            model.duration.out.weight.zero_()            # three frames per token: rows differ in length
            model.duration.out.bias.fill_(math.log1p(3))
        a, b = sample(c), sample(c, voice=1, durations=(5, 6, 12, 7, 3, 6, 14, 7, 6, 11, 2, 8))
        tokens = torch.stack((a["tokens"], b["tokens"]))
        stress = torch.stack((a["stress"], b["stress"]))
        lengths = torch.tensor([7, len(SYMBOLS)])     # first row uses only 7 tokens: genuine token padding
        tokens[0, 7:], stress[0, 7:] = 0, 0
        wave, samples, details = model.synthesize(tokens, stress, lengths, torch.tensor([0, 1]))
        alone, n, _ = model.synthesize(tokens[:1, :7], stress[:1, :7], lengths[:1], torch.tensor([0]))
        self.assertEqual(int(n[0]), int(samples[0]))
        self.assertLess(int(samples[0]), int(samples[1]))
        # Float32 rounding through exp() and two STFT round trips reaches ~1e-4; the
        # padding bugs this guards against (pitch glide into padding, shared noise
        # stream, missing end frames) each moved samples by more than 1e-2.
        torch.testing.assert_close(wave[0, :int(n[0])], alone[0], atol=5e-4, rtol=1e-3)
        self.assertGreater(float(alone.abs().max()), 0.01)
        self.assertEqual(float(wave[0, int(n[0]):].abs().max()), 0.0)
        # Every phoneme is audible; pause tokens may get zero frames.
        phones = model.phone_tokens[tokens[1]]
        self.assertTrue(bool((details["durations"][1][phones] >= 1).all()))
        for speed in (0, float("nan"), 5):
            with self.assertRaises(ValueError):
                model.synthesize(tokens, stress, lengths, torch.tensor([0, 1]), speed)

    def test_source_filter_is_differentiable_and_respects_lengths(self):
        c = small_config()
        head = SourceFilter(c)
        hidden = torch.randn(2, 12, c.channels, requires_grad=True)
        with torch.no_grad():
            head.harmonic.weight.normal_(std=0.05)
            head.noise.weight.normal_(std=0.05)
        wave = head(hidden, torch.full((2, 12), 180.0), torch.tensor([12, 7]))
        self.assertEqual(wave.shape, (2, 12 * c.hop))
        self.assertEqual(float(wave[1, 7 * c.hop:].abs().max()), 0.0)
        wave.square().mean().backward()
        self.assertTrue(torch.isfinite(hidden.grad).all())
        self.assertGreater(float(hidden.grad[1, :7].abs().sum()), 0)
        self.assertEqual(float(hidden.grad[1, 7:].abs().sum()), 0.0)        # padded frames cannot influence audio

    def test_both_training_phases_update_every_inference_module(self):
        c = small_config()
        system, critics, optimizer, d_optimizer = training_setup(c)
        batch = collate([sample(c), sample(c, voice=1, durations=(5, 6, 12, 7, 3, 6, 14, 7, 6, 11, 0, 8))])
        before = {name: value.detach().clone() for name, value in system.model.named_parameters()}
        for step in (0, 1, 2):
            metrics = optimize_step(system, critics, optimizer, d_optimizer, batch, step, RECIPE)
            self.assertTrue(all(math.isfinite(v) for v in metrics.values()), metrics)
        self.assertIn("adversarial", metrics)
        self.assertGreater(metrics["gan_scale"], 0)
        unchanged = [name for name, value in system.model.named_parameters() if torch.equal(value, before[name])]
        self.assertEqual(unchanged, [])
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in system.parameters()))

    def test_reusing_the_waveform_gradient_and_padding_do_not_change_the_step(self):
        c = small_config(dropout=0.0)
        items = [sample(c), sample(c, voice=1, durations=(5, 6, 12, 7, 3, 6, 14, 7, 6, 11, 0, 8))]
        updated = []
        for reuse in (False, True):
            batch = collate(items)
            if reuse:
                del batch["frames"]         # a batch built without collate works too
            system, critics, optimizer, d_optimizer = training_setup(c)
            torch.manual_seed(9)
            metrics = optimize_step(system, critics, optimizer, d_optimizer, batch, 1, {**RECIPE, "reuse_wave_gradient": reuse})
            updated.append((metrics, {name: p.grad.clone() for name, p in system.named_parameters() if p.grad is not None}))
        (plain, a), (reused, b) = updated
        self.assertEqual(set(a), set(b))
        self.assertAlmostEqual(plain["grad_norm"] / reused["grad_norm"], 1.0, places=4)
        for name in a:
            torch.testing.assert_close(a[name], b[name], rtol=1e-3, atol=1e-5, msg=lambda text, name=name: f"{name}: {text}")
        padded = collate(items, multiple=16)
        self.assertEqual((padded["tokens"].shape[1] % 16, padded["mel"].shape[1] % 16), (0, 0))
        self.assertEqual(padded["wave"].shape[1], padded["mel"].shape[1] * c.hop)
        system, *_ = training_setup(c)
        noise = torch.randn(2, padded["wave"].shape[1])
        with torch.no_grad(), patch("torch.randn", lambda *shape, **_: noise[:, :shape[1]]):
            a, b = (system.eval().objective(batch, 1.0, random_phase=False)[1] for batch in (collate(items), padded))
        for name in WEIGHTS:
            torch.testing.assert_close(a[name], b[name], rtol=1e-4, atol=1e-5)

    def test_a_step_with_non_finite_gradients_stops_before_the_update(self):
        c = small_config()
        system, critics, optimizer, d_optimizer = training_setup(c)
        before = system.model.tokens.weight.detach().clone()
        for key, step, message in (("mel", 0, "non-finite loss"), ("prosody", 0, "loss and grad_norm at step 0"), ("wave", 1, "critic_grad_norm at step 1")):
            batch = collate([sample(c), sample(c, voice=1)])
            batch[key][:, 10:] = float("nan")
            with self.subTest(key), self.assertRaisesRegex(RuntimeError, message):
                optimize_step(system, critics, optimizer, d_optimizer, batch, step, RECIPE)
            torch.testing.assert_close(system.model.tokens.weight.detach(), before, rtol=0, atol=0)

    def test_adversarial_gradient_is_balanced_against_reconstruction(self):
        # Regression for the "GAN phase that does nothing": with fixed weights the adversarial
        # gradient at the waveform was under 1% of the spectral one on the real run.
        c = small_config()
        torch.manual_seed(5)
        system, critics = TrainingSystem(c), Discriminators(periods=(2, 3), resolutions=((256, 64),))
        batch = collate([sample(c), sample(c, voice=1)])
        loss, _, auxiliary = system.objective(batch, 1.0, random_phase=False)
        from tiny_ko_tts.losses import generator_gan_loss
        from tiny_ko_tts.train import crops
        wave = auxiliary["wave"]
        fake, real, index = crops(wave, batch["wave"], batch["frame_lengths"] * c.hop, 4096, 1)
        self.assertEqual(index.shape, (2, 4096))
        torch.testing.assert_close(fake, wave.gather(1, index))
        adversarial, matching = generator_gan_loss(critics(real), critics(fake))
        gan = adversarial + 30.0 * matching
        reconstruction = torch.autograd.grad(auxiliary["reconstruction"], wave, retain_graph=True)[0].gather(1, index)
        raw = torch.autograd.grad(gan, wave, retain_graph=True)[0].gather(1, index)
        scale = 0.7 * reconstruction.norm() / raw.norm()
        balanced = torch.autograd.grad(scale.detach() * gan, wave)[0].gather(1, index)
        self.assertAlmostEqual(float(balanced.norm() / reconstruction.norm()), 0.7, places=4)

    def test_pause_tokens_vanish_unless_predicted_present_and_pitch_range_scales_movement(self):
        model = TinyVoca(small_config()).eval()
        tokens = sample(small_config())["tokens"][None]
        mask = torch.ones_like(tokens, dtype=torch.bool)
        hidden = torch.zeros(1, tokens.shape[1], 32)
        phones = model.phone_tokens[tokens[0]]
        with torch.no_grad():
            model.duration.out.weight.zero_()
            model.duration.out.bias.copy_(torch.tensor([math.log1p(5), -3.0]))       # 5 frames, "no pause"
            absent = model.predict_durations(hidden, mask, tokens)[0]
            model.duration.out.bias.copy_(torch.tensor([math.log1p(5), 3.0]))        # 5 frames, "pause"
            present = model.predict_durations(hidden, mask, tokens)[0]
            model.duration.out.bias.copy_(torch.tensor([-2.0, -3.0]))                # shorter than a frame
            floor = model.predict_durations(hidden, mask, tokens)[0]
        self.assertEqual(absent[phones].tolist(), [5] * int(phones.sum()))
        self.assertEqual(absent[~phones].tolist(), [0] * int((~phones).sum()))
        self.assertEqual(present.tolist(), [5] * tokens.shape[1])
        self.assertEqual(floor[phones].tolist(), [1] * int(phones.sum()))            # a phoneme is never dropped
        self.assertEqual(model.predict_durations(hidden, mask, tokens, speed=2.5)[0][phones].tolist(), [1] * int(phones.sum()))
        prosody = torch.tensor([[[0.0, 1.0, 0.0], [0.4, 1.0, 0.0], [9.0, -1.0, 0.0], [-0.4, 1.0, 0.0]]])
        frame_mask = torch.ones(1, 4, dtype=torch.bool)
        wide = TinyVoca.widen_pitch(prosody, frame_mask, 1.5)
        torch.testing.assert_close(wide[0, [0, 1, 3], 0], torch.tensor([0.0, 0.6, -0.6]))      # around the voiced mean (0)
        torch.testing.assert_close(wide[..., 1:], prosody[..., 1:])
        self.assertIs(TinyVoca.widen_pitch(prosody, frame_mask, 1.0), prosody)

    def test_branching_keeps_old_weights_when_a_layer_grows(self):
        old = {"weight": torch.ones(1, 3), "bias": torch.full((1,), 2.0), "gone": torch.zeros(1)}
        layer = torch.nn.Linear(3, 2)
        fresh = layer.weight.detach().clone()
        report = load_compatible(layer, old)
        self.assertEqual(report, {"grown": ["weight", "bias"], "new": [], "dropped": ["gone"]})
        torch.testing.assert_close(layer.weight[0], torch.ones(3))
        torch.testing.assert_close(layer.weight[1], fresh[1])                      # the new row keeps its initialisation
        self.assertEqual(layer.bias[0].item(), 2.0)
        with self.assertRaisesRegex(ValueError, "changed shape"):
            load_compatible(torch.nn.Linear(2, 2), {"weight": torch.ones(2, 3), "bias": torch.ones(2)})

    def test_teacher_schedule_and_learning_rate(self):
        self.assertEqual(teacher_probability(0, 100, 200, 0.5), 1.0)
        self.assertAlmostEqual(teacher_probability(200, 100, 200, 0.5), 0.75)
        self.assertEqual(teacher_probability(10_000, 100, 200, 0.5), 0.5)
        self.assertAlmostEqual(learning_rate(0, 1e-3, 10, 1000), 1e-4)
        self.assertAlmostEqual(learning_rate(1000, 1e-3, 10, 1000), 5e-4)
        self.assertAlmostEqual(learning_rate(1000, 1e-3, 10, 1000, start=1000), 5e-5)     # a branched run warms up again
        c = small_config()
        system = TrainingSystem(c).eval()
        batch = collate([sample(c), sample(c, voice=1)])
        with torch.no_grad():
            teacher = system.objective(batch, 1.0, random_phase=False)[1]
            free = system.objective(batch, 0.0, random_phase=False)[1]
        self.assertEqual(float(teacher["teacher_fraction"]), 1.0)
        self.assertEqual(float(free["teacher_fraction"]), 0.0)
        torch.testing.assert_close(teacher["pitch"], free["pitch"])       # predictors do not depend on the conditioning choice
        # The pitch-spread term compares per-utterance standard deviations over trusted voiced frames.
        from tiny_ko_tts.train import masked_std
        values = torch.tensor([[1.0, 3.0, 100.0, 5.0], [2.0, 2.0, 2.0, 2.0]])
        mask = torch.tensor([[1.0, 1.0, 0.0, 1.0], [1.0, 1.0, 1.0, 0.0]])
        torch.testing.assert_close(masked_std(values, mask), torch.tensor([(8 / 3) ** 0.5, 1e-4]), atol=1e-5, rtol=1e-4)
        self.assertGreater(float(teacher["pitch_spread"]), 0)
        self.assertTrue(0 <= float(teacher["pitch_spread_ratio"]) < 5)

    def test_objective_rejects_durations_that_do_not_cover_the_frames(self):
        c = small_config()
        system = TrainingSystem(c).eval()
        item = sample(c)
        item["durations"] = item["durations"].clone()
        item["durations"][2] -= 1
        with self.assertRaisesRegex(ValueError, "frame count"), torch.no_grad():
            system.objective(collate([item]), 1.0)      # collate checks it before anything reaches the GPU

    def test_export_roundtrip_and_explicit_rejection_of_old_checkpoints(self):
        model = TinyVoca(small_config()).eval()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            export_model(model, path, 7, "annotation")
            restored = load_model(path)
            self.assertEqual(set(model.state_dict()), set(restored.state_dict()))
            for name, value in model.state_dict().items():
                torch.testing.assert_close(value, restored.state_dict()[name], rtol=0, atol=0)
            self.assertFalse(any("mel_head" in key or "critic" in key for key in restored.state_dict()))
            state = torch.load(path, weights_only=True)
            self.assertEqual(state["format_version"], CHECKPOINT_FORMAT)
            for change, message in (({"format_version": 3}, "checkpoint format"),
                                    ({"frontend": {**state["frontend"], "fingerprint": "other"}}, "front end")):
                atomic_save({**state, **change}, path)
                with self.assertRaisesRegex(ValueError, message):
                    load_model(path)

    def test_training_cli_resumes_same_as_uninterrupted_run(self):
        c = small_config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps(c.to_dict()))
            train = write_annotations(root, c, "train")
            validation = write_annotations(root, c, "validation")
            base = [sys.executable, "-m", "tiny_ko_tts.train", "--train", str(train), "--validation", str(validation),
                    "--config", str(root / "config.json"), "--device", "cpu", "--batch-frames", "200", "--max-batch", "2",
                    "--save-every", "1", "--gan-start", "1", "--warmup", "2", "--teacher-hold", "1", "--teacher-ramp", "1",
                    "--crop-samples", "4096", "--crops", "1", "--validation-size", "2", "--max-seconds", "300", "--keep-every", "2"]
            env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}

            def run(arguments, expect=0):
                result = subprocess.run(base + arguments, capture_output=True, text=True, env=env, timeout=600)
                self.assertEqual(result.returncode != 0, expect != 0, result.stdout + result.stderr)
                return result
            run(["--output", str(root / "resumed"), "--steps", "1"])
            run(["--output", str(root / "resumed"), "--steps", "2", "--resume", str(root / "resumed/last.pt")])
            run(["--output", str(root / "continuous"), "--steps", "2"])
            resumed = torch.load(root / "resumed/last.pt", weights_only=True)
            continuous = torch.load(root / "continuous/last.pt", weights_only=True)
            self.assertEqual(resumed["step"], 2)
            self.assertEqual(resumed["format_version"], CHECKPOINT_FORMAT)
            self.assertEqual(torch.load(root / "resumed/step-00000001.pt", weights_only=True)["step"], 1)
            self.assertTrue((root / "resumed/step-00000002.pt").is_file())
            for key, value in resumed["system"].items():
                torch.testing.assert_close(value, continuous["system"][key], rtol=0, atol=0)
            record = json.loads((root / "resumed/metrics.jsonl").read_text().splitlines()[-1])
            self.assertIn("validation_predicted_mel", record)
            self.assertIn("steps_per_second", record)
            self.assertEqual(load_model(root / "resumed/inference.pt").config, c)
            # A stale format refuses to resume.
            atomic_save({**resumed, "format_version": 3}, root / "old.pt")
            failed = run(["--output", str(root / "resumed"), "--steps", "3", "--resume", str(root / "old.pt")], expect=1)
            self.assertIn("cannot be resumed", failed.stderr)
            # A changed recipe cannot be resumed, but it can be branched into a new run, which then resumes normally.
            changed = ["--gan-ratio", "0.4", "--weights", '{"mel": 5}']
            failed = run(["--output", str(root / "resumed"), "--steps", "3", "--resume", str(root / "resumed/last.pt")] + changed, expect=1)
            self.assertIn("--init-from", failed.stderr)
            run(["--output", str(root / "branch"), "--steps", "3", "--init-from", str(root / "resumed/last.pt")] + changed)
            branch = torch.load(root / "branch/last.pt", weights_only=True)
            self.assertEqual(branch["step"], 3)
            self.assertEqual(branch["recipe"]["branched_from"]["step"], 2)
            self.assertEqual(branch["recipe"]["weights"]["mel"], 5.0)
            # Same architecture, source already in its adversarial phase: critics and optimizer moments carry over.
            self.assertEqual(branch["recipe"]["branched_from"]["loaded"],
                             {"grown": [], "new": [], "dropped": [], "critics": True, "optimizer": True})
            run(["--output", str(root / "branch"), "--steps", "4", "--resume", str(root / "branch/last.pt")] + changed)
            self.assertEqual(torch.load(root / "branch/last.pt", weights_only=True)["step"], 4)
            # Annotations from another run need --new-data.
            (root / "other").mkdir()
            other = write_annotations(root / "other", c, "train", annotation="second-run")
            held_out = write_annotations(root / "other", c, "validation", annotation="second-run")
            branched = ["--train", str(other), "--validation", str(held_out), "--output", str(root / "new"), "--steps", "3",
                        "--init-from", str(root / "resumed/last.pt"), "--subset", "2", "--reuse-wave-gradient", "--pad-multiple", "8"]
            self.assertIn("--new-data", run(branched, expect=1).stderr)
            run(branched + ["--new-data"])
            self.assertEqual(json.loads((root / "new/recipe.json").read_text())["train_utterances"], 2)

    def test_signals_and_the_stop_file_save_a_checkpoint_that_continues_exactly(self):
        c = small_config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps(c.to_dict()))
            train, validation = (write_annotations(root, c, split) for split in ("train", "validation"))
            base = [sys.executable, "-m", "tiny_ko_tts.train", "--train", str(train), "--validation", str(validation),
                    "--config", str(root / "config.json"), "--device", "cpu", "--batch-frames", "200", "--max-batch", "2",
                    "--gan-start", "100000", "--validation-size", "2", "--log-every", "1"]
            env = {**os.environ, "OMP_NUM_THREADS": "1"}
            last = 0
            for name in ("SIGTERM", "SIGINT", "file"):
                output = root / name
                process = subprocess.Popen(base + ["--output", str(output), "--steps", "100000", "--stop-file", str(root / "stop")],
                                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
                try:
                    for line in process.stdout:
                        if '"step": 3,' in line:
                            break
                    (root / "stop").touch() if name == "file" else process.send_signal(getattr(signal, name))
                    rest = process.communicate(timeout=120)[0]
                finally:
                    process.kill()
                self.assertEqual(process.returncode, 0, rest)
                state = torch.load(output / "last.pt", weights_only=True)
                record = json.loads((output / "metrics.jsonl").read_text().splitlines()[-1])
                self.assertEqual(record["step"], state["step"])
                self.assertEqual(record.get("stopped_by"), None if name == "file" else name)
                self.assertEqual(load_model(output / "inference.pt").checkpoint_step, state["step"])
                last = state["step"] + 1
            (root / "stop").unlink()
            # Where a run was interrupted, and that it was validated there, leaves no trace in the weights.
            for extra in (["--output", str(output), "--resume", str(output / "last.pt")], ["--output", str(root / "straight")]):
                subprocess.run(base + extra + ["--steps", str(last)], check=True, capture_output=True, env=env, timeout=120)
            resumed, straight = (torch.load(path / "last.pt", weights_only=True)["system"] for path in (output, root / "straight"))
            for key, value in straight.items():
                torch.testing.assert_close(resumed[key], value, rtol=0, atol=0)


class VoicingTests(unittest.TestCase):
    def test_devoiced_vowels_follow_the_prediction(self):
        from tiny_ko_tts.text import must_voice, tokenize
        phones = tokenize("스크린 가방 시작")
        flags = dict(enumerate(must_voice(phones.ids)))
        free = [i for i, s in enumerate(phones.symbols) if "\u1161" <= s <= "\u1175" and not flags[i]]
        self.assertEqual([phones.symbols[i - 1] + phones.symbols[i] for i in free], ["\u1109\u1173", "\u110f\u1173", "\u1109\u1175"])
        model = TinyVoca(Config())
        self.assertEqual(model.must_voice(torch.tensor([phones.ids]))[0].tolist(), must_voice(phones.ids))


@unittest.skipUnless(os.environ.get("TINY_KO_TEST_MPS") == "1", "uses the GPU: set TINY_KO_TEST_MPS=1")
class MetalTests(unittest.TestCase):
    def test_oscillator_and_filter_match_the_cpu(self):
        tracks = pitch_tracks()
        f0 = torch.stack(list(tracks.values()))
        phase = 2 * math.pi * torch.rand(len(f0))
        exact, metal = pulse_train_f64(f0, 24000, 256, phase=phase), pulse_train(f0.to("mps"), 24000, 256, phase=phase.to("mps")).cpu()
        errors = {name: (relative_rms(a, b), float((a - b).abs().max())) for name, a, b in zip(tracks, metal, exact)}
        for name, (rms, peak) in errors.items():
            print(f"MPS {name}: relative RMS {rms:.2e}, max {peak:.2e}")
        self.assertLess(max(rms for rms, _ in errors.values()), 1e-2)
        source, window = torch.randn(2, 4096 + 256), torch.hann_window(512)
        response = torch.randn(2, source.shape[1] // 128 + 1, 257, dtype=torch.complex64)
        metal = filtered(source.to("mps"), response.to("mps"), 512, 128, window.to("mps")).cpu()
        torch.testing.assert_close(metal, filtered(source, response, 512, 128, window), atol=1e-4, rtol=1e-3)

    def test_both_training_phases_run(self):
        c = Config(speakers=("a", "b"))
        torch.manual_seed(3)
        system, critics = TrainingSystem(c).to("mps"), Discriminators().to("mps")
        optimizers = [torch.optim.AdamW(network.parameters(), lr=1e-4) for network in (system, critics)]
        items = [sample(c), sample(c, voice=1)] * 4
        for method in ("f64", "f32"):
            for name, step in (("before GAN", 0), ("GAN", 1)):
                with patch.dict(os.environ, {"TINY_KO_PULSE": method}):
                    batch = collate(items, "mps")
                    seconds = []
                    for _ in range(4):
                        start = time.perf_counter()
                        metrics = optimize_step(system, critics, *optimizers, batch, step, RECIPE)
                        torch.mps.synchronize()
                        seconds.append(time.perf_counter() - start)
                print(f"MPS {name}, pulses {method}: {min(seconds):.3f} s/step ({metrics['frames']} frames)")
                self.assertTrue(all(math.isfinite(v) for v in metrics.values()), metrics)


if __name__ == "__main__":
    unittest.main()
