"""tiny-voca-nl의 tests/test_data.py(Apache-2.0)에서 옮겼다. 고친 것: 한국어 토큰, int16 캐시, JSONL 입력."""

from dataclasses import replace
import importlib.util
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import torch

from tiny_ko_tts import text
from tiny_ko_tts.config import Config
from tiny_ko_tts.data import AnnotatedDataset, BucketSampler, collate, continuous_pitch
from tiny_ko_tts.journal import append, recover
from tiny_ko_tts.losses import SpectralLoss, mel_filterbank
from tiny_ko_tts.train import balanced_indices, check_leakage
from tests.helpers import small_config, write_annotations


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_acoustic_features_and_tokens_are_versioned_separately(self):
        c = Config()
        changed = replace(c, channels=128, dropout=0.2, acoustic_layers=3, cep_causal=64)
        self.assertEqual(c.acoustic_fingerprint, changed.acoustic_fingerprint)      # model changes reuse features
        self.assertNotEqual(c.fingerprint, changed.fingerprint)
        self.assertNotEqual(c.acoustic_fingerprint, replace(c, n_mels=40).acoustic_fingerprint)
        baseline = c.acoustic_fingerprint
        with patch.object(text, "FRONTEND_VERSION", 999):
            self.assertEqual(c.acoustic_fingerprint, baseline)                      # a front-end change does not touch acoustics

    def test_dataset_joins_annotations_with_features(self):
        c = small_config()
        with tempfile.TemporaryDirectory() as directory:
            manifest = write_annotations(directory, c, "train")
            data = AnnotatedDataset(manifest, c)
            item = data[1]
            self.assertEqual(item["tokens"].tolist(), data.rows[1]["tokens"])
            self.assertEqual(int(item["durations"].sum()), item["mel"].shape[0])
            self.assertEqual(item["wave"].numel(), item["mel"].shape[0] * c.hop)
            self.assertEqual(item["prosody"].shape, (item["mel"].shape[0], 3))
            # The cache holds 16-bit samples; what comes out is float32 and within half a step.
            stored = torch.load(Path(directory) / "features" / data.rows[1]["path"], weights_only=True)
            self.assertEqual((data._cache[1]["wave"].dtype, item["wave"].dtype), (torch.int16, torch.float32))
            self.assertLessEqual(float((item["wave"] - stored["wave"]).abs().max()), 0.5 / 32768 + 1e-8)
            pcm = torch.randint(-32768, 32768, stored["wave"].shape).float() / 32768       # samples of a 16-bit file
            torch.save({**stored, "wave": pcm}, Path(directory) / "features" / data.rows[1]["path"])
            for cache in (True, False):
                self.assertTrue(torch.equal(AnnotatedDataset(manifest, c, cache=cache)[1]["wave"], pcm))
            # Pitch is continuous through unvoiced edges; energy is normalized.
            self.assertTrue(bool((item["prosody"][:3, 0] == item["prosody"][data.rows[1]["durations"][0], 0]).all()))
            self.assertAlmostEqual(float(item["prosody"][0, 2]), (-3.0 - c.energy_mean) / c.energy_scale, places=6)
            # Vowel frames are marked voiced when asked; the pitch trust mask is left alone.
            stored["prosody"][:, 1] = 0                                   # a tracker that heard no voicing at all
            torch.save(stored, Path(directory) / "features" / data.rows[1]["path"])
            plain = AnnotatedDataset(manifest, c, cache=False)[1]
            fixed = AnnotatedDataset(manifest, c, cache=False, voiced_vowels=True)[1]
            vowel = torch.repeat_interleave(torch.tensor([t in text.VOWEL_IDS for t in data.rows[1]["tokens"]]), torch.tensor(data.rows[1]["durations"]))
            self.assertEqual(float(plain["prosody"][:, 1].sum()), 0.0)
            self.assertTrue(bool((fixed["prosody"][:, 1].bool() == vowel).all()))
            self.assertGreater(int(vowel.sum()), 0)
            torch.testing.assert_close(fixed["pitch_trusted"], plain["pitch_trusted"])
            batch = collate([data[0], data[3]])
            self.assertEqual(batch["frame_lengths"].tolist(), [data.rows[0]["frames"], data.rows[3]["frames"]])
            self.assertEqual(batch["durations"].sum(1).tolist(), batch["frame_lengths"].tolist())

    def test_relative_feature_root_is_resolved_from_the_manifest_directory(self):
        c = small_config()
        with tempfile.TemporaryDirectory() as directory:
            manifest = write_annotations(directory, c, "train", count=1)
            metadata = manifest.with_name("annotations.json")
            metadata.write_text(json.dumps({**json.loads(metadata.read_text()), "acoustic_root": "../features"}))
            dataset = AnnotatedDataset(manifest, c)
            self.assertEqual(dataset.root.resolve(), Path(directory).resolve() / "features")
            self.assertEqual(dataset[0]["wave"].numel(), dataset.rows[0]["frames"] * c.hop)

    def test_stale_or_inconsistent_annotations_are_rejected_explicitly(self):
        c = small_config()
        cases = [
            (dict(edit=lambda r: r.update(frontend="front-end-2-byte-tokens")), "different front end"),
            (dict(edit=lambda r: r.pop("durations")), "different front end"),
            (dict(edit=lambda r: r.update(acoustic="other")), "acoustic feature settings"),
            (dict(edit=lambda r: r.update(annotation="another-run")), "different annotation run"),
            (dict(edit=lambda r: r["durations"].__setitem__(2, r["durations"][2] - 1)), "do not cover the frames"),
            (dict(edit=lambda r: (r["durations"].__setitem__(1, 0), r["durations"].__setitem__(2, r["durations"][2] + 4))), "phoneme without frames"),
            (dict(edit=lambda r: r["tokens"].__setitem__(1, 200)), "invalid token"),
            (dict(complete=False), "incomplete"),
        ]
        for options, message in cases:
            with tempfile.TemporaryDirectory() as directory, self.subTest(message=message):
                manifest = write_annotations(directory, c, "train", **options)
                with self.assertRaisesRegex(ValueError, message):
                    AnnotatedDataset(manifest, c)
        with tempfile.TemporaryDirectory() as directory:
            bare = Path(directory) / "train.jsonl"
            bare.write_text(json.dumps({"id": "a", "path": "a.pt"}) + "\n")
            with self.assertRaisesRegex(ValueError, "not an annotation manifest"):
                AnnotatedDataset(bare, c)

    def test_unicode_separators_are_not_record_boundaries_and_journals_recover(self):
        c = small_config()
        with tempfile.TemporaryDirectory() as directory:
            manifest = write_annotations(directory, c, "train", edit=lambda r: r.update(text="하나\u2028둘\u2029셋\u0085넷"))
            data = AnnotatedDataset(manifest, c)
            self.assertEqual(len(data), 4)
            self.assertEqual(data.rows[0]["text"], "하나\u2028둘\u2029셋\u0085넷")
            journal = Path(directory) / "journal.jsonl"
            with journal.open("a", encoding="utf-8") as stream:
                append(stream, {"id": 1}, sync=False)
                append(stream, {"id": 2})
                stream.write('{"id": 3, "torn":')
            self.assertEqual([r["id"] for r in recover(journal)], [1, 2])
            self.assertTrue(journal.read_text().endswith("\n"))

    def test_bucket_sampler_respects_the_frame_budget_and_restores_exactly(self):
        lengths = [50, 60, 400, 410, 55, 900, 65, 420]
        sampler = BucketSampler(lengths, frame_budget=1000, max_batch=3, seed=5, pool=16)
        batches = [sampler.next() for _ in range(40)]
        for batch in batches:
            self.assertLessEqual(len(batch), 3)
            self.assertTrue(len(batch) == 1 or len(batch) * max(lengths[i] for i in batch) <= 1000)
        self.assertEqual({i for b in batches for i in b}, set(range(8)))
        state = json.loads(json.dumps({"pending": sampler.state()["pending"]}))
        generator = sampler.state()["generator"].clone()
        following = [sampler.next() for _ in range(25)]
        restored = BucketSampler(lengths, frame_budget=1000, max_batch=3, seed=999, pool=16)
        restored.load_state({"generator": generator, "pending": state["pending"]})
        self.assertEqual([restored.next() for _ in range(25)], following)

    def test_balanced_selection_and_leakage_report(self):
        rows = [{"speaker": "a"}] * 8 + [{"speaker": "b"}] * 8
        indices = balanced_indices(SimpleNamespace(rows=rows), 4)
        self.assertEqual([rows[i]["speaker"] for i in indices], ["a", "b", "a", "b"])
        train = SimpleNamespace(rows=[{"id": "one", "text_hash": "same", "text": "안녕."}])
        validation = SimpleNamespace(rows=[{"id": "two", "text_hash": "same", "text": "안녕."}])
        with self.assertRaisesRegex(ValueError, "two.*one"):
            check_leakage(train, validation)
        # Different spellings of one spoken sentence share a normalized key.
        train.rows[0].update(text_hash="x", normalized_key="spoken")
        validation.rows[0].update(text_hash="y", normalized_key="spoken")
        with self.assertRaisesRegex(ValueError, "leakage"):
            check_leakage(train, validation)
        validation.rows[0]["normalized_key"] = "another"
        check_leakage(train, validation)

    def test_pitch_is_made_continuous_and_octave_errors_are_distrusted(self):
        pitch = torch.tensor([0.0, 0.0, 0.1, 0.1, 0.8, 0.1, 0.1, 0.0, 0.0, 0.3, 0.3, 0.3, 0.0])
        voiced = torch.tensor([0, 0, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0.0])
        curve, trusted = continuous_pitch(pitch, voiced)
        self.assertEqual(trusted.tolist(), [0, 0, 1, 1, 0, 1, 1, 0, 0, 1, 1, 1, 0])
        torch.testing.assert_close(curve[:7], torch.full((7,), 0.1))
        torch.testing.assert_close(curve[6:10], torch.tensor([0.1, 0.1 + 0.2 / 3, 0.1 + 0.4 / 3, 0.3]))
        self.assertAlmostEqual(float(curve[-1]), 0.3, places=6)
        flat, none = continuous_pitch(torch.zeros(5), torch.zeros(5), default=-0.5)
        self.assertEqual(flat.tolist(), [-0.5] * 5)
        self.assertEqual(float(none.sum()), 0.0)

    def test_spectral_loss_masks_padding_and_survives_silence(self):
        loss = SpectralLoss(24000)
        torch.manual_seed(1)
        target = 0.1 * torch.randn(2, 12000)
        predicted = (target + 0.05 * torch.randn(2, 12000)).requires_grad_()
        lengths = torch.tensor([12000, 7936])
        stft, mel = loss(predicted, target, lengths)
        (stft + mel).backward()
        self.assertTrue(torch.isfinite(predicted.grad).all())
        self.assertEqual(float(predicted.grad[1, 9500:].abs().max()), 0.0)          # beyond the short utterance (plus one window)
        alone = loss(predicted[1:, :7936].detach(), target[1:, :7936], lengths[1:])
        padded = loss(torch.cat((predicted[1:, :7936].detach(), torch.zeros(1, 4064)), 1),
                      torch.cat((target[1:, :7936], torch.zeros(1, 4064)), 1), lengths[1:])
        torch.testing.assert_close(torch.stack(alone), torch.stack(padded), atol=1e-5, rtol=1e-5)
        same = loss(target, target, lengths)
        self.assertLess(float(same[0]), 1e-3)
        self.assertLess(float(same[1]), 1e-4)
        for amplitude in (0.0, 1e-7):
            output = (amplitude * torch.randn(1, 4096)).requires_grad_()
            stft, mel = loss(output, torch.zeros(1, 4096), torch.tensor([4096]))
            (stft + mel).backward()
            self.assertTrue(torch.isfinite(output.grad).all())
            self.assertTrue(math.isfinite(float(stft)) and float(stft) < 100)
        filters = mel_filterbank(24000, 1024, 80)
        self.assertEqual(filters.shape, (80, 513))
        self.assertTrue(bool((filters >= 0).all()) and bool((filters.sum(1) > 0).all()))

    @unittest.skipUnless(importlib.util.find_spec("librosa"), "requires acoustic preparation")
    def test_acoustic_preparation_interrupt_resume_provenance_and_bad_rows(self):
        import soundfile as sf
        from tiny_ko_tts.prepare import extract, prepare_split
        c = Config()
        time = np.arange(12000) / 24000
        rows = [{"id": str(i), "text": "안녕.", "voice_id": "ko", "audio": "24000.wav", "reference_audio": "reference.wav",
                 "source_license": "test-synthetic", "normalized_key": f"key{i}"} for i in range(5)]
        rows[2]["text"] = None
        rows[3]["audio"] = "absent.wav"
        rows[4]["audio"] = "16000.wav"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for rate in (24000, 16000):
                sf.write(root / f"{rate}.wav", 0.1 * np.sin(2 * np.pi * 200 * time), rate)
            source = root / "source.jsonl"
            source.write_text("".join(json.dumps(r) + "\n" for r in rows))
            output = root / "features"
            output.mkdir()
            args = SimpleNamespace(output=output, inputs=[source], split="train", text_column="text", speaker_column="voice_id", resume=False)
            calls = {"count": 0}

            def interrupted(wave, config):
                calls["count"] += 1
                if calls["count"] == 2:
                    raise KeyboardInterrupt
                return extract(wave, config)
            with patch("tiny_ko_tts.prepare.extract", side_effect=interrupted):
                with self.assertRaises(KeyboardInterrupt):
                    prepare_split(args, c)
            committed = recover(output / "train.jsonl")
            self.assertEqual(len(committed), 1)
            self.assertNotIn("phonemes", committed[0])                # acoustic only: no tokens to go stale
            self.assertEqual(committed[0]["acoustic"], c.acoustic_fingerprint)
            self.assertEqual(committed[0]["provenance"]["reference_audio"], "reference.wav")
            self.assertEqual(committed[0]["normalized_key"], "key0")
            self.assertEqual(committed[0]["provenance"]["source_license"], "test-synthetic")
            first_path = output / committed[0]["path"]
            first_time = first_path.stat().st_mtime_ns
            with (output / "train.jsonl").open("ab") as stream:
                stream.write(b'{"interrupted":')
            args.resume = True
            with patch("tiny_ko_tts.prepare.extract", wraps=extract) as dsp:
                prepare_split(args, c)
                self.assertEqual(dsp.call_count, 1)
            self.assertEqual(first_path.stat().st_mtime_ns, first_time)
            self.assertEqual(len(recover(output / "train.jsonl")), 2)
            rejected = recover(output / "train.rejected.jsonl")
            self.assertEqual(len(rejected), 3)
            self.assertTrue(any("24000" in r["reason"] for r in rejected))
            self.assertTrue(json.loads((output / "train.preparation.json").read_text())["complete"])
            stored = torch.load(first_path, weights_only=True)
            self.assertEqual(set(stored), {"wave", "mel", "prosody", "speaker"})
            voiced = stored["prosody"][:, 1].bool()
            self.assertGreater(int(voiced.sum()), 10)
            self.assertLess(float(stored["prosody"][voiced, 0].abs().median()), 0.1)   # 200 Hz -> log(F0/200) = 0

    @unittest.skipUnless(importlib.util.find_spec("librosa"), "requires acoustic preparation")
    def test_parallel_preparation_keeps_first_accepted_duplicate(self):
        import soundfile as sf
        from tiny_ko_tts.prepare import prepare_split

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            time = np.arange(12000) / 24000
            for tone in (180, 260):
                sf.write(root / f"{tone}.wav", .1 * np.sin(2 * np.pi * tone * time), 24000)
            rows = [{"id": name, "text": "안녕.", "voice_id": "ko", "audio": filename}
                    for name, filename in (("a", "absent.wav"), ("a", "180.wav"), ("a", "260.wav"), ("b", "260.wav"))]
            source = root / "source.jsonl"
            source.write_text("".join(json.dumps(r) + "\n" for r in rows))
            for workers in (1, 2):
                output = root / str(workers)
                output.mkdir()
                args = SimpleNamespace(output=output, inputs=[source], split="train", text_column="text",
                                       speaker_column="voice_id", resume=False, workers=workers)
                prepare_split(args, Config())
            for journal in ("train.jsonl", "train.rejected.jsonl"):
                self.assertEqual((root / "1" / journal).read_bytes(), (root / "2" / journal).read_bytes())
            entries = recover(root / "2/train.jsonl")
            self.assertEqual([r["record_key"] for r in entries], ["0:1", "0:3"])
            for row in entries:
                a, b = (torch.load(root / str(n) / row["path"], weights_only=True) for n in (1, 2))
                for feature in ("wave", "mel", "prosody"):
                    self.assertTrue(torch.equal(a[feature], b[feature]))


if __name__ == "__main__":
    unittest.main()
