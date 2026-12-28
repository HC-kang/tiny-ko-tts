"""PyTorch 체크포인트(inference.pt)로 합성한다.

    python -m tiny_ko_tts.infer --checkpoint inference.pt --text "안녕하세요." --output hello.wav

tiny-voca-nl의 src/tiny_voca/infer.py(Apache-2.0)에서 옮겼다. 고친 것: 한국어 앞단만 쓰고, 문장 나누기는 ONNX 추론과 함께
쓰도록 onnx_infer.py로 옮겼다.
"""

import argparse
from pathlib import Path
import torch

from .config import CHECKPOINT_FORMAT, Config
from .model import TinyVoca, UtteranceTooLong
from .onnx_infer import PEAK, limit_peak, read_text, readable
from .text import frontend_fingerprint


def load_model(path, device="cpu"):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format_version") != CHECKPOINT_FORMAT or "model" not in state:
        raise ValueError("unsupported checkpoint format; expected an inference.pt written by tiny_ko_tts.train")
    if state["frontend"]["fingerprint"] != frontend_fingerprint():
        raise ValueError("checkpoint was trained with a different phoneme inventory/front end")
    model = TinyVoca(Config.from_dict(state["config"]))
    model.load_state_dict(state["model"], strict=True)
    model.checkpoint_step = state.get("step")
    if "duration_scale" in state:
        model.duration_scale.copy_(torch.tensor(state["duration_scale"]))
    return model.to(device).eval()


def _voice(model, phones, voice, speed, pitch_shift, seed, pitch_range):
    """Phonemes -> (float waveform tensor, details): one call of the model."""
    device = next(model.parameters()).device
    speaker = model.config.speakers.index(model.config.speakers[0] if voice is None else voice)
    audio, lengths, details = model.synthesize(
        torch.tensor([phones.ids], device=device), torch.tensor([phones.stress], device=device), torch.tensor([len(phones)], device=device),
        torch.tensor([speaker], device=device), speed, pitch_shift, seed, pitch_range)
    if not torch.isfinite(audio).all():
        raise RuntimeError("model produced non-finite audio")
    return audio[0, :int(lengths[0])].cpu(), details


def speak(model, text, voice=None, speed=1.0, pitch_shift=0.0, seed=0, pitch_range=1.0):
    """One utterance: text -> (float waveform tensor, phonemized text, details).
    The audio is the model's output as it is and can peak above 1.0 (see
    ``limit_peak``). ``speak_text`` reads text of any length."""
    phones = readable(text)
    if len(phones) > model.config.max_tokens:
        raise ValueError("text is too long for one utterance; speak_text splits it into sentences")
    wave, details = _voice(model, phones, voice, speed, pitch_shift, seed, pitch_range)
    return wave, phones, details


def speak_text(model, text, voice=None, speed=1.0, pitch_shift=0.0, seed=0, pitch_range=1.0, peak=PEAK):
    """Text of any length -> (float waveform tensor, phonemized utterances).

    The text is read sentence by sentence and the audio is joined; sentence n
    uses ``seed + n``. The audio is scaled down as a whole when it peaks above
    ``peak``; ``peak=None`` returns the model's output as it is."""
    def synthesize(phones, index):
        try:
            return _voice(model, phones, voice, speed, pitch_shift, seed + index, pitch_range)[0]
        except UtteranceTooLong:
            return None
    waves, spoken = read_text(text, synthesize, model.config.max_tokens)
    wave = torch.cat(waves)
    return (wave if peak is None else limit_peak(wave, peak)), spoken


def main():
    parser = argparse.ArgumentParser(description="Generate speech from a trained inference checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="Text of any length; it is read sentence by sentence")
    source.add_argument("--text-file", type=Path, help="Read the text from a file (UTF-8)")
    parser.add_argument("--voice", help="Voice name (defaults to the first voice in the checkpoint)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--speed", type=float, default=1)
    parser.add_argument("--pitch-shift", type=float, default=0, help="Added to log F0 (0.058 is about one semitone)")
    parser.add_argument("--pitch-range", type=float, default=1, help="Scale pitch movement around the utterance mean (1 = as predicted)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    import soundfile as sf
    model = load_model(args.checkpoint, args.device)
    if args.voice is not None and args.voice not in model.config.speakers:
        parser.error(f"choose a voice from {model.config.speakers}")
    text = args.text if args.text is not None else args.text_file.read_text(encoding="utf-8")
    raw, spoken = speak_text(model, text, args.voice, args.speed, args.pitch_shift, args.seed, args.pitch_range, peak=None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Float samples, never above PEAK: a later conversion to 16-bit does not clip.
    sf.write(args.output, limit_peak(raw).numpy(), model.config.sample_rate, subtype="FLOAT")
    for phones in spoken:
        print(phones.pronounced + (f"  (빠진 글자: {' '.join(phones.unknown)})" if phones.unknown else ""))
    print(f"{args.output}: {len(raw) / model.config.sample_rate:.2f}초, 문장 {len(spoken)}개, 최대 크기 {float(raw.abs().max()):.3f}")


if __name__ == "__main__":
    main()
