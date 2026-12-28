"""목소리 후보를 글 설명만으로 만든다. 실제 사람의 녹음은 쓰지 않는다.

    design   설명마다 기준 음성을 여러 개 만든다(VoiceDesign).
    clone    고른 기준 음성으로 같은 문장 다섯 개를 읽힌다(Base). 본 학습 음성을 만드는 방법과 같다.
    pick     학습 음성에 쓸 기준 음성을 picked/<목소리>.wav와 .txt로 둔다. --extend가 있으면 뒤에 음성을 이어 붙인다.

GPU를 쓰므로 scripts/gpu.py로 실행한다. 이미 있는 파일은 건너뛴다.
"""
import argparse, json, time
from pathlib import Path
import mlx.core as mx
import numpy as np
import soundfile as sf
from huggingface_hub import snapshot_download

DESIGN = ("mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16", "7d3824abff87e49756bb0f83fb5411de75d160c4")
BASE = ("mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16", "a6eb4f68e4b056f1215157bb696209bc82a6db48")
OUT = Path("data/voices")

# 기준 문장. 상담 말투가 드러나고 여러 소리가 들어가게 직접 썼다.
REFERENCE = "네, 안녕하세요. 말씀해 주신 내용은 제가 차근차근 확인해 볼게요. 혹시 더 궁금하신 점이 있으면, 편하게 물어보셔도 괜찮습니다."
VOICES = {
    "A": ("차분한 30대 여성 상담원", "A Korean woman in her mid thirties working as a customer consultant. Calm, warm, mid-low pitched voice. "
          "Speaks naturally at an unhurried conversational pace with gentle, small intonation changes, like talking to one person. Clean studio recording, clear articulation, never theatrical."),
    "B": ("맑고 산뜻한 20대 후반 여성", "A Korean woman in her late twenties. Clear, light, friendly voice with medium pitch. Relaxed and polite service tone, "
          "natural everyday conversational rhythm, softly smiling but not excited. Clean studio recording, crisp consonants."),
    "C": ("낮고 믿음직한 40대 여성", "A Korean woman in her mid forties. Low, rich, steady voice that sounds trustworthy and patient. Slow to medium pace, "
          "soft falling sentence endings, quiet confidence, like an experienced counselor explaining something carefully. Dry studio recording."),
    "D": ("부드럽고 다정한 30대 여성", "A Korean woman in her early thirties with a soft, tender, slightly husky voice. Close and intimate but fully voiced, not whispering. "
          "Gentle, empathetic, natural conversation, relaxed phrasing. Quiet clean recording."),
    "E": ("담백한 안내 방송 여성", "A Korean female narrator in her thirties. Neutral, even, polished voice with medium pitch and very little emotion. "
          "Precise pronunciation, steady rhythm and consistent volume, modern voice assistant style, natural and not robotic. Clean studio recording."),
    "F": ("차분한 30대 남성 상담원", "A Korean man in his mid thirties working as a customer consultant. Calm, warm baritone. Natural conversational pace, "
          "polite and attentive, gentle intonation, like talking to one person. Clean studio recording, clear articulation, never theatrical."),
    "G": ("낮고 신뢰감 있는 40대 남성", "A Korean man in his late forties. Deep, low, smooth and trustworthy voice. Slow to medium pace, composed and patient, "
          "soft falling sentence endings, like a thoughtful documentary narrator speaking quietly. Dry studio recording."),
    "H": ("편안한 20대 후반 남성", "A Korean man in his late twenties. Light, clear, friendly tenor voice. Relaxed, polite everyday conversational tone, "
          "natural rhythm, approachable but not excited. Clean studio recording, crisp consonants."),
}
# 후보 비교용 문장 다섯 개. 교사에게는 숫자를 한글로 푼 문장을 준다.
LINES = [
    ("인사", "안녕하세요, 고객님. 오늘 상담을 도와드릴 담당자입니다. 만나서 반갑습니다."),
    ("안내", "지금은 문의가 많아 연결이 조금 늦어지고 있습니다. 잠시만 기다려 주시면, 순서대로 도와드리겠습니다."),
    ("숫자", "예약하신 날짜는 삼월 십사일 오후 두 시 삼십 분이고, 결제 금액은 삼만 팔천오백 원입니다."),
    ("질문", "혹시 지난번에 안내받으신 내용 중에, 이해가 잘 안 되는 부분이 있으셨어요?"),
    ("긴 설명", "환불은 신청하신 날부터 영업일 기준으로 삼 일에서 오 일 정도 걸립니다. 카드로 결제하셨다면 카드사 사정에 따라 며칠 더 늦어질 수 있는데요, 처리가 끝나면 문자로 바로 알려 드릴게요."),
]


def load(name):
    from mlx_audio.tts.utils import load_model
    return load_model(Path(snapshot_download(name[0], revision=name[1], local_files_only=True)))


def design(seeds):
    (OUT / "refs").mkdir(parents=True, exist_ok=True)
    jobs = [(v, s) for v in VOICES for s in range(seeds) if not (OUT / f"refs/{v}{s}.wav").exists()]
    if not jobs:
        return
    model = load(DESIGN)
    for s in sorted({s for _, s in jobs}):
        batch = [v for v, seed in jobs if seed == s]
        mx.random.seed(1000 + s)
        start = time.time()
        total = 0
        for r in model.batch_generate(texts=[REFERENCE] * len(batch), instructs=[VOICES[v][1] for v in batch], lang_code="korean", max_tokens=400):
            sf.write(OUT / f"refs/{batch[r.sequence_idx]}{s}.wav", np.array(r.audio, dtype=np.float32), r.sample_rate)
            total += r.samples / r.sample_rate
        print(json.dumps({"stage": "design", "seed": s, "batch": len(batch), "seconds": round(time.time() - start, 1), "audio": round(total, 1)}), flush=True)


def clone(picks):
    (OUT / "lines").mkdir(parents=True, exist_ok=True)
    model = load(BASE)
    for v, s in picks.items():
        audio, rate = sf.read(OUT / f"refs/{v}{s}.wav", dtype="float32")
        assert rate == 24000
        for attempt in range(4):    # 교사가 소리 없이 바로 끝내는 일이 있다. 빠진 문장만 씨앗을 바꿔 다시 만든다.
            todo = [i for i in range(len(LINES)) if not (OUT / f"lines/{v}{i}.wav").exists()]
            if not todo:
                break
            mx.random.seed(2000 + s + 100 * attempt)
            start, total = time.time(), 0
            for r in model.batch_generate(texts=[LINES[i][1] for i in todo], ref_audio=mx.array(audio), ref_text=REFERENCE, lang_code="korean", max_tokens=600):
                sf.write(OUT / f"lines/{v}{todo[r.sequence_idx]}.wav", np.array(r.audio, dtype=np.float32), r.sample_rate)
                total += r.samples / r.sample_rate
            print(json.dumps({"stage": "clone", "voice": v, "ref": s, "attempt": attempt, "asked": len(todo), "seconds": round(time.time() - start, 1), "audio": round(total, 1)}), flush=True)


def pick(picks, extend):
    """교사가 읽는 도중 다른 목소리로 옮겨 가면, 그 목소리로 잘 읽은 음성을 기준 음성 뒤에 붙여 붙잡아 둔다."""
    (OUT / "picked").mkdir(parents=True, exist_ok=True)
    for v, s in picks.items():
        audio, rate = sf.read(OUT / f"refs/{v}{s}.wav", dtype="float32")
        parts, text = [audio], REFERENCE
        for path, words in extend.get(v, []):
            more, other = sf.read(path, dtype="float32")
            assert rate == other == 24000
            parts += [np.zeros(int(0.35 * rate), dtype=np.float32), more]
            text += " " + words
        sf.write(OUT / f"picked/{v}.wav", np.concatenate(parts), rate, subtype="FLOAT")
        (OUT / f"picked/{v}.txt").write_text(text, encoding="utf-8")
        print(v, f"{sum(map(len, parts)) / rate:.1f}초", text)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("design", "clone", "pick"))
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--picks", type=json.loads, help='{"A": 0, ...}')
    p.add_argument("--extend", type=json.loads, default={}, help='{"C": [["<음성 파일>", "<읽은 글>"]]}')
    a = p.parse_args()
    if a.stage == "design":
        design(a.seeds)
    elif a.stage == "clone":
        clone(a.picks)
    else:
        pick(a.picks, a.extend)
