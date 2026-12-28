"""고정한 평가 문장으로 여러 모델을 같은 방법으로 잰다.

    synth   한 모델로 평가 문장을 모두 읽혀 runs/eval/<이름>/<id>.wav를 만든다.
    score   모든 모델의 음성을 Whisper large-v3-turbo로 받아써 문자 오류율을 잰다(GPU).
    voices  합성한 소리가 어느 교사 목소리에 가까운지 잰다(GPU).
    speed   CPU 합성 속도를 잰다. 다른 부하가 섞이므로 부하도 적는다.

모든 모델은 숫자와 영어를 한글로 푼 같은 문장(spoken)을 받는다.
"""
import argparse, json, os, time
from pathlib import Path
import numpy as np
import soundfile as sf

RATE = 24000


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").split("\n") if line.strip()]


def trim(x):
    loud = np.flatnonzero(np.abs(x) >= 0.008)
    return x[max(0, loud[0] - 2400):loud[-1] + 4300] if len(loud) else x


class Checkpoint:
    """학습 중인 체크포인트(inference.pt)를 CPU에서 그대로 돌린다. ONNX로 바꾸기 전의 확인용이다."""

    def __init__(self, path, threads=0):
        import torch
        from tiny_ko_tts.infer import load_model, speak
        path, _, self.voice = path.partition("@")
        if threads:
            torch.set_num_threads(threads)
        self.model, self.speak = load_model(path, "cpu"), speak

    def __call__(self, text):
        return np.asarray(self.speak(self.model, text, self.voice or None)[0]).ravel()


class Ours:
    def __init__(self, path, threads=0):
        from tiny_ko_tts.onnx_infer import Synthesizer, readable
        path, _, self.voice = path.partition("@")
        self.model, self.read = Synthesizer(path, threads), readable

    def __call__(self, text):
        return self.model.synthesize(self.read(text), self.voice or None)[0]


def build(system, threads=0):
    kind, _, value = system.partition(":")
    return {"ours": Ours, "checkpoint": Checkpoint}[kind](value, threads)


def synth(a):
    out = a.output / a.name
    out.mkdir(parents=True, exist_ok=True)
    sentences = rows(a.sentences)
    if a.system.startswith("teacher:"):
        from teacher import Teacher
        teacher = Teacher(a.system.partition(":")[2])
        order = sorted(sentences, key=lambda r: len(r["spoken"]))
        for s in range(0, len(order), 32):
            part = order[s:s + 32]
            for r, (wave, _) in zip(part, teacher.read([r["spoken"] for r in part], a.temperature, a.penalty, seed=900 + s)):
                sf.write(out / f"{r['id']}.wav", trim(wave), RATE, subtype="PCM_16")
        return
    model = build(a.system)
    for r in sentences:
        wave = trim(model(r["spoken"]))
        sf.write(out / f"{r['id']}.wav", wave * min(1.0, 0.99 / max(1e-6, float(np.abs(wave).max()))), RATE, subtype="PCM_16")


def score(a):
    from qc import compare
    from speech_metrics import acoustics_many, transcribe
    sentences = rows(a.sentences)
    result = json.loads((a.output / "scores.json").read_text()) if (a.output / "scores.json").exists() else {}
    for name in a.names:
        paths = [a.output / name / f"{r['id']}.wav" for r in sentences]
        if a.rescore:       # 받아쓴 글은 그대로 두고 채점만 다시 한다
            old = {d["id"]: d for d in result[name]["detail"]}
            heard = [{"text": old[r["id"]]["heard"]} for r in sentences]
            sound = [{"seconds": old[r["id"]]["seconds"], "f0_median": old[r["id"]]["f0"], "f0_std_semitones": old[r["id"]]["f0_std"]} for r in sentences]
        else:
            heard, sound = transcribe(paths), acoustics_many(paths, 10)
        totals, kinds, detail = np.zeros(3), {}, []
        for r, h, m in zip(sentences, heard, sound):
            wrong, size, spelling = compare(r["spoken"], h["text"])
            totals += (wrong, size, spelling)
            k = kinds.setdefault(r["category"], [0, 0])
            k[0] += wrong
            k[1] += size
            detail.append({"id": r["id"], "errors": wrong, "syllables": size, "heard": h["text"], "seconds": m["seconds"], "f0": m["f0_median"], "f0_std": m["f0_std_semitones"]})
        rng = np.random.default_rng(0)
        e, n = np.array([d["errors"] for d in detail]), np.array([d["syllables"] for d in detail])
        draws = rng.integers(len(e), size=(2000, len(e)))
        spread = np.percentile(e[draws].sum(1) / n[draws].sum(1), (2.5, 97.5))
        result[name] = {"sentences": len(sentences), "cer_pronounced": round(float(totals[0] / totals[1]), 4), "cer_95": [round(float(x), 4) for x in spread],
                        "cer_spelled": round(float(totals[2] / totals[1]), 4), "perfect": int((e == 0).sum()), "by_category": {k: round(v[0] / v[1], 4) for k, v in kinds.items()},
                        "syllables_per_second": round(float(n.sum() / sum(d["seconds"] for d in detail)), 2), "detail": detail}
        print(name, {k: v for k, v in result[name].items() if k != "detail"}, flush=True)
    (a.output / "scores.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))


def voices(a):
    """합성한 소리가 어느 교사 목소리에 가장 가까운지. 목소리가 셋인 모델이 목소리를 섞지 않는지 본다(GPU)."""
    from qc import centre, embeddings
    from voices import BASE, load
    centres = {v: centre(Path("data/teacher") / v) for v in a.voices}
    model = load(BASE)
    for name in a.names:
        paths = sorted((a.output / name).glob("*.wav"))[:a.count]
        found = np.stack(embeddings(paths, model))
        table = np.stack([found @ c for c in centres.values()], axis=1)
        nearest = [list(centres)[i] for i in table.argmax(1)]
        print(json.dumps({"name": name, "sentences": len(paths), "nearest": {v: nearest.count(v) for v in centres},
                          "similarity": {v: round(float(x), 4) for v, x in zip(centres, table.mean(0))}}, ensure_ascii=False), flush=True)


def speed(a):
    texts = [r["spoken"] for r in rows(a.sentences)][:a.count]
    for system in a.names:
        for threads in (1, 4):
            model = build(system, threads)
            for t in texts[:5]:
                model(t)
            best = []
            for t in texts:
                runs = []
                for _ in range(3):
                    start = time.perf_counter()
                    wave = model(t)
                    runs.append(time.perf_counter() - start)
                best.append((min(runs), len(wave) / RATE))
            spent, audio = map(sum, zip(*best))
            print(json.dumps({"system": system, "threads": threads, "sentences": len(texts), "audio_seconds": round(audio, 1), "rtf": round(spent / audio, 4),
                              "faster_than_real_time": round(audio / spent, 1), "median_ms": round(1000 * float(np.median([b[0] for b in best])), 1), "load": round(os.getloadavg()[0], 1)}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("synth", "score", "voices", "speed"))
    p.add_argument("--voices", nargs="+", default=["C", "E", "H"])
    p.add_argument("--sentences", type=Path, default=Path("data/sentences/test.jsonl"))
    p.add_argument("--output", type=Path, default=Path("runs/eval"))
    p.add_argument("--name")
    p.add_argument("--system", help="ours:<onnx>@<목소리>, checkpoint:<inference.pt>@<목소리>, teacher:<기준 음성>")
    p.add_argument("--names", nargs="+")
    p.add_argument("--rescore", action="store_true")
    p.add_argument("--count", type=int, default=40)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--penalty", type=float, default=1.05)
    a = p.parse_args()
    {"synth": synth, "score": score, "voices": voices, "speed": speed}[a.stage](a)
