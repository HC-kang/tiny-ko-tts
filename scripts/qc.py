"""교사 음성을 검수한다. 통과한 것만 다듬어 학습 입력으로 쓴다.

    measure   받아쓰기, 음높이, 무음, 음량, 목소리 유사도를 잰다. 문장마다 한 줄씩 덧붙이므로 이어갈 수 있다(GPU).
    finish    기준을 걸러 버릴 것을 정하고, 통과한 음성의 앞뒤 무음을 자르고 음량을 맞춰 쓴다(CPU).

받아쓰기 비교: Whisper는 숫자를 아라비아 숫자로 적으므로 양쪽을 normalize.spoken으로 한글로 풀고, 소리가 같은 표기 차이를
오류로 세지 않도록 g2p.pronounce를 거친 발음끼리 비교한다. 맞춤법 그대로 비교한 값도 함께 적는다.
"""
import argparse, json, re, time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import numpy as np
import soundfile as sf
from speech_metrics import acoustics, edits, hangul, transcribe

RATE = 24000
LIMITS = {"cer": 0.08, "short_errors": 0, "gap": 1.3, "rate": (3.8, 10.5), "peak": 0.999, "floor_db": -38, "pitch_semitones": 4.0,
          "similarity_drop": 4.0, "lead": 1.0, "margin": 0.0}
LEAD, TAIL, LEVEL_DB = 0.10, 0.18, -21.0


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").split("\n") if line.strip()]


def compare(said, heard):
    """(발음 오류 수, 발음 음절 수, 표기 오류 수).

    받아쓰기의 표기 버릇은 오류로 세지 않는다. Whisper는 "1936,000원"처럼 쉼표를 잘못 찍고, "예요"를 "에요"로, mg/dL를 "mg·dL"로 적는다.
    "24시간"은 처음에 "스물네 시간"으로 읽혔고 2026-12-26 18시 뒤로는 "이십사 시간"으로 읽는다. 받아쓰기로는 둘을 가릴 수 없어 같은 것으로 본다.
    띄어쓰기도 마음대로 한다. 발음 규칙은 띄어쓰기에 따라 달라지므로("종합 검진"과 "종합검진"), 빈칸을 모두 지우고 견준 값과 비교해 작은 쪽을 쓴다.
    """
    from tiny_ko_tts.g2p import pronounce
    from tiny_ko_tts.normalize import spoken
    heard = re.sub(r"(?<=\d),(?=\d)", "", heard)
    heard = re.sub(r"(?<=g)\s?(?:·|per)\s?(?:dL|deciliter)", "/dL", heard)
    said, text = (re.sub("스물네 시간", "이십사 시간", re.sub("예요", "에요", x)) for x in (said, spoken(heard) if heard.strip() else ""))
    a, b = hangul(pronounce(said)), hangul(pronounce(text)) if text else ""
    wrong = edits(a, b)
    if wrong and text:
        wrong = min(wrong, edits(*(hangul(pronounce(x.replace(" ", ""))) for x in (said, text))))
    return wrong, len(a), edits(hangul(said), hangul(text))


def embeddings(paths, model):
    import mlx.core as mx
    out = []
    for path in paths:
        wave, _ = sf.read(path, dtype="float32")
        v = model.extract_speaker_embedding(mx.array(wave))
        v = np.array(v.astype(mx.float32)).ravel()
        out.append(v / np.linalg.norm(v))
    return out


def windows(wave, size=3 * RATE, count=4):
    """처음부터 끝까지 고르게 놓은 3초 창. 읽는 도중에 목소리가 바뀌는지 본다. 짧은 소리는 통째로 하나다."""
    if len(wave) <= size:
        return [wave]
    return [wave[int(s):int(s) + size] for s in np.linspace(0, len(wave) - size, count)]


def measure_windows(folder, identifiers, voice):
    import mlx.core as mx
    (folder / "windows").mkdir(exist_ok=True)
    for k in identifiers:
        wav, out = folder / "wav" / f"{k}.wav", folder / "windows" / f"{k}.npy"
        if out.exists() and out.stat().st_mtime > wav.stat().st_mtime:
            continue
        wave, _ = sf.read(wav, dtype="float32")
        found = [np.array(voice.extract_speaker_embedding(mx.array(w)).astype(mx.float32)).ravel() for w in windows(wave)]
        np.save(out, np.stack([v / np.linalg.norm(v) for v in found]).astype(np.float16))


def centre(folder):
    """목소리의 중심. 다른 목소리로 넘어간 것이 섞여 있어도 되게 중앙값을 쓴다."""
    middle = np.median(np.stack([np.load(p).astype(np.float32) for p in sorted((folder / "vectors").glob("*.npy"))]), axis=0)
    return middle / np.linalg.norm(middle)


def takes(folder):
    """문장마다 지금 음성이 몇 번째로 만든 것인지. 다시 만든 음성을 옛 측정값으로 통과시키지 않으려고 센다."""
    return Counter(r["id"] for r in rows(folder / "generated.jsonl"))


def measure(args):
    folder = args.folder
    latest = {r["id"]: r for r in rows(folder / "generated.jsonl")}
    take = takes(folder)
    journal = folder / "measured.jsonl"
    done = {r["id"]: r.get("take", 1) for r in rows(journal)} if journal.exists() else {}
    todo = [r for r in latest.values() if done.get(r["id"]) != take[r["id"]]]
    print(json.dumps({"todo": len(todo), "done": len(done)}), flush=True)
    from voices import BASE, load
    voice = load(BASE)
    start = time.time()
    with ProcessPoolExecutor(args.workers) as pool, journal.open("a", encoding="utf-8") as stream:
        for s in range(0, len(todo), 200):
            part = [r for r in todo[s:s + 200]]
            real = [r for r in part if r["seconds"] >= 0.25]
            paths = [folder / "wav" / f"{r['id']}.wav" for r in real]
            pending = pool.map(acoustics, paths, chunksize=4)
            heard, vectors = transcribe(paths), embeddings(paths, voice)
            found = {r["id"]: (a, h, v) for r, a, h, v in zip(real, pending, heard, vectors)}
            for r in part:
                record = {"id": r["id"], "attempt": r["attempt"], "take": take[r["id"]], "ended": r["ended"]}
                if r["id"] in found:
                    a, h, v = found[r["id"]]
                    record.update(a, heard=h["text"], logprob=h["avg_logprob"], voice=[round(float(x), 4) for x in v] if args.keep_vectors else None)
                    record["_v"] = v
                else:
                    record["empty"] = True
                vector = record.pop("_v", None)
                if vector is not None:
                    np.save(folder / "vectors" / f"{r['id']}.npy", vector.astype(np.float16))
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            print(json.dumps({"measured": min(s + 200, len(todo)), "of": len(todo), "seconds": round(time.time() - start)}), flush=True)
    measure_windows(folder, [r["id"] for r in latest.values() if r["seconds"] >= 0.25], voice)
    print(json.dumps({"windows": "끝", "seconds": round(time.time() - start)}, ensure_ascii=False), flush=True)


def trim(job, folder, out):
    identifier, lead, tail, _ = job
    wave, _ = sf.read(folder / "wav" / f"{identifier}.wav", dtype="float32")
    wave = wave - wave.mean()
    a, b = max(0, int((lead - LEAD) * RATE)), len(wave) - max(0, int((tail - TAIL) * RATE))
    wave = wave[a:b].copy()
    missing = int(max(0, LEAD - lead) * RATE)
    wave = np.pad(wave, (missing, int(max(0, TAIL - tail) * RATE)))
    fade = min(240, len(wave) // 4)
    wave[:fade] *= np.linspace(0, 1, fade)
    wave[-fade:] *= np.linspace(1, 0, fade)
    # 말하는 구간의 크기를 맞춘다. 조용한 틈은 빼고 잰다.
    frames = wave[:len(wave) // 480 * 480].reshape(-1, 480)
    level = 10 * np.log10(np.maximum((frames ** 2).mean(1), 1e-10))
    active = level[level > level.max() - 25]
    gain = min(10 ** ((LEVEL_DB - 10 * np.log10(np.mean(10 ** (active / 10)))) / 20), 0.95 / max(float(np.abs(wave).max()), 1e-6))
    sf.write(out / f"{identifier}.wav", wave * gain, RATE, subtype="PCM_16")
    return identifier, len(wave) / RATE


def finish(args):
    folder = args.folder
    texts = {r["id"]: r for r in rows(args.sentences)}
    latest = {r["id"]: r for r in rows(folder / "measured.jsonl")}
    latest = {k: v for k, v in latest.items() if k in texts}
    take = takes(folder)
    stale = [k for k, v in latest.items() if v.get("take", 1) != take[k]]
    if stale:
        raise SystemExit(f"{folder}: 다시 만든 음성 {len(stale)}개를 재지 않았다. measure를 먼저 돌린다")
    vectors = {k: np.load(folder / "vectors" / f"{k}.npy").astype(np.float32) for k, v in latest.items() if not v.get("empty")}
    own = centre(folder)
    similarity = {k: float(v @ own) for k, v in vectors.items()}
    # 함께 만드는 다른 목소리에 더 가까운 창이 하나라도 있으면, 읽는 도중 목소리가 옮겨 간 것이다.
    others = [centre(f) for f in args.others]
    margin = {}
    for k in vectors:
        near = np.load(folder / "windows" / f"{k}.npy").astype(np.float32)
        margin[k] = float(np.min(near @ own - np.max([near @ o for o in others], axis=0))) if others else 1.0
    # 짧은 소리일수록 유사도가 낮게 나오므로 길이 묶음마다 기준을 정한다.
    groups = {}
    for k, s in similarity.items():
        groups.setdefault(min(int(latest[k]["speech_seconds"] // 1.5), 5), []).append(s)
    floor = {g: float(np.median(v) - LIMITS["similarity_drop"] * 1.4826 * np.median(np.abs(np.array(v) - np.median(v)))) for g, v in groups.items()}
    pitch = float(np.median([v["f0_median"] for v in latest.values() if v.get("f0_median")]))
    kept, dropped, counts, errors, letters = [], [], Counter(), 0, 0
    for k, m in latest.items():
        reasons = []
        if m.get("empty"):
            reasons.append("빈 소리")
        else:
            said = texts[k]["spoken"]
            wrong, size, spelling = compare(said, m["heard"])
            rate = size / max(m["speech_seconds"] - m["pause_total"], 0.1)
            m.update(errors=wrong, syllables=size, spelling_errors=spelling, rate=round(rate, 2), similarity=round(similarity[k], 4))
            if not m["ended"]:
                reasons.append("끝나지 않음")
            if wrong > max(LIMITS["short_errors"], int(LIMITS["cer"] * size)):
                reasons.append("받아쓰기 불일치")
            if m["longest_gap"] > LIMITS["gap"]:
                reasons.append("긴 무음")
            if not LIMITS["rate"][0] <= rate <= LIMITS["rate"][1]:
                reasons.append("말 속도")
            if m["peak"] >= LIMITS["peak"]:
                reasons.append("깨짐")
            if m["floor_db"] > LIMITS["floor_db"] and m["longest_gap"] > 0.1:
                reasons.append("잡음")
            if m["f0_median"] is None or abs(12 * np.log2(m["f0_median"] / pitch)) > LIMITS["pitch_semitones"]:
                reasons.append("음높이")
            if similarity[k] < floor[min(int(m["speech_seconds"] // 1.5), 5)]:
                reasons.append("목소리 다름")
            m["margin"] = round(margin[k], 4)
            if margin[k] < LIMITS["margin"]:
                reasons.append("목소리 옮겨 감")
        if reasons:
            counts.update(reasons)
            dropped.append({"id": k, "reasons": reasons, "text": texts[k]["spoken"], "heard": m.get("heard"), "attempt": m["attempt"],
                            **{x: m.get(x) for x in ("seconds", "rate", "longest_gap", "f0_median", "similarity", "margin")}})
        else:
            kept.append(k)
            errors += m["errors"]
            letters += m["syllables"]
    out = folder / "clips"
    out.mkdir(exist_ok=True)
    jobs = [(k, latest[k]["lead"], latest[k]["tail"], None) for k in kept]
    with ProcessPoolExecutor(args.workers) as pool:
        seconds = dict(pool.map(partial(trim, folder=folder, out=out), jobs, chunksize=16))
    split = args.sentences.stem
    with (folder / f"{split}.jsonl").open("w", encoding="utf-8") as stream:
        for k in kept:
            r = texts[k]
            stream.write(json.dumps({"id": f"{args.voice}-{k}", "text_id": k, "split": split, "text": r["spoken"], "voice_id": args.voice, "audio": f"clips/{k}.wav",
                                     "origin": r["source"], "source_license": r["license"], "teacher_model": "Qwen3-TTS-12Hz-1.7B-Base-bf16"}, ensure_ascii=False) + "\n")
    (folder / f"{split}.dropped.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in dropped), encoding="utf-8")
    (folder / f"{split}.retry.json").write_text(json.dumps([r["id"] for r in dropped]))
    summary = {"split": split, "measured": len(latest), "kept": len(kept), "dropped": len(dropped), "kept_hours": round(sum(seconds.values()) / 3600, 3),
               "kept_cer": round(errors / max(letters, 1), 4), "reasons": dict(counts), "pitch_median_hz": pitch,
               "similarity_floor": {str(k): round(v, 3) for k, v in sorted(floor.items())}, "limits": LIMITS}
    (folder / f"{split}.qc.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("measure", "finish"))
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--sentences", type=Path, required=True)
    p.add_argument("--voice", help="학습 설정의 목소리 이름. finish에 필요하다")
    p.add_argument("--others", type=Path, nargs="*", default=[], help="함께 학습할 다른 목소리의 폴더")
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--keep-vectors", action="store_true")
    a = p.parse_args()
    if a.stage == "finish" and not a.voice:
        p.error("finish에는 --voice가 필요하다")
    (a.folder / "vectors").mkdir(parents=True, exist_ok=True)
    measure(a) if a.stage == "measure" else finish(a)
