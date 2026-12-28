"""음성 파일을 재는 함수. 받아쓰기, 음높이, 말 속도, 무음, 음량, 목소리 유사도."""
import re
from concurrent.futures import ProcessPoolExecutor
import numpy as np

WHISPER = ("mlx-community/whisper-large-v3-turbo", "a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb")


def hangul(text):
    return re.sub(r"[^가-힣]", "", text)


def edits(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        previous, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (x != y))
    return row[-1]


def acoustics(path):
    """음높이 중앙값과 흔들림(반음), 무음, 음량. 프로세스 풀에서 돌린다."""
    import librosa, soundfile as sf
    wave, rate = sf.read(path, dtype="float32")
    rms = librosa.feature.rms(y=wave, frame_length=1024, hop_length=256)[0]
    level = 20 * np.log10(np.maximum(rms, 1e-7))
    peak = float(np.percentile(level, 95))
    loud = np.flatnonzero(level > peak - 35)
    first, last = (int(loud[0]), int(loud[-1])) if len(loud) else (0, 0)
    quiet = np.concatenate(([0], (level[first:last + 1] <= peak - 35).astype(int), [0]))
    edges = np.flatnonzero(np.diff(quiet))
    gaps = (edges[1::2] - edges[::2]) * 256 / rate
    f0, voiced, _ = librosa.pyin(wave, fmin=60, fmax=500, sr=rate, frame_length=1024, hop_length=512)
    f0 = f0[voiced & np.isfinite(f0)]
    semitones = 12 * np.log2(f0 / np.median(f0)) if len(f0) else np.zeros(1)
    return {"seconds": round(len(wave) / rate, 2), "speech_seconds": round((last - first + 1) * 256 / rate, 2),
            "f0_median": round(float(np.median(f0)), 1) if len(f0) else None, "f0_std_semitones": round(float(np.std(semitones)), 2),
            "f0_slope_p5_p95": [round(float(x), 1) for x in np.percentile(semitones, (5, 95))],
            "longest_gap": round(float(gaps.max()), 2) if len(gaps) else 0.0, "pause_total": round(float(gaps[gaps > 0.12].sum()), 2) if len(gaps) else 0.0,
            "level_db": round(peak, 1), "floor_db": round(float(np.percentile(level, 2)) - peak, 1), "peak": round(float(np.abs(wave).max()), 3),
            "lead": round(first * 256 / rate, 2), "tail": round(len(wave) / rate - (last + 1) * 256 / rate, 2)}


def acoustics_many(paths, workers=8):
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(acoustics, paths, chunksize=4))


def transcribe(paths):
    """Whisper large-v3-turbo 받아쓰기(MLX, 탐욕 해독)."""
    import mlx_whisper
    from huggingface_hub import snapshot_download
    model = snapshot_download(WHISPER[0], revision=WHISPER[1], local_files_only=True)
    out = []
    for path in paths:
        r = mlx_whisper.transcribe(str(path), path_or_hf_repo=model, language="ko", temperature=0.0, condition_on_previous_text=False)
        out.append({"text": r["text"].strip(), "avg_logprob": round(float(np.mean([s["avg_logprob"] for s in r["segments"]])), 3) if r["segments"] else None})
    return out
