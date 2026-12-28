"""음절 CTC로 한국어 음성의 음소 길이를 구한다. 학습 자료를 만들 때만 쓴다.

kresnik/wav2vec2-large-xlsr-korean(Apache-2.0)은 음절 1,202개를 내는 CTC 인식기다. 이것으로 음절이 시작하는 때를 찾고,
음절 안은 초성, 중성, 종성의 흔한 비율로 나눈다. 그 결과를 첫 라벨로 삼아 refine.py가 우리 음성만으로 음소 분류기를
학습하고 경계를 다시 맞춘다. 인식기의 가중치와 출력은 TTS 모델에 들어가지 않는다.

쉼과 묶음 처리(assemble, silence_mask)는 tiny-voca-nl의 src/tiny_voca/align.py(Apache-2.0)를 음절 단위로 고친 것이다.

1. 음절마다 후보 글자(맞춤법 표기, 발음 표기, 인식기에 없으면 가까운 음절)의 확률을 더해 한 열을 만든다.
2. 그 열로 CTC Viterbi를 돌려 음절이 처음 나오는 프레임(20 ms)을 얻는다.
3. 단어 사이에 소리가 없는 구간이 길면 그 자리의 쉼 토큰(문장 끝, 구두점, 빈칸)에 준다.
4. 음절 구간을 자모로 나눈다. 모든 음소는 한 프레임 이상이고, 합은 전체 프레임 수와 같다.
"""

from dataclasses import dataclass
import math
import unicodedata

import numpy as np

from .text import FRICATIVES, ONSETS, PHONE_SET, PUNCTUATION, SP, UNK, VOICELESS, VOWEL_SET

ALIGNER_MODEL = "kresnik/wav2vec2-large-xlsr-korean"
ALIGNER_REVISION = "629c9a3501c10ba128bf3fa1eebb12af3be03f61"
ALIGNER_RATE, ALIGNER_STRIDE, ALIGNER_CENTER = 16000, 320, 200
ALIGNMENT_VERSION = 1


@dataclass(frozen=True)
class AlignmentSettings:
    onset_offset_seconds: float = -0.041   # 음절이 시작하는 때 - 인식기가 그 음절을 처음 내는 프레임의 시작. 모음 뒤 무성 자음 56곳에서 잰 중앙값이다.
    min_pause_frames: int = 7              # 약 75 ms. 이보다 짧은 무음은 파열음의 막힘일 수 있어 옆 소리에 둔다.
    silence_below_peak_db: float = 45.0
    silence_above_floor_db: float = 8.0
    silence_ceiling_below_peak_db: float = 30.0
    energy_window: int = 512

    def to_dict(self):
        return {"alignment_version": ALIGNMENT_VERSION, "aligner": ALIGNER_MODEL, "revision": ALIGNER_REVISION, **self.__dict__}


def is_syllable(char):
    return "가" <= char <= "힣"


def syllable_groups(symbols):
    """토큰 목록을 음절로 묶는다. 음절마다 음소 토큰의 번호 목록을 돌려준다.

    소리 없는 첫소리 ㅇ에는 토큰이 없으므로 가운뎃소리가 바로 나오면 새 음절이다. 끝소리와 첫소리는 부호가 다르다.
    """
    onsets, groups, open_onset = frozenset(ONSETS), [], False
    for i, s in enumerate(symbols):
        if s in onsets or s == UNK:
            groups.append([i])
            open_onset = s != UNK
        elif s in VOWEL_SET:
            if open_onset:
                groups[-1].append(i)
            else:
                groups.append([i])
            open_onset = False
        elif s in PHONE_SET:
            groups[-1].append(i)
        else:
            open_onset = False
    return groups


def ctc_columns(blank, columns, repeats):
    """위치마다 다른 확률 열을 쓰는 CTC Viterbi. 음절별 (처음, 끝) 프레임을 돌려준다.

    blank [T], columns [T, K]는 로그 확률이다. repeats[k]가 참이면 앞 음절과 글자가 같아서 사이에 빈 기호가 있어야 한다.
    """
    frames, count = columns.shape
    if frames < count + int(np.sum(repeats)):
        raise ValueError("음절 수에 비해 소리가 짧다")
    states = 2 * count + 1
    emission = np.empty((frames, states))
    emission[:, ::2], emission[:, 1::2] = blank[:, None], columns
    skip = np.zeros(states, dtype=bool)
    skip[3::2] = ~np.asarray(repeats, dtype=bool)[1:]
    score = np.full(states, -np.inf)
    score[:2] = emission[0, :2]
    back = np.zeros((frames, states), dtype=np.int8)
    index = np.arange(states)
    for t in range(1, frames):
        one = np.concatenate(([-np.inf], score[:-1]))
        two = np.where(skip, np.concatenate(([-np.inf, -np.inf], score[:-2])), -np.inf)
        options = np.stack((score, one, two))
        choice = options.argmax(0)
        score = options[choice, index] + emission[t]
        back[t] = choice
    state = states - 1 if score[-1] >= score[-2] else states - 2
    if not np.isfinite(score[state]):
        raise ValueError("음절 순서에 맞는 경로가 없다")
    path = np.empty(frames, dtype=np.int64)
    for t in range(frames - 1, -1, -1):
        path[t] = state
        state -= int(back[t, state])
    spans = []
    for k in range(count):
        where = np.flatnonzero(path == 2 * k + 1)
        if not where.size:
            raise ValueError("정렬이 모든 음절을 지나지 않았다")
        spans.append((int(where[0]), int(where[-1])))
    return spans


def frame_energy_db(wave, hop, window=512):
    """음향 프레임마다 RMS 크기. 창의 가운데가 i * hop이다."""
    frames = len(wave) // hop
    padded = np.pad(np.asarray(wave, dtype=np.float64), (window // 2, window // 2))
    squares = np.concatenate(([0.0], np.cumsum(padded ** 2)))
    starts = np.arange(frames) * hop
    return 10 * np.log10(np.maximum((squares[starts + window] - squares[starts]) / window, 1e-12))


def silence_mask(level_db, settings):
    loud, floor = np.percentile(level_db, 95), np.percentile(level_db, 2)
    threshold = min(loud - settings.silence_ceiling_below_peak_db,
                    max(loud - settings.silence_below_peak_db, floor + settings.silence_above_floor_db))
    return level_db < threshold, float(threshold)


_ONSET_SHARE = {**{s: 0.30 for s in ONSETS}, **{s: 0.42 for s in VOICELESS}}


def split_syllable(symbols, group, start, end):
    """음절 구간 [start, end)를 자모에 나눈다. 다듬기 전의 첫 어림이다."""
    size, count = end - start, len(group)
    if size < count:
        raise ValueError("음절이 자모 수보다 짧다")
    share = [_ONSET_SHARE.get(symbols[i], 0.45 if symbols[i] in VOWEL_SET else 0.28) for i in group]
    exact = np.cumsum(share) / np.sum(share) * size
    bounds = np.maximum.accumulate(np.maximum(np.round(exact).astype(int), np.arange(1, count + 1)))
    bounds = np.minimum(bounds, size - np.arange(count - 1, -1, -1))
    return np.diff(np.concatenate(([0], bounds)))


def assemble(symbols, groups, spans, frames, silent, hop, sample_rate, settings):
    """모든 토큰의 길이(음향 프레임). 합은 frames와 같다."""
    count = len(groups)
    if count != len(spans) or count < 1:
        raise ValueError("음절 수가 정렬과 다르다")
    stride = ALIGNER_STRIDE / ALIGNER_RATE
    emission = np.array([first for first, _ in spans], dtype=np.float64) * stride
    sizes = np.array([len(g) for g in groups])
    seconds = np.arange(frames) * hop / sample_rate
    # 음절은 인식기가 그 음절을 낸 프레임을 반드시 가진다.
    keep = np.clip(np.round((emission + ALIGNER_CENTER / ALIGNER_RATE) * sample_rate / hop).astype(np.int64), 0, frames - 1)
    for k in range(1, count):
        keep[k] = max(keep[k], keep[k - 1] + max(1, sizes[k - 1]))
    if keep[-1] + sizes[-1] > frames:
        raise ValueError("음절 수에 비해 소리가 짧다")
    starts = np.minimum(np.searchsorted(seconds, emission + settings.onset_offset_seconds, side="left"), keep)
    begin, end = starts.copy(), np.append(starts[1:], frames)
    durations = np.zeros(len(symbols), dtype=np.int64)
    quiet = np.flatnonzero(silent[:keep[0]])
    begin[0] = quiet[-1] + 1 if quiet.size else 0
    durations[0] = begin[0]
    quiet = np.flatnonzero(silent[keep[-1] + 1:]) + keep[-1] + 1
    if quiet.size:
        end[-1] = quiet[0]
    for k in range(count - 1):
        left, right = groups[k][-1], groups[k + 1][0]
        quiet = np.flatnonzero(silent[keep[k] + 1:keep[k + 1]]) + keep[k] + 1
        if right > left + 1 and quiet.size and quiet[-1] - quiet[0] + 1 >= settings.min_pause_frames:
            end[k], begin[k + 1] = quiet[0], quiet[-1] + 1
        else:
            boundary = int(np.clip(starts[k + 1], keep[k] + 1, keep[k + 1]))
            end[k] = begin[k + 1] = boundary
    # 음소마다 한 프레임은 있어야 한다. 모자라면 옆에서 빌린다.
    for k in range(count):
        need = sizes[k] - (end[k] - begin[k])
        if need > 0:
            room = begin[k] - (end[k - 1] if k else 0)
            take = min(need, room)
            begin[k] -= take
            need -= take
            if need > 0:
                limit = begin[k + 1] if k + 1 < count else frames
                take = min(need, limit - end[k])
                end[k] += take
                need -= take
            if need > 0 and k + 1 < count and end[k + 1] - begin[k + 1] - need >= sizes[k + 1]:
                end[k] += need
                begin[k + 1] += need
                need = 0
            if need > 0:
                raise ValueError("음절이 자모 수보다 짧다")
    for k, group in enumerate(groups):
        durations[group] = split_syllable(symbols, group, int(begin[k]), int(end[k]))
        gap = (begin[k + 1] if k + 1 < count else frames) - end[k]
        if gap > 0:
            durations[group[-1] + 1] = gap      # 단어 사이에는 쉼 토큰이 하나만 있다
    if durations.sum() != frames or np.any(durations < 0) or any(durations[i] < 1 for g in groups for i in g):
        raise ValueError("길이가 음향 프레임을 덮지 않는다")
    return durations


def quality(symbols, durations, voiced, level_db, hop, sample_rate, confidence=None):
    """음성 자체와 견주어 정렬 하나를 잰다."""
    durations = np.asarray(durations)
    ends = np.cumsum(durations)
    starts = ends - durations
    phone_frames = np.array([d for s, d in zip(symbols, durations) if s in PHONE_SET or s == UNK])

    def voiced_share(wanted):
        total = hits = 0
        for symbol, start, end in zip(symbols, starts, ends):
            if wanted(symbol) and end - start >= 3:
                total += end - start - 2
                hits += float(voiced[start + 1:end - 1].sum())
        return round(hits / total, 4) if total else None

    pause = np.zeros(len(voiced), dtype=bool)
    for symbol, start, end in zip(symbols, starts, ends):
        if symbol not in PHONE_SET and symbol != UNK:
            pause[start:end] = True
    speech_seconds = float((~pause).sum() * hop / sample_rate)
    result = {
        "max_phone_frames": int(phone_frames.max()), "one_frame_phone_fraction": round(float((phone_frames == 1).mean()), 4),
        "phones_per_second": round(len(phone_frames) / max(speech_seconds, 1e-6), 2),
        "pause_frames": int(pause.sum()), "leading_frames": int(durations[0]), "trailing_frames": int(durations[-1]),
        "vowel_voiced": voiced_share(lambda s: s in VOWEL_SET), "voiceless_voiced": voiced_share(lambda s: s in VOICELESS),
        "pause_voiced": round(float(voiced[pause].mean()), 4) if pause.any() else None,
        "pause_level_db": round(float(level_db[pause].mean()), 1) if pause.any() else None,
        "speech_level_db": round(float(np.percentile(level_db[~pause], 95)), 1) if (~pause).any() else None}
    if confidence is not None:
        result.update(syllable_probability_mean=round(float(np.mean(confidence)), 4), weak_syllable_fraction=round(float(np.mean(np.asarray(confidence) < 0.1)), 4))
    return result


def boundary_offsets(symbols, durations, voiced, reach=6):
    """라벨 없이 재는 경계 오차. 모음과 무성 자음 사이에서는 음높이 추적기의 울림 표시가 바뀌어야 한다.
    정렬한 경계에서 가장 가까운 바뀜까지의 프레임 수를 모은다."""
    found = {"vowel_to_voiceless": [], "fricative_to_vowel": []}
    ends = np.cumsum(durations)
    active = [i for i, d in enumerate(durations) if d > 0]
    for a, b in zip(active[:-1], active[1:]):
        if symbols[a] in VOWEL_SET and symbols[b] in VOICELESS:
            kind, before = "vowel_to_voiceless", True
        elif symbols[a] in FRICATIVES and symbols[b] in VOWEL_SET:
            kind, before = "fricative_to_vowel", False
        else:
            continue
        boundary, best = int(ends[a]), None
        for shift in range(-reach, reach + 1):
            f = boundary + shift
            if 0 < f < len(voiced) and bool(voiced[f - 1]) == before and bool(voiced[f]) != before and (best is None or abs(shift) < abs(best)):
                best = shift
        found[kind].append(best)
    return found


class SyllableRecognizer:
    """로컬 캐시에서만 불러온다."""

    def __init__(self, device="mps"):
        import json
        from pathlib import Path
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import Wav2Vec2ForCTC
        self.torch, self.device = torch, torch.device(device)
        self.model = Wav2Vec2ForCTC.from_pretrained(ALIGNER_MODEL, revision=ALIGNER_REVISION, local_files_only=True).to(self.device).eval()
        self.vocabulary = json.loads(Path(hf_hub_download(ALIGNER_MODEL, "vocab.json", revision=ALIGNER_REVISION, local_files_only=True)).read_text(encoding="utf-8"))
        self.blanks = [self.vocabulary["[PAD]"], self.vocabulary["|"]]
        self.syllables = [s for s in self.vocabulary if is_syllable(s)]
        self._near = {}

    def nearest(self, syllable):
        """인식기에 없는 음절은 자모가 가장 많이 겹치는 음절들로 대신한다."""
        if syllable not in self._near:
            want = unicodedata.normalize("NFD", syllable)
            def score(other):
                have = unicodedata.normalize("NFD", other)
                return (2 * (want[1] == have[1]) + 2 * (want[0] == have[0]) + (want[2:] == have[2:]))
            best = max(map(score, self.syllables))
            self._near[syllable] = tuple(s for s in self.syllables if score(s) == best)[:12]
        return self._near[syllable]

    def candidates(self, spelled, pronounced):
        known = {s for s in (spelled, pronounced) if s in self.vocabulary}
        return tuple(sorted(known or set(self.nearest(pronounced))))

    def log_probs(self, wave, sample_rate):
        from scipy.signal import resample_poly
        factor = math.gcd(sample_rate, ALIGNER_RATE)
        audio = resample_poly(np.asarray(wave, dtype=np.float64), ALIGNER_RATE // factor, sample_rate // factor)
        audio = (audio - audio.mean()) / np.sqrt(audio.var() + 1e-7)
        with self.torch.inference_mode():
            values = self.torch.from_numpy(audio.astype(np.float32))[None].to(self.device)
            return self.model(values).logits[0].float().log_softmax(-1).cpu().numpy()

    def spans(self, wave, sample_rate, spelled, pronounced, silent=None, hop=256):
        """음절별 (처음, 끝) 프레임과 확률.

        이 인식기는 마지막 음절을 말이 끝난 때가 아니라 소리의 맨 끝에서 낸다(64문장에서 모두 그랬다). 그래서 소리를
        두 번 이어 붙여 넣고 앞쪽 것만 쓴다. 그러면 앞쪽의 마지막 음절은 끝 음절이 아니게 된다.
        silent(음향 프레임마다 참/거짓)를 주면 앞뒤 25 ms까지 모두 조용한 프레임에는 음절이 오지 못한다.
        """
        log_probs = self.log_probs(np.concatenate((wave, wave)), sample_rate)
        chosen = [self.candidates(a, b) for a, b in zip(spelled, pronounced)] * 2
        columns = np.stack([np.logaddexp.reduce(log_probs[:, [self.vocabulary[s] for s in c]], axis=1) for c in chosen], axis=1)
        blank = np.logaddexp.reduce(log_probs[:, self.blanks], axis=1)
        middle = round(len(wave) / sample_rate * ALIGNER_RATE / ALIGNER_STRIDE)      # 두 소리의 이음매
        columns = columns.copy()
        columns[middle:, :len(spelled)] -= 20.0
        columns[:middle, len(spelled):] -= 20.0
        if silent is not None:
            both, reach = np.concatenate((silent, silent)), int(np.ceil(0.025 * sample_rate / hop))
            centre = np.round((np.arange(len(blank)) * ALIGNER_STRIDE + ALIGNER_CENTER) / ALIGNER_RATE * sample_rate / hop).astype(int)
            near = np.clip(centre[:, None] + np.arange(-reach, reach + 1), 0, len(both) - 1)
            columns = columns - 20.0 * both[near].all(axis=1)[:, None]
        repeats = [False] + [bool(set(a) & set(b)) for a, b in zip(chosen[:-1], chosen[1:])]
        spans = ctc_columns(blank, columns, repeats)[:len(spelled)]
        return spans, [float(np.exp(columns[a:b + 1, k]).max()) for k, (a, b) in enumerate(spans)]


def align_utterance(recognizer, phonemized, wave, voiced, config, settings):
    """녹음 하나의 ``(토큰별 길이, 측정값)``. 맞출 수 없으면 ValueError를 낸다."""
    symbols, frames = phonemized.symbols, len(wave) // config.hop
    if len(wave) != frames * config.hop or len(voiced) != frames:
        raise ValueError("파형 길이가 frames * hop이 아니다")
    spelled = [c for c in phonemized.spoken if is_syllable(c)]
    pronounced = [c for c in phonemized.pronounced if is_syllable(c)]
    groups = syllable_groups(symbols)
    if not len(spelled) == len(pronounced) == len(groups):
        raise ValueError(f"음절 수가 다르다: 표기 {len(spelled)}, 발음 {len(pronounced)}, 토큰 {len(groups)}")
    level = frame_energy_db(wave, config.hop, settings.energy_window)
    silent, threshold = silence_mask(level, settings)
    spans, confidence = recognizer.spans(wave, config.sample_rate, spelled, pronounced, silent, config.hop)
    durations = assemble(symbols, groups, spans, frames, silent, config.hop, config.sample_rate, settings)
    qc = quality(symbols, durations, np.asarray(voiced) > 0.5, level, config.hop, config.sample_rate, confidence)
    qc["silence_threshold_db"] = round(threshold, 1)
    return durations.tolist(), qc
