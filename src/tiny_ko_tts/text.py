"""한국어 앞단: 글 -> 말하는 한글 문장 -> 발음 -> 토큰.

학습 자료를 만들 때와 합성할 때 같은 코드를 쓴다. 표준 라이브러리만 쓴다.

    normalize.spoken(글)      숫자, 단위, 영어, 기호를 한글로 푼다. 교사에게도 이 문장을 준다.
    g2p.pronounce(말)         음운 변동을 적용한 한글을 돌려준다.
    phonemize(글)             위 둘을 거쳐 토큰을 만든다.

토큰 번호는 0-16이 특수 기호와 구두점이고, 76번부터 첫소리, 가운뎃소리, 끝소리다. 17-75는 비워 둔다.
첫소리 ㅇ은 소리가 없으므로 토큰이 없다. 음운 변동을 거치면 끝소리는 일곱 개만 남는다.
단어 사이에는 쉴 수 있는 토큰이 하나만 온다. 구두점이 있으면 구두점, 없으면 <sp>다.
"""

from dataclasses import dataclass
import hashlib
import json
import unicodedata

FRONTEND_VERSION = 1
LANGUAGE = "ko-KR"
PAD, BOS, EOS, SP, UNK = "<pad>", "<bos>", "<eos>", "<sp>", "<unk>"
SPECIALS = (PAD, BOS, EOS, SP, UNK)
PUNCTUATION = (",", ".", "?", "!", ";", ":", '"', "'", "(", ")", "—", "…")
SPOKEN_PUNCTUATION = frozenset(",.?!…")  # spoken()이 남기는 구두점
_RESERVED = tuple(f"<reserved-{i}>" for i in range(len(SPECIALS) + len(PUNCTUATION), 76))
ONSETS = tuple(chr(c) for c in range(0x1100, 0x1113) if c != 0x110B)
VOWELS = tuple(chr(c) for c in range(0x1161, 0x1176))
_ALL_CODAS = tuple(chr(c) for c in range(0x11A8, 0x11C3))
CODAS = tuple("\u11a8\u11ab\u11ae\u11af\u11b7\u11b8\u11bc")  # ㄱ ㄴ ㄷ ㄹ ㅁ ㅂ ㅇ
PHONES = ONSETS + VOWELS + CODAS
SYMBOLS = SPECIALS + PUNCTUATION + _RESERVED + ONSETS + VOWELS + _ALL_CODAS
SYMBOL_TO_ID = {symbol: index for index, symbol in enumerate(SYMBOLS)}
PHONE_SET = frozenset(PHONES)
VOWEL_SET = frozenset(VOWELS)
PHONE_IDS = frozenset(SYMBOL_TO_ID[p] for p in PHONES) | {SYMBOL_TO_ID[UNK]}
VOWEL_IDS = frozenset(SYMBOL_TO_ID[v] for v in VOWELS)
# 소리 자체에 성대 울림이 없는 첫소리. 예사소리는 모음 사이에서 울리므로 뺀다.
VOICELESS = frozenset("\u1101\u1104\u1108\u1109\u110a\u110d\u110e\u110f\u1110\u1111")
# 이 첫소리 뒤의 높은 모음은 자주 울림을 잃는다("스크린", "시작", "축하"). 교사 음성에서 절반쯤이 그랬다.
DEVOICING_IDS = frozenset(SYMBOL_TO_ID[s] for s in "\u1109\u110a\u110e\u110f\u1110\u1111\u1112")    # ㅅ ㅆ ㅊ ㅋ ㅌ ㅍ ㅎ
HIGH_VOWEL_IDS = frozenset(SYMBOL_TO_ID[s] for s in "\u1173\u1175\u116e\u1171\u1172")                # ㅡ ㅣ ㅜ ㅟ ㅠ
FRICATIVES = frozenset("\u1109\u110a")
assert SYMBOL_TO_ID["\u1100"] == 76 and len(SYMBOLS) == 142


class NothingToPronounce(ValueError):
    """읽을 글자가 없다."""


@dataclass(frozen=True)
class Phonemized:
    symbols: tuple
    ids: tuple
    stress: tuple      # 한국어에는 쓰지 않는다. 항상 0이다.
    unknown: tuple     # 토큰으로 바꾸지 못한 글자
    spoken: str = ""   # 숫자와 영어를 한글로 푼 문장
    pronounced: str = ""  # 음운 변동을 적용한 문장

    def __len__(self):
        return len(self.ids)


def tokenize(pronounced, spoken=""):
    """발음 한글(한글, 빈칸, 구두점)을 토큰으로 바꾼다."""
    symbols, unknown, gap = [BOS], [], False
    for char in pronounced:
        if char.isspace():
            gap = True
            continue
        if char in PUNCTUATION:
            if symbols[-1] in PUNCTUATION:  # "?!"나 "!!"는 앞의 것만 남긴다
                pass
            elif symbols[-1] != BOS:
                symbols.append(char)
            gap = False
            continue
        if gap and symbols[-1] in PHONE_SET | {UNK}:
            symbols.append(SP)
        gap = False
        for jamo in unicodedata.normalize("NFD", char):
            if jamo == "\u110b":
                continue
            if jamo in PHONE_SET:
                symbols.append(jamo)
            else:
                unknown.append(char)
                symbols.append(UNK)
                break
    symbols.append(EOS)
    if not any(s in PHONE_SET or s == UNK for s in symbols):
        raise NothingToPronounce("읽을 글자가 없습니다")
    return Phonemized(tuple(symbols), tuple(SYMBOL_TO_ID[s] for s in symbols), (0,) * len(symbols), tuple(unknown), spoken, pronounced)


def phonemize(text, words=None, on_unknown=None):
    """``words``는 고유명사 읽기({"GeekNews": "긱뉴스"}), ``on_unknown``은 사전에 없는 영어 낱말을 받는 함수다."""
    from .g2p import pronounce
    from .normalize import spoken
    if not isinstance(text, str) or not text.strip():
        raise NothingToPronounce("글이 비어 있습니다")
    said = spoken(text, words, on_unknown)
    return tokenize(pronounce(said), said)


def must_voice(token_ids):
    """토큰마다 반드시 울려야 하는지. 울림을 잃을 수 있는 모음은 뺀다. 모델과 ONNX도 같은 규칙을 쓴다."""
    previous = [0, *token_ids[:-1]]
    return [t in VOWEL_IDS and not (t in HIGH_VOWEL_IDS and p in DEVOICING_IDS) for p, t in zip(previous, token_ids)]


def frontend_identity(language=LANGUAGE):
    if language != LANGUAGE:
        raise ValueError(f"unsupported language {language!r}")
    return {"phonemizer": "tiny-ko", "frontend_version": FRONTEND_VERSION, "symbols": list(SYMBOLS)}


def frontend_revision():
    """발음 규칙과 사전 파일의 해시. 정렬 결과가 어떤 규칙으로 만들어졌는지 남겨, 규칙이 바뀌면 다시 만들게 한다.
    합성할 때는 보지 않는다. 사전에 낱말을 더해도 이미 학습한 모델을 쓸 수 있어야 하기 때문이다."""
    from pathlib import Path
    digest, folder = hashlib.sha256(), Path(__file__).parent
    for name in ("g2p.py", "lexicon.json", "normalize.py", "pronunciation.json"):
        digest.update((folder / name).read_bytes())
    return digest.hexdigest()


def frontend_fingerprint(language=LANGUAGE):
    """토큰 목록과 앞단 버전. 규칙을 고쳐 토큰이 달라지면 FRONTEND_VERSION을 올린다."""
    return hashlib.sha256(json.dumps(frontend_identity(language), sort_keys=True, ensure_ascii=False).encode()).hexdigest()
