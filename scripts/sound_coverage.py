"""문장에 어떤 소리가 몇 번 나오는지 센다. 글자가 아니라 음운 변동을 거친 발음을 센다.

    .venv/bin/python scripts/sound_coverage.py data/sentences/train.jsonl
    .venv/bin/python scripts/sound_coverage.py data/sentences/train.jsonl --pilot --json data/sentences/coverage-pilot.json

세는 것: 자모, 음절(첫소리, 가운뎃소리, 끝소리의 조합), 끝소리와 다음 첫소리의 짝.
끝소리와 첫소리의 짝은 낱말 안과 낱말 사이(쉼 없이 빈칸만 있는 자리)를 따로 세고, 구두점을 사이에 둔 것은 세지 않는다.
"""
import argparse, collections, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from tiny_ko_tts.text import CODAS, ONSETS, SP, VOWELS, phonemize  # noqa: E402

LEAST_PHONE, LEAST_PAIR = 200, 20
ONSET_LETTERS = dict(zip(ONSETS, "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅈㅉㅊㅋㅌㅍㅎ"))
VOWEL_LETTERS = dict(zip(VOWELS, "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"))
CODA_LETTERS = dict(zip(CODAS, "ㄱㄴㄷㄹㅁㅂㅇ"))
NO_ONSET, NO_CODA = "없음", "없음"
# 외래어와 드문 낱말에서만 나오는 음절. 쥬, 츄, 셰, 계, 폐처럼 발음 규칙이 다른 음절로 바꾸는 것(주, 추, 세, 게, 페)은 넣지 않는다.
RARE = "뷰 퓨 튜 큐 듀 뮤 휴 슈 류 뉴 쇼 웨 궤 꿰 훼 왜 돼 괘 꽤 쾌 홰 쇄 쐐 얘 걔 예 례 의 쥐 퀴 튀 휘 뒤 귀 쉬 취 뷔 뉘 빼 뼈 뺨 뿌 뿔 쁘 삐 쪼 쭈 찌 찜 째 쩌 쯔 콰 쿼 쿠 켜 퍼 푀 묘 표 교 효".split()


def allowed_pairs():
    """음운 변동을 거친 뒤에 실제로 나올 수 있는 끝소리와 첫소리의 짝."""
    pairs = set()
    for coda in "ㄱㄷㅂ":  # 뒤 예사소리는 된소리가 되고, ㅎ은 거센소리로 합쳐지고, 콧소리 앞에서는 콧소리로 바뀐다
        pairs |= {(coda, onset) for onset in "ㄲㄸㅃㅆㅉㅊㅋㅌㅍ"}
    for coda in "ㄴㅁㅇ":  # 콧소리 뒤의 ㄹ은 ㄴ이 되거나 앞을 ㄹ로 바꾼다
        pairs |= {(coda, onset) for onset in "ㄱㄲㄴㄷㄸㅁㅂㅃㅅㅆㅈㅉㅊㅋㅌㅍㅎ"}
    pairs |= {("ㄹ", onset) for onset in "ㄱㄲㄷㄸㄹㅁㅂㅃㅅㅆㅈㅉㅊㅋㅌㅍㅎ"}
    return pairs | {("ㅇ", NO_ONSET)}


def syllables_of(symbols):
    """토큰을 (첫소리, 가운뎃소리, 끝소리, 앞과의 사이) 목록으로 묶는다. 사이는 '', ' ', '|'(구두점이나 처음)이다."""
    out, onset, gap = [], NO_ONSET, "|"
    for s in symbols:
        if s in ONSET_LETTERS:
            onset = ONSET_LETTERS[s]
        elif s in VOWEL_LETTERS:
            out.append([onset, VOWEL_LETTERS[s], NO_CODA, gap])
            onset, gap = NO_ONSET, ""
        elif s in CODA_LETTERS:
            out[-1][2] = CODA_LETTERS[s]
        else:
            gap, onset = " " if s == SP and gap == "" else "|", NO_ONSET
    return out


def count(symbol_lists):
    table = {name: collections.Counter() for name in ("첫소리", "가운뎃소리", "끝소리", "음절", "짝(낱말 안)", "짝(낱말 사이)")}
    for symbols in symbol_lists:
        before = None
        for onset, vowel, coda, gap in syllables_of(symbols):
            table["첫소리"][onset] += 1
            table["가운뎃소리"][vowel] += 1
            table["끝소리"][coda] += 1
            table["음절"][onset, vowel, coda] += 1
            if before and before != NO_CODA and gap != "|":
                table["짝(낱말 안)" if gap == "" else "짝(낱말 사이)"][before, onset] += 1
            before = coda
    return table


def letter(onset, vowel, coda=NO_CODA):
    """자모 셋을 한 글자로 합친다."""
    lead = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ".index("ㅇ" if onset == NO_ONSET else onset)
    tail = 0 if coda == NO_CODA else " ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ".index(coda)
    return chr(0xAC00 + (lead * 21 + "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ".index(vowel)) * 28 + tail)


def report(symbol_lists, least_phone=LEAST_PHONE, least_pair=LEAST_PAIR):
    t = count(symbol_lists)
    phones = {name: {x: t[name][x] for x in letters} for name, letters in
              (("첫소리", list(ONSET_LETTERS.values()) + [NO_ONSET]), ("가운뎃소리", VOWEL_LETTERS.values()), ("끝소리", list(CODA_LETTERS.values()) + [NO_CODA]))}
    pairs = t["짝(낱말 안)"] + t["짝(낱말 사이)"]
    kinds = {letter(o, v, c): n for (o, v, c), n in t["음절"].items()}
    open_syllables = collections.Counter()
    for (o, v, _), n in t["음절"].items():
        open_syllables[letter(o, v)] += n
    return {
        "문장": len(symbol_lists), "음절 수": sum(t["음절"].values()), "음절 종류": len(t["음절"]), "음절 종류(끝소리 뺌)": len(open_syllables),
        "자모": phones, "자모 최솟값": {name: min(c.items(), key=lambda kv: kv[1]) for name, c in phones.items()},
        "모자란 자모": {f"{name} {x}": n for name, c in phones.items() for x, n in c.items() if n < least_phone},
        "나올 수 있는 짝": len(allowed_pairs()),
        "모자란 짝": {f"{c}+{o}": pairs[c, o] for c, o in sorted(allowed_pairs()) if pairs[c, o] < least_pair},
        "낱말 안에서 모자란 짝": {f"{c}+{o}": t["짝(낱말 안)"][c, o] for c, o in sorted(allowed_pairs()) if t["짝(낱말 안)"][c, o] < least_pair},
        "예상하지 않은 짝": {f"{c}+{o}": n for (c, o), n in pairs.most_common() if (c, o) not in allowed_pairs() and t["짝(낱말 안)"][c, o]},
        "드문 음절": {s: open_syllables[s] or kinds.get(s, 0) for s in RARE},
        "음절 상위": collections.Counter(kinds).most_common(30),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--pilot", action="store_true", help="pilot 문장만 센다")
    parser.add_argument("--least", type=int, default=LEAST_PHONE)
    parser.add_argument("--least-pair", type=int, default=LEAST_PAIR)
    parser.add_argument("--json", type=Path)
    a = parser.parse_args()
    rows = [json.loads(line) for f in a.files for line in f.read_text(encoding="utf-8").splitlines()]
    rows = [r for r in rows if r.get("pilot")] if a.pilot else rows
    spoken = [phonemize(r["text"]) for r in rows]
    result = report([p.symbols for p in spoken], a.least, a.least_pair)
    result["모르는 글자가 있는 문장"] = [r["id"] for r, p in zip(rows, spoken) if p.unknown]
    result["말하는 글이 적힌 것과 다른 문장"] = [r["id"] for r, p in zip(rows, spoken) if p.spoken != r["spoken"]]
    text = json.dumps(result, ensure_ascii=False, indent=1)
    if a.json:
        a.json.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
