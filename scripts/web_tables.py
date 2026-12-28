"""브라우저용 발음 처리(web/js/frontend.js)가 쓰는 표를 파이썬 코드에서 그대로 뽑는다.

    PYTHONPATH=src python scripts/web_tables.py > web/js/tables.js

정규식, 단위, 사전은 여기서 뽑고 규칙의 흐름만 frontend.js에 따로 적었다. normalize.py, g2p.py, 사전을 고치면 다시 만들고
scripts/web_parity.py로 두 코드의 결과가 같은지 본다.
"""
import json
import re

from tiny_ko_tts import g2p, normalize, text


def plain(value):
    if isinstance(value, re.Pattern):
        return {"re": value.pattern, "flags": "i" if value.flags & re.I else ""}
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def table(module, names):
    return {name.lstrip("_"): plain(getattr(module, name)) for name in names.split()}


tables = {
    "normalize": table(normalize, "ACRONYMS LOANWORDS LETTERS DIGITS NATIVE_ONES NATIVE_TENS COUNTERS _COUNTER _NOT_COUNTER UNITS _UNIT _SPACED CURRENCY NUM _FIXED _CODE _HANJA _SLANG _JAMO_NAMES _SPELL _LEADS"),
    "g2p": table(g2p, "_START _ANYWHERE _LONGEST _JOSA_RE _UI_NOUN _ISM _L_STEM _L_NOUN _L_NOUN_LONG _C_STEM _NM_STEM _NM_SUFFIX _WEAR _HUG _NEG _BOUND _FREE _L_VERB _COPULA_TIME"
                      " _SINO _SINO_WORD _NATIVE_WORD _NUMBER_TAIL _UNIT _DOSE _L_COUNTER _SINO_COUNTER _NOT_SUFFIX _OBSTRUENT _NOT_YO _NOT_STATION _N_COMPOUND _NOT_MEDICINE _NOT_YONG"
                      " _UI_CONTEXT _UI_UNIT _NI_VERB _WORK _ADNOMINAL _PREFIX_WORD _CODAS _NEUTRAL _LIAISON _TENSE _ASPIRATE _PLAIN_VOWEL"),
    "text": {"SYMBOLS": list(text.SYMBOLS), "PUNCTUATION": list(text.PUNCTUATION), "PHONES": list(text.PHONES)},
}
print("// scripts/web_tables.py가 만든다. 손으로 고치지 않는다.")
print("export default " + json.dumps(tables, ensure_ascii=False, separators=(",", ":")).replace("\u2028", "\\u2028").replace("\u2029", "\\u2029") + ";")
