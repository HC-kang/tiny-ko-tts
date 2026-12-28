"""글을 말하는 한글 문장으로 푼다.

    spoken("12/25(목) 15:30, 회원 120명")
    -> "십이월 이십오일 목요일 십오 시 삼십 분, 회원 백이십 명."

출력에는 한글 완성형 음절, 빈칸, 구두점 , . ? ! … 만 남는다. 맞춤법은 표준 표기를 지킨다.
발음은 g2p.pronounce()가 맡는다. 표준 라이브러리만 쓴다.

수를 읽는 방식은 다음과 같이 통일한다.
- 개수를 세는 단위 앞에서는 99까지 고유어로 읽는다(스물세 명, 서른한 살). 100부터는 한자어로 읽는다(백이십삼 명).
  끝자리만 남는 수는 고유어를 붙인다(백한 명).
- 시간은 23시간까지 고유어, 24시간부터 한자어로 읽는다(열두 시간, 이십사 시간).
- 시각은 12시까지 고유어, 13시부터 한자어로 읽는다. 분과 초는 한자어다.
- 전화번호, 계좌번호, 인증번호처럼 번호로 쓰는 수는 한 자리씩 읽고 0은 "공"으로 읽는다.

숫자, 단위, 날짜, 전화번호 규칙의 바탕은 이 프로젝트 저자의 TTS 서버 코드다.
영어 사전의 일부와 수를 읽는 함수(_sino, _native, _phone)는 공개된 코드(Apache-2.0)에서 가져왔다.
출처는 README.md의 "만든 방법"에 있다. 고친 내용은 다음과 같다.
- 숫자 규칙을 모두 새로 썼다. 원본은 세 자리 이상 수에서 틀린다.
- 영어 사전에 낱말을 더하고, 뜻을 옮긴 항목(install, PM 등)을 소리로 바꿨다.
- 사전에 없는 영어 낱말을 글자 이름으로 늘어놓지 않고 철자 규칙으로 읽는다.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import json
from pathlib import Path
import re
import unicodedata

_LEXICON = json.loads(Path(__file__).with_name("lexicon.json").read_text(encoding="utf-8"))
ACRONYMS: dict[str, str] = _LEXICON["acronyms"]
LOANWORDS: dict[str, str] = _LEXICON["loanwords"]
LETTERS: dict[str, str] = _LEXICON["letters"]

MAX_CHUNK = 100

DIGITS = "영일이삼사오육칠팔구"
NATIVE_ONES = ["", "한", "두", "세", "네", "다섯", "여섯", "일곱", "여덟", "아홉"]
NATIVE_TENS = ["", "열", "스물", "서른", "마흔", "쉰", "예순", "일흔", "여든", "아흔"]

# 고유어로 세는 단위와, 고유어로 읽는 최댓값.
COUNTERS = {
    "시간": 23, "번째": 99, "가지": 99, "마리": 99, "그릇": 99, "조각": 99, "송이": 99,
    "자루": 99, "켤레": 99, "군데": 99, "사람": 99, "개": 99, "명": 99, "잔": 99, "병": 99,
    "권": 99, "장": 99, "살": 99, "달": 99, "곳": 99, "채": 99, "곡": 99, "편": 99,
    "줄": 99, "칸": 99, "벌": 99, "쌍": 99, "건": 29, "대": 99, "시": 12, "배": 10,
    "그루": 99, "봉지": 99, "상자": 99, "박스": 99, "묶음": 99, "바퀴": 99, "걸음": 99, "방울": 99,
    "포기": 99, "다발": 99, "스푼": 99, "숟가락": 99, "큰술": 99, "작은술": 99, "차례": 20, "자리": 20,
    "마디": 99, "토막": 99, "모금": 99, "끼": 99, "척": 99, "꼬집": 99, "통": 99, "컵": 99,
    "알": 99, "정": 99, "포": 99, "캡슐": 99, "앰플": 99, "바이알": 99, "바늘": 99, "팩": 99, "회분": 10,
}
_COUNTER = "|".join(sorted(COUNTERS, key=len, reverse=True))
# 단위와 첫 글자만 같은 다른 말. "3대 과제"의 대는 묶음을 뜻해서 한자어로 읽는다.
_NOT_COUNTER = (
    r"(?!개월|개년|개국|개사|개소|개교|개층|개동|개점|개 ?사(?:\s|$)|달러|채널|시즌|시리즈|시장|시민|시도|시드|시트|시군|명절"
    r"|장관|장소|장애|편의점|병원|병동|병상|통신|통화|척도|배속|배수|배당|자릿수|건물|건축|권역|곡선|대\s*\d"
    r"|알(?:코|람|파|레|고|려|짜|바|약)|포(?!씩|를|만|까지|이|입|가|[\s,.?!~-]|$)|정(?!씩|을|만|까지|이|입|으로|[\s,.?!~-]|$)|회분(?!씩|을|만|이|입|[\s,.?!]|$)"
    r"|대\s*(?:강|그룹|요소|주주|대통령|은행|도시|원칙|과제|핵심|기업|영양소|뉴스|의무|광역시|명절|질병|종단|재벌"
    r"|회장|사장|총장|국새|왕|거짓말|천왕|이동통신|통신사|명산|천재|분야|종합|취약점|전략|공약|비전))"
)
UNITS = {
    "GB": "기가바이트", "MB": "메가바이트", "KB": "킬로바이트", "TB": "테라바이트", "PB": "페타바이트", "kB": "킬로바이트",
    "GHz": "기가헤르츠", "MHz": "메가헤르츠", "kHz": "킬로헤르츠", "KHz": "킬로헤르츠", "Hz": "헤르츠", "hz": "헤르츠",
    "Gbps": "기가비피에스", "Mbps": "메가비피에스", "Kbps": "킬로비피에스", "kbps": "킬로비피에스",
    "ms": "밀리초", "dB": "데시벨", "cm": "센티미터", "mm": "밀리미터", "km": "킬로미터", "nm": "나노미터", "μm": "마이크로미터",
    "KM": "킬로미터", "CM": "센티미터", "Km": "킬로미터", "kg": "킬로그램", "KG": "킬로그램", "Kg": "킬로그램",
    "mg": "밀리그램", "μg": "마이크로그램", "ml": "밀리리터", "mL": "밀리리터", "ML": "밀리리터", "cc": "씨씨", "CC": "씨씨",
    "kWh": "킬로와트시", "Wh": "와트시", "mAh": "밀리암페어", "kW": "킬로와트", "MW": "메가와트", "W": "와트", "kV": "킬로볼트", "V": "볼트",
    "kcal": "킬로칼로리", "Kcal": "킬로칼로리", "cal": "칼로리", "hPa": "헥토파스칼", "ha": "헥타르",
    "km²": "제곱킬로미터", "cm²": "제곱센티미터", "m²": "제곱미터", "m³": "세제곱미터", "cm³": "세제곱센티미터",
    "m2": "제곱미터", "m3": "세제곱미터", "km2": "제곱킬로미터",
    "m": "미터", "g": "그램", "L": "리터", "ℓ": "리터", "l": "리터", "t": "톤", "oz": "온스", "lb": "파운드", "ft": "피트", "inch": "인치",
    "px": "픽셀", "pt": "포인트", "rpm": "알피엠", "RPM": "알피엠", "bpm": "비피엠", "BPM": "비피엠", "fps": "에프피에스", "FPS": "에프피에스", "dpi": "디피아이",
    # 의료 단위. 빗금은 "퍼"로 읽는다.
    "mg/dL": "밀리그램 퍼 데시리터", "mg/dl": "밀리그램 퍼 데시리터", "g/dL": "그램 퍼 데시리터", "g/dl": "그램 퍼 데시리터", "μg/dL": "마이크로그램 퍼 데시리터",
    "mg/L": "밀리그램 퍼 리터", "ng/mL": "나노그램 퍼 밀리리터", "ng/ml": "나노그램 퍼 밀리리터", "ng/dL": "나노그램 퍼 데시리터", "pg/mL": "피코그램 퍼 밀리리터", "mmol/L": "밀리몰 퍼 리터",
    "U/L": "유닛 퍼 리터", "IU/L": "아이유 퍼 리터", "U/mL": "유닛 퍼 밀리리터", "IU/mL": "아이유 퍼 밀리리터", "mg/kg": "밀리그램 퍼 킬로그램", "mg/mL": "밀리그램 퍼 밀리리터", "mg/ml": "밀리그램 퍼 밀리리터",
    "mg/일": "밀리그램 퍼 일", "kg/m²": "킬로그램 퍼 제곱미터", "kg/m2": "킬로그램 퍼 제곱미터", "mL/min": "밀리리터 퍼 분", "ml/min": "밀리리터 퍼 분", "mL/h": "밀리리터 퍼 시간", "mL/hr": "밀리리터 퍼 시간",
    "mmHg": "수은주 밀리미터", "mmhg": "수은주 밀리미터", "IU": "아이유", "mcg": "마이크로그램", "ng": "나노그램", "dL": "데시리터", "dl": "데시리터", "mSv": "밀리시버트", "mmol": "밀리몰",
    "%p": "퍼센트포인트", "%": "퍼센트", "‰": "퍼밀", "percent": "퍼센트", "°C": "도", "°F": "도", "°": "도",
    "degrees Celsius": "도", "degrees": "도", "dollars": "달러",
}
_UNIT = "|".join(re.escape(u) for u in sorted(UNITS, key=len, reverse=True))
# 수를 한자어로 읽고 띄어 쓰는 단위. 말이 길수록 먼저 견준다.
_SPACED = "|".join(sorted((
    "원", "달러", "유로", "위안", "엔", "분", "초", "년", "도", "층", "호", "번", "회", "위", "등", "세", "점", "주", "개월",
    "인분", "인승", "인용", "인", "박", "학년", "반", "호선", "호점", "호실", "차선", "단계", "급", "평", "쪽", "페이지", "번지",
    "주년", "주일", "주차", "교시", "강", "절", "조", "항", "동", "개국", "개년", "개사", "개소", "년대", "년생", "년차", "프로",
    "단위", "배수", "교대", "인실", "톤", "리터", "미터", "그램", "킬로", "센티", "포인트", "마일", "볼트", "와트", "인치", "칼로리", "배속", "세대", "차로", "퍼센트",
), key=len, reverse=True))
CURRENCY = {"₩": "원", "$": "달러", "€": "유로", "¥": "엔", "£": "파운드"}
WEEKDAYS = "월화수목금토일"
NUM = r"(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)(?:\.\d+)?"

# 읽는 방식이 굳어진 말. 숫자나 기호가 섞여서 낱말 사전으로는 찾을 수 없는 것만 둔다.
FIXED = [
    (r"[Cc]\+\+", "씨 플러스플러스"), (r"[Cc]#", "씨샵"), (r"U\+", "유플러스"), (r"[Nn]ode\.js", "노드제이에스"), (r"[Nn]ext\.js", "넥스트제이에스"),
    (r"S/W", "소프트웨어"), (r"H/W", "하드웨어"), (r"24/7", "이십사 시간 연중무휴"), (r"w/o(?![A-Za-z])", "위드아웃"), (r"w/", "위드 "),
    (r"[Ee]-?메일", "이메일"), (r"[Ee]-?북", "이북"), (r"[Tt]-?셔츠", "티셔츠"), (r"[Xx]-?레이", "엑스레이"), (r"[Xx]-?[Rr]ays?", "엑스레이"),
    (r"H[bB]A1[cC]", "에이치비에이원씨"), (r"COVID-?19", "코비드 나인틴"), (r"코로나-?19", "코로나 일구"), (r"PET-?CT", "펫 씨티"),
    (r"MP3", "엠피쓰리"), (r"MP4", "엠피포"), (r"PM\s?2\.5", "피엠 이 점 오"), (r"SpO2", "에스피오투"), (r"CO2|CO₂", "씨오투"), (r"O2(?=\s?(?:농도|수치|포화도))", "오투"), (r"H2O|H₂O", "에이치투오"), (r"Y2K", "와이투케이"),
    (r"B2B", "비투비"), (r"B2C", "비투씨"), (r"B2G", "비투지"), (r"C2C", "씨투씨"), (r"D2C", "디투씨"), (r"O2O", "오투오"), (r"P2P", "피투피"),
    (r"2[Dd]", "투디"), (r"3[Dd]", "쓰리디"), (r"4[Dd]", "포디"), (r"2G", "투지"), (r"3G", "쓰리지"), (r"4G", "포지"), (r"5G", "파이브지"), (r"6G", "식스지"),
    (r"2K", "투케이"), (r"4K", "포케이"), (r"8K", "팔케이"), (r"A3", "에이쓰리"), (r"A4", "에이포"), (r"A5", "에이파이브"), (r"G7", "지세븐"), (r"F1", "에프원"),
    (r"1st", "퍼스트"), (r"2nd", "세컨드"), (r"3rd", "서드"), (r"GPT-?3", "지피티 쓰리"), (r"GPT-?4o", "지피티 포오"), (r"GPT-?4", "지피티 포"), (r"GPT-?5", "지피티 파이브"),
    (r"[Tt](?:op|OP)\s?3", "톱 쓰리"), (r"[Tt](?:op|OP)\s?5", "톱 파이브"), (r"[Tt](?:op|OP)\s?10", "톱 텐"),
]
_FIXED = [(re.compile(rf"(?<![A-Za-z0-9.,-]){p}(?![A-Za-z0-9])(?!\.\d)" if p[-1] not in "+#/" else rf"(?<![A-Za-z0-9]){p}"), v) for p, v in FIXED]

# 번호로 쓰는 수. 한 자리씩 읽는다.
_CODE = re.compile(
    r"((?:(?<!대기)(?<!대기 )번호|앞자리|뒷자리|끝자리|(?:뒤|끝|마지막)\s*(?:[네4]|여섯|6)\s*자리|내선|생년월일(?:\s*앞)?(?:\s*(?:여섯|여덟|[68])\s*자리)?|국번\s*없이|코드|비번|OTP|PIN)"
    r"(?:\([^()]{0,8}\))?(?:가|이|는|은|를|을|의|로)?\s*[:：]?\s*[\[(]?(?:No\.\s*)?)"
    rf"((?:[A-Za-z]{{1,4}}[- ]?)?\d[\d-]*\d)(?![\d,.]*\d)(?!\s*(?:원|명|개|건|자리|만|억|천|년|월|일|시|분|퍼센트|%|[A-Za-z]))"
)

_HANJA = dict(zip("美日中韓北南英獨佛與野靑檢警軍前新對故反親無非大小上下女男外內人車金銀株銀",
                  "미일중한북남영독불여야청검경군전신대고반친무비대소상하여남외내인차금은주은"))
_SLANG = [
    ("ㄱㅅ", "감사"), ("ㅈㅅ", "죄송"), ("ㅊㅋ", "축하"), ("ㅎㅇ", "하이"), ("ㅂㅂ", "바이바이"), ("ㅃㅃ", "바이바이"), ("ㅇㅋ", "오케이"),
    ("ㅇㅇ", "응응"), ("ㄴㄴ", "노노"), ("ㅇㅈ", "인정"), ("ㄱㄱ", "고고"), ("ㅅㄱ", "수고"), ("ㅁㄹ", "몰라"), ("ㄱㄷ", "기다려"), ("ㄷㄷ", "덜덜"),
    ("ㄹㅇ", "리얼"), ("ㅋㅋ", "크크"), ("ㅎㅎ", "흐흐"),
]
_JAMO_NAMES = dict(zip("ㄱㄴㄷㄹㅁㅂㅅㅇㅈㅊㅋㅌㅍㅎㄲㄸㅃㅆㅉㅏㅑㅓㅕㅗㅛㅜㅠㅡㅣㅐㅔㅒㅖㅘㅙㅚㅝㅞㅟㅢ", (
    "기역 니은 디귿 리을 미음 비읍 시옷 이응 지읒 치읓 키읔 티읕 피읖 히읗 쌍기역 쌍디귿 쌍비읍 쌍시옷 쌍지읒 "
    "아 야 어 여 오 요 우 유 으 이 애 에 얘 예 와 왜 외 워 웨 위 의").split()))


# ── 수 읽기 ──────────────────────────────────────────────

def _digits(s: str) -> str:
    return "".join(DIGITS[int(c)] for c in s)


def _phone(s: str) -> str:
    return "".join("공" if c == "0" else DIGITS[int(c)] for c in s)


def _sino(num: str) -> str:
    digits = num.replace(",", "").lstrip("0")
    if not digits:
        return "영"
    if len(digits) > 16:
        return _digits(digits)
    groups = [digits[max(0, i - 4):i] for i in range(len(digits), 0, -4)]
    parts = []
    for g in range(len(groups) - 1, -1, -1):
        out = ""
        for i, c in enumerate(groups[g]):
            d, pos = int(c), len(groups[g]) - 1 - i
            if d:
                out += (DIGITS[d] if d > 1 or not pos else "") + ("", "십", "백", "천")[pos]
        if out:
            parts.append(("" if g == 1 and out == "일" else out) + ("", "만", "억", "조")[g])
    return " ".join(parts)


def _native(n: int) -> str:
    return "스무" if n == 20 else NATIVE_TENS[n // 10] + NATIVE_ONES[n % 10]


def read_number(s: str) -> str:
    whole, _, frac = s.replace(",", "").partition(".")
    out = _phone(whole) if len(whole) > 1 and whole[0] == "0" else _sino(whole)
    return f"{out} 점 {_digits(frac)}" if frac else out


def _count(num: str, unit: str) -> str:
    if "." in num:
        return f"{read_number(num)} {unit}"
    n = int(num.replace(",", ""))
    # "30대"는 나이대로 쓰는 일이 많다.
    if 1 <= n <= COUNTERS[unit] and not (unit == "대" and n % 10 == 0):
        return "첫 번째" if unit == "번째" and n == 1 else f"{_native(n)} {unit}"
    if n > 100 and 1 <= n % 100 <= 9 and COUNTERS[unit] == 99:  # 백한 명
        return f"{_sino(str(n - n % 100))}{NATIVE_ONES[n % 10]} {unit}"
    return f"{_sino(str(n))}{'' if unit == '대' and n < 100 else ' '}{unit}"


def _month(month: str) -> str:
    return ({6: "유", 10: "시"}.get(int(month)) or _sino(month)) + "월"


def _month_day(month: str, day: str) -> str:
    return f"{_month(month)} {_sino(day)}일"


def _slash(m: re.Match) -> str:
    a, b = int(m[1]), int(m[2])
    if 1 <= a <= 12 and 1 <= b <= 31 and (b >= 13 or a > b or m[3]):
        return _month_day(m[1], m[2]) + (m[3] or "")
    unit = re.match(r"(?:정|알|포|컵|개|병|잔|통|모|쪽|스푼|큰술|작은술|숟가락|인분|봉지|시간|캡슐)", m.string[m.end():])
    return f"{_sino(m[2])} 분의 {_sino(m[1])}" + (" " if unit else "")


def _clock(m: re.Match) -> str:
    h, mm = int(m[1]), int(m[2])
    if h > 24 or mm > 59:
        return f"{_sino(m[1])} 대 {_sino(m[2])}"
    out = _count(str(h), "시") if h else "영 시"
    if mm:
        out += f" {_sino(m[2])} 분"
    if m[3] and int(m[3]):
        out += f" {_sino(m[3])} 초"
    return out


def _about(m: re.Match) -> str:
    """이웃한 두 수로 어림한 양: 2~3개 -> 두세 개, 2~3일 -> 이삼일."""
    a, b, unit = int(m[1]), int(m[2]), m[3]
    if b != a + 1:
        return m[0]
    if unit in COUNTERS:
        return ("", "한두", "두세", "서너", "네다섯", "대여섯", "예닐곱", "일고여덟", "여덟아홉")[a] + " " + unit
    return ("", "일이", "이삼", "삼사", "사오", "오륙", "육칠", "칠팔", "팔구")[a] + ("" if unit == "일" else " ") + unit


def _range(m: re.Match) -> str:
    a, b, unit = m[1], m[2], m[3] or ""
    if float(a.replace(",", "")) >= float(b.replace(",", "")):
        return m[0]
    return f"{a}{unit}에서 {b}{unit}"


def _hyphen(m: re.Match) -> str:
    """범위가 아닌 "2-1". 작은 수끼리면 점수, 아니면 번지로 읽는다."""
    small = int(m[1]) <= 20 and int(m[2]) <= 20
    return f"{_sino(m[1])} {'대' if small else '다시'} {_sino(m[2])}"


def _big(m: re.Match) -> str:
    """5천, 3백만, 2억. 1천은 "천", 1만은 "만"으로 읽는다."""
    unit, one = m[2], m[1] == "1" and m[2][0] in "십백천만"
    return ("" if one else read_number(m[1])) + unit


def _before_beon(m: re.Match) -> str:
    """번호 뒤에 "번"이 바로 붙으면 띄운다: 내선 123번 -> 내선 일이삼 번."""
    return " " if re.match(r"번(?!호)", m.string[m.end():]) else ""


def _phone_groups(m: re.Match) -> str:
    return " ".join(_phone(g) for g in m.groups() if g) + _before_beon(m)


def _code(m: re.Match) -> str:
    if len(re.sub(r"\D", "", m[2])) < 3:
        return m[0]
    head = re.match(r"[A-Za-z]*", m[2])[0]
    groups = re.findall(r"\d+", m[2])
    return m[1] + " ".join(([head] if head else []) + [_phone(g) for g in groups]) + _before_beon(m)


def expand_numbers(s: str) -> str:
    """아라비아 숫자와 숫자에 붙은 기호를 모두 한글로 푼다."""
    def sub(pattern, repl, flags=0):
        nonlocal s
        s = re.sub(pattern, repl, s, flags=flags)

    for pattern, value in _FIXED:
        s = pattern.sub(value, s)
    sub(r"(?<=\d)\s*[·‧ㆍ]\s*(?=\d)", "·")
    sub(r"(?<!\d)(?:3·1|4·3|4·19|5·16|5·18|6·10|6·25|6·29|8·15|9·11)(?!\d)", lambda m: _phone(m[0].replace("·", "")))  # 삼일절, 육이오처럼 날짜로 부르는 이름
    for day, value in (("12·12", "십이십이"), ("10·26", "십이육"), ("12·3", "십이삼")):
        sub(rf"(?<!\d){day}(?!\d)(?=\s?(?:사태|사건|군사|쿠데타|비상))", value)
    sub(r"(\d\s?[십백천]?[만억조])(?=\d)", r"\1 ")  # 1억2천만
    sub(r"(\d\s?(?:박|일|인|층|학년|시간|시|분|년|월|동|호|주|회|개월))(?=\d)", r"\1 ")  # 1박2일
    sub(r"(?<=\d시)반(?![가-힣])", " 반")
    sub(r"(?<![A-Za-z0-9])B(\d)\s?(?:층|F)(?![A-Za-z])", r"지하 \1층")
    sub(r"(?<![가-힣])([월화수목금토일])(?:요일)?\s?[~-]\s?([월화수목금토일])(?:요일)?(?![가-힣])", r"\1요일에서 \2요일")
    sub(r"(?<![가-힣\d])([월화수목금토일](?:·[월화수목금토일])+)(?:요일)?(?![가-힣])", lambda m: ", ".join(d + "요일" for d in m[1].split("·")))
    sub(r"(?<![가-힣\d])(?<!\d )([월화수목금토일])(?=·\s?공휴일|\s\d{1,2}:\d{2})", r"\1요일")
    sub(r"(\d{1,2}:\d{2})\s?[-–]\s?(?=\d{1,2}:\d{2})", r"\1~")  # 9:00-18:00
    sub(r"(?<![A-Za-z0-9])B(\d)(?=\s?(?:주차장|로비|식당|매장))", r"지하 \1층")
    sub(r"(?<![A-Za-z])[Rr][Hh]\s?\(?([+-])\)?", lambda m: "알에이치 " + ("양성" if m[1] == "+" else "음성"))
    sub(r"\(\s?[*#]\s?\)", "")  # 별표(*)
    sub(r"원/(?=달러|엔|유로|위안)", "원 ")
    sub(r"(?<![\d.])(3\.1(?=절|\s*운동)|4\.19(?=\s*혁명)|5\.18(?=\s*(?:민주|광주))|6\.25(?=\s*(?:전쟁|사변|때|참전))|8\.15(?=\s*(?:광복|해방)))",
        lambda m: _digits(m[1].replace(".", "")))
    sub(r"(?<![A-Za-z])(?:No\.|NO\.|№)\s*(\d+)", lambda m: "넘버 " + ("원" if m[1] == "1" else _sino(m[1])))
    sub(r"(?<![A-Za-z])pp?\.\s*(\d+)", r"\1페이지")
    sub(r"(\d)\s?p(?![A-Za-z])", r"\1 피")
    # 오전, 오후. 영어 표시는 시각 앞으로 옮긴다.
    sub(r"(?<![A-Za-z])([AaPp])\.?[Mm]\.?\s*(?=\d)", lambda m: "오전 " if m[1] in "Aa" else "오후 ")
    sub(r"(\d{1,2}(?::\d{2}){0,2})\s*([AaPp])\.?[Mm]\.?(?![A-Za-z])",
        lambda m: ("오전 " if m[2] in "Aa" else "오후 ") + m[1] + ("" if ":" in m[1] else "시"))
    # 날짜
    sub(r"(\d\s*일|\d[./-]\d{1,2}\.?)\s*\(\s*([월화수목금토일])(?:요일)?\s*\)", r"\1 \2요일")
    sub(r"(?<!\d)(\d{4})\s?[-./]\s?(\d{1,2})\s?[-./]\s?(\d{1,2})(?!\d)\.?(?=\D|$)",
        lambda m: f"{_sino(m[1])}년 {_month_day(m[2], m[3])}" if 1 <= int(m[2]) <= 12 and 1 <= int(m[3]) <= 31 else m[0])
    sub(r"(?<![\d.])((?:19|20)\d{2})\.(0[1-9]|1[0-2])(?![\d.])", lambda m: f"{_sino(m[1])}년 {_month(m[2])}")
    sub(r"(?<![\d.])(1[0-2]|0?[1-9])\.(3[01]|[12]\d|0?[1-9])\.?(?= [월화수목금토일]요일)", lambda m: _month_day(m[1], m[2]))
    # 전화번호와 번호
    sub(r"(?<![A-Za-z0-9])\+82[- ]?\(?0?\)?(\d{1,2})[- ](\d{3,4})[- ](\d{4})(?!\d)", lambda m: "플러스 팔이 " + _phone_groups(m))
    sub(r"(?<![A-Za-z0-9-])\(?(0\d{1,3})(?:[- .]|\)[- ]?)(\d{3,4})[- .](\d{4})(?![A-Za-z0-9-])", _phone_groups)
    sub(r"(?<![A-Za-z0-9-])(1\d{3})-(\d{4})(?![A-Za-z0-9-])", _phone_groups)
    sub(r"(?<![A-Za-z0-9.,-])(01\d|02)(\d{3,4})(\d{4})(?![\d,.-]*\d)", _phone_groups)
    sub(r"(?<![A-Za-z0-9.,-])(1[568]\d\d)(\d{4})(?![\d,.-]*\d)(?!\s*[가-힣]?(?:원|명|개|달러))", _phone_groups)
    s = _CODE.sub(_code, s)
    sub(r"(?<![\d,.-])(11[0-9]|182|1330|1345|1339|1355|1366)(?=번|에\s|으로\s*(?:전화|신고)|\s*(?:신고|구급|상담\s*전화|콜센터))",
        _phone_groups)
    sub(r"(?<![\w,.-])(112|114|119)(?=$|[.,!?\s]|[로를가은는과와나])(?!\s*(?:원|명|개|건|번|대|회|분|초|년|월|일|점|층|호|곳|세|위|만|억))", lambda m: _phone(m[1]))
    sub(r"(?<![\w.-])\d{2,}(?:-\d{2,}){2,}(?![\d-])", lambda m: " ".join(_phone(g) for g in m[0].split("-")))
    sub(r"(?<![A-Za-z0-9])([A-Za-z]{1,4})-(\d{4,})(?!\d)", lambda m: f"{m[1]} {_phone(m[2])}")  # A-20391
    # 혈압: 140/90 -> 백사십에 구십
    sub(r"(?<![\d./-])(\d{2,3})\s?/\s?(\d{2,3})(?=\s*(?:mmHg|mmhg|수은주))", lambda m: f"{_sino(m[1])}에 {m[2]}")
    sub(r"(혈압[^\d.?!]{0,16})(\d{2,3})\s?[/-]\s?(\d{2,3})(?![\d/-])", lambda m: f"{m[1]}{_sino(m[2])}에 {_sino(m[3])}")
    # 버전, 시각, 비율, 분수
    sub(r"(?<![A-Za-z0-9.])(?:v|ver\.?\s?|version\s)(?=\d)", "버전 ", re.I)
    sub(r"(?<![\d.])\d+(?:\.\d+){2,}(?!\d)", lambda m: " 점 ".join(_sino(p) for p in m[0].split(".")))
    sub(r"((?:비율|배율|비|스코어|경쟁률)(?:은|는|이|가|을|를)?\s*)(\d{1,4})\s*[:-]\s*(\d{1,4})(?!\d)", lambda m: f"{m[1]}{_sino(m[2])} 대 {_sino(m[3])}")
    sub(r"(?<!\d)(\d{1,2}):(\d{2})(?::(\d{2}))?(?![\d:])", _clock)
    sub(r"(?<!\d)1\s?:\s?1(?!\d)", "일대일")
    sub(r"(?<!\d)(\d{1,5})\s?:\s?(\d{1,5})(?![\d:])", lambda m: f"{_sino(m[1])} 대 {_sino(m[2])}")
    sub(r"(?<!\d)([1-4])\s?/\s?4\s?분기", lambda m: f"{_sino(m[1])}사분기")
    sub(r"(?<![\d/])(\d{1,3})/(\d{1,3})( [월화수목금토일]요일)?(?![\d/])", _slash)
    # 점수와 번지
    sub(r"(?<![\d-])(\d{1,4})-(\d{1,4})(?=\s?번지)", lambda m: f"{_sino(m[1])} 다시 {_sino(m[2])}")
    sub(r"(?<![\d-])(\d{1,3})\s?-\s?(\d{1,3})(?=(?:으?로)?\s*(?:승|패|이[겼기긴]|졌|역전|앞[서섰]|비[겼기긴]|무승부|완승|완패))",
        lambda m: f"{_sino(m[1])} 대 {_sino(m[2])}")
    sub(r"((?:[동리가읍면]|[가-힣]로|[가-힣\d]길|번지)\s?)(산\s?)?(\d{1,4})-(\d{1,4})(?![\d-])",
        lambda m: f"{m[1]}{m[2] or ''}{_sino(m[3])} 다시 {_sino(m[4])}")
    # 셈
    sub(r"(?<![\d+])1\s*\+\s*1(?!\d)", "원 플러스 원")
    sub(r"(?<![\d+])2\s*\+\s*1(?=\s*(?:행사|이벤트|상품|할인|제품|증정|구성))", "투 플러스 원")
    sub(r"(?<=\d)\s*\+\s*(?=\d)", " 더하기 ")
    sub(r"(?<=\d)\s*[×x✕]\s*(?=\d)", " 곱하기 ")
    sub(r"(?<=\d)\s*÷\s*(?=\d)", " 나누기 ")
    # 영문자에 붙은 수: M1, H100, S25 Ultra
    sub(r"(?<=[A-Za-z])-?(\d+(?:\.\d+)?)(?![\d,])([A-Za-z])?", lambda m: f" {read_number(m[1])}" + (f" {m[2]}" if m[2] else ""))
    # 범위
    sub(r"(월\s?)(\d{1,2})\s?[~-]\s?(\d{1,2})\s?일", lambda m: f"{m[1]}{_sino(m[2])}일에서 {_sino(m[3])}일")
    sub(rf"(?<![\d월.,년/-])(?<!월 )([1-8])\s?[~-]\s?([2-9])\s?({_NOT_COUNTER}(?:개|명|시간|가지|마리|잔|병|권|장|달|곳|배|사람|군데|차례|건|편|컵|통|알|정|포|캡슐|방울|스푼)"
        r"|개월|일(?!\s?(?:차|까지|부터|\())|주(?!차)|년(?!차|도|생|대)|분(?!기)|초|회(?!차)|인분)", _about)
    sub(r"((?:하루|하루에|매일|최대|최소|마다|에|주|월|씩)\s)([1-8])\s?[~-]\s?([2-9])\s?번(?!\s?(?:문제|문항|출구|창구|버튼|진료))", lambda m: m[1] + _about(re.match(r"(.)(.)(.)", m[2] + m[3] + "회")).replace("일이", "한두").replace("이삼", "두세").replace("삼사", "서너").replace("사오", "네다섯").replace("오륙", "대여섯").replace("회", "번") if int(m[3]) == int(m[2]) + 1 else m[0])
    sub(rf"({NUM})\s*[-~–]\s*({NUM})\s*({_NOT_COUNTER}(?:{_COUNTER}))?", _range)
    sub(r"(?<=[시분초일월년층위호%원도명개만억천세])\s?-\s?(?=\d)", "~")
    sub(r"(?<![\d-])(\d{1,4})-(\d{1,4})(?![\d-])", _hyphen)
    sub(r"(?<![\w가-힣)])[-−]\s?(?=\d)", "마이너스 ")
    sub(r"(?<![\w가-힣)])\+\s?(?=\d)", "플러스 ")
    sub(r"±\s?(?=\d)", "플러스마이너스 ")
    # 단위
    sub(rf"({NUM})\s*(?:km/h|㎞/h|kph|KM/H)", lambda m: f"시속 {read_number(m[1])} 킬로미터")
    sub(rf"({NUM})\s*m/s(?![A-Za-z])", lambda m: f"초속 {read_number(m[1])} 미터")
    sub(rf"([₩$€¥£])\s*({NUM})\s*([십백천만억조]*)", lambda m: f"{read_number(m[2])}{m[3]} {CURRENCY[m[1]]}")
    sub(r"(?<!\d)(\d{1,2})\s*월(?!드)", lambda m: (_month(m[1]) if int(m[1]) else "영월"))
    sub(rf"(?<![가-힣])제\s*({NUM})", lambda m: f"제{read_number(m[1])} ")
    sub(rf"({NUM})\s?(?=여\s?(?:명|개|년|곳|건|가지|일|원|만|차례|대|종|분|시간|권|편|마리|회|억|점|평|장|미터|킬로))", lambda m: read_number(m[1]))
    # 셀 수 있는 번: "하루 3번", "3번 이상"
    sub(r"((?:하루|하루에|일주일에|한 달에|일 년에|매일|최대|최소|벌써|총|[가-힣\d]마다|매주|매달|매월|매년|주|월|연|(?:일|주|주일|개월|달|년|시간|분)(?:에|간|동안)|적어도|모두|지금까지|[가-힣]씩)\s)(\d{1,2})\s*번(?!\s?(?:째|호|버스|출구|창구|버튼|진료|방|국도|환자|고객|손님|검사실))", lambda m: f"{m[1]}{_native(int(m[2])) if m[2] != '0' and int(m[2]) < 100 and int(m[2]) else '영'} 번")
    sub(r"(?<!\d)([1-9]\d?)\s*번(?=\s(?:드[시세셔셨]|호출|규칙적|꾸준히|복용|먹[어으었는]|맞[으았는고]|바르|발라|발랐|넣[으어었]|투여|접종|재[고세시어]|측정|갈아|뿌[리려]|양치|소독하|소독해|방문하|오[셔시]|전화드|전화했|토[하했]))", lambda m: f"{_native(int(m[1]))} 번")
    # 되풀이하는 동작 앞의 번: "3번 접으면". "1번 누르세요"는 번호일 수 있어 넣지 않는다.
    sub(r"(?<!\d)([1-9]\d?)\s*번(?=\s(?:접[어으은고]|반복|흔들|두드[리려]|저어|젓[고는]|씹[어으고]|클릭|시도|울[리려]|헹[구궈]|깜[빡박]|나[눠누]어?\s|되풀이|들이마시|꾹))", lambda m: f"{_native(int(m[1]))} 번")
    sub(r"(?<!\d)([1-9]\d?)\s*번(?=\s?(?:이나|씩|이상|더 |연속|만에|넘게))", lambda m: f"{_native(int(m[1]))} 번")
    sub(rf"({NUM})\s*{_NOT_COUNTER}({_COUNTER})", lambda m: _count(m[1], m[2]))
    sub(rf"({NUM})\s*({_UNIT})(?![A-Za-z])", lambda m: f"{read_number(m[1])} {UNITS[m[2]]}")
    sub(rf"(?<![\d.,])({NUM})\s*([십백천]?[만억조]+|[십백천])\s*(?=(?:원|달러|엔|유로|위안|명|개|대|톤|건|주|회|권|부|배|평|가구|세대|달러)(?!도))", lambda m: _big(m) + " ")
    sub(rf"(?<![\d.,])({NUM})\s?([십백천]?[만억조]+|[십백천])(?!천|주|장|식)", _big)
    # 남은 수 뒤에 단위가 바로 붙으면 띄운다. "일", 조사는 붙여 읽는다.
    sub(rf"({NUM})\s?({_SPACED})", lambda m: f"{read_number(m[1])} {m[2]}")
    sub(NUM, lambda m: read_number(m[0]))
    return re.sub(r"\d", lambda m: DIGITS[int(unicodedata.digit(m[0], 0))], s)


# ── 영어 ─────────────────────────────────────────────────

def _coda(ch: str) -> int:
    return (ord(ch) - 0xAC00) % 28 if "가" <= ch <= "힣" else 0


def _known(word: str) -> str | None:
    """사전과 규칙으로 확실히 읽을 수 있는 낱말의 한글 표기. 모르면 None."""
    upper, lower = word.upper(), word.lower()
    if len(word) == 1 and word == upper:
        return LETTERS[upper]
    if word == upper and upper in ACRONYMS:
        return ACRONYMS[upper]
    if lower in LOANWORDS:
        return LOANWORDS[lower]
    if upper in ACRONYMS:
        return ACRONYMS[upper]
    if len(lower) > 3 and lower.endswith("s"):  # 복수형: friends -> 프렌즈
        base = LOANWORDS.get(lower[:-1]) or (LOANWORDS.get(lower[:-2]) if lower.endswith("es") else None)
        if base:
            last = unicodedata.normalize("NFD", base[-1])
            if base[-1] in "스즈츠치쉬시지트":
                return base if base[-1] in "스즈츠" else base[:-1] + "츠" if base[-1] == "트" else base + "즈"
            return base + ("스" if last[-1] in "\u11a8\u11b8\u11ba" or base[-1] in "크프" else "즈")
    if word == upper and len(word) <= 5:
        return "".join(LETTERS[c] for c in word)
    return None


# 철자 규칙. (정규식, 소리) 목록을 앞에서부터 견준다. 소리는 첫소리/가운뎃소리 기호다.
# 자음은 한글 자모로, 모음은 완성형 글자(이응으로 시작)로 적는다. 외래어 표기법에 가까운 근삿값이다.
_SPELL = [(re.compile(p), v) for p, v in [
    (r"a(?=tion)", "에이"), (r"tion|ssion|shion", "ㅅ연"), (r"sion", "ㅈ연"), (r"work", "워ㅋ"), (r"table$", "ㅌ에이ㅂㄹ"), (r"stle$", "ㅅㄹ"),
    (r"ify$", "이ㅍ아이"), (r"(?<=[a-z]{3})age$", "이ㅈ"), (r"ire$", "아이어"), (r"(?:are|air)$|air", "에어"), (r"ore$", "오어"), (r"ure$", "유어"), (r"ture(?=s?$)", "ㅊ어"), (r"ous$", "어ㅅ"), (r"tial|cial", "ㅅ얼"), (r"cian$", "ㅅ연"),
    (r"^kn", "ㄴ"), (r"^wr", "ㄹ"), (r"^x", "ㅈ"), (r"^ps", "ㅅ"), (r"mb$", "ㅁ"), (r"igh", "아이"), (r"eigh", "에이"), (r"ough", "오"), (r"augh", "오"),
    (r"tch", "ㅊ"), (r"sch", "ㅅㅋ"), (r"chr", "ㅋㄹ"), (r"ch", "ㅊ"), (r"sh", "쉬"), (r"ph", "f"), (r"thr", "ㅅㄹ"), (r"th", "ㅅ"), (r"dge$", "ㅈ"), (r"dge", "ㅈ에"), (r"gh", "ㄱ"),
    (r"ck", "ㅋ"), (r"ng(?=[lr])", "ㅇㄱ"), (r"ng(?=[^aeiouy]|$)", "ㅇ"), (r"n(?=[kxq])", "ㅇ"), (r"qua", "ㅋ와"), (r"qui", "ㅋ위"), (r"que(?=[a-z])", "ㅋ웨"), (r"que$", "ㅋ"), (r"qu", "ㅋ우"), (r"who", "ㅎ우"), (r"wha(?=[a-z]e$)", "웨이"), (r"why|whi(?=[a-z]e$)", "와이"), (r"whe", "웨"), (r"whi", "위"), (r"wha", "와"), (r"wh", "ㅎ우"),
    (r"^data", "ㄷ에이ㅌ어"), (r"ware$", "웨어"), (r"tor$", "ㅌ어"), (r"ing(?=er)", "이ㅇㄱ"), (r"ts$", "ㅊ으"), (r"cc(?=[ei])", "ㄱㅅ"),
    (r"c(?=[eiy])", "ㅅ"), (r"ge$", "ㅈ"), (r"g(?=[ey])", "ㅈ"), (r"x", "ㄱㅅ"),
    (r"([bcdfgklmnprstz])\1", r"\1"),
    (r"a(?=[bcdfgklmnpstvz]e(?:s?$|ly|r|d$))", "에이"), (r"i(?=[bcdfgklmnpstvz]e(?:s?$|ly|r|d$))", "아이"),
    (r"o(?=[bcdfgklmnpstvz]e(?:s?$|ly|r|d$))", "오"), (r"u(?=[bcdfgklmnpstvz]e(?:s?$|ly|r|d$))", "유"),
    (r"(?<=[bcdfghklmnpstvzr])es?$", ""),
    (r"eau", "오"), (r"ee|ea|ie|ei", "이"), (r"oo", "우"), (r"ou|ow(?=[nd])", "아우"), (r"ow", "오"), (r"ai|ay|ey", "에이"), (r"oa", "오"), (r"oi|oy", "오이"),
    (r"au|aw", "오"), (r"ew(?!o)|ue|eu", "유"), (r"ui", "우이"),
    (r"(?:er|ir|ur|yr)(?=[^aeiouy]|$)", "어"), (r"ar(?=[^aeiouy]|$)", "아"), (r"or(?=[^aeiouy]|$)", "오"),
    (r"ya", "야"), (r"ye", "예"), (r"yo", "요"), (r"yu", "유"), (r"wa", "와"), (r"we", "웨"), (r"wi", "위"), (r"wo", "워"), (r"wu", "우"),
    (r"a$", "아"), (r"y$", "이"), (r"a(?=[^aeiou]+(?:[^aeiou]|$))", "애"), (r"a", "아"), (r"e", "에"), (r"i|y", "이"), (r"o", "오"),
    (r"u(?=[^aeiou]{2}|[^aeiou]$)", "어"), (r"u", "우"), (r"w", "우"),
    (r"b", "ㅂ"), (r"c|k|q", "ㅋ"), (r"d", "ㄷ"), (r"f", "f"), (r"g", "ㄱ"), (r"h", "ㅎ"), (r"j|z", "ㅈ"), (r"l", "ㄹ"), (r"m", "ㅁ"), (r"n", "ㄴ"),
    (r"p", "ㅍ"), (r"r", "r"), (r"s", "ㅅ"), (r"t", "ㅌ"), (r"v", "ㅂ"),
]]
_LEADS = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"


def spell(word: str) -> str:
    """사전에 없는 영어 낱말을 철자 규칙으로 한글에 옮긴다. 예: blender -> 블렌더."""
    low, i, sounds = word.lower(), 0, []
    while i < len(low):
        for pattern, value in _SPELL:
            m = pattern.match(low, i)
            if m:
                if value == r"\1":  # 겹친 자음은 하나로 읽는다
                    i += 1
                    break
                sounds += value
                i = m.end()
                break
        else:
            i += 1
    out: list[str] = []

    def vowel(k: int) -> str | None:
        return sounds[k] if k < len(sounds) and "가" <= sounds[k] <= "힣" and sounds[k] != "쉬" else None

    k = 0
    while k < len(sounds):
        c, after = sounds[k], vowel(k + 1)
        if vowel(k):
            out.append(c)
        elif c == "쉬":  # sh: 모음 앞에서는 샤, 셰, 시처럼 합친다
            table = {"아": "샤", "애": "섀", "에": "셰", "이": "시", "오": "쇼", "우": "슈", "유": "슈", "어": "셔"}
            if after in table:
                out.append(table[after])
                k += 1
            else:
                out.append("시" if k + 1 == len(sounds) else "슈")
        elif after:
            lead = {"r": "ㄹ", "f": "ㅍ"}.get(c, c)
            if lead == "ㅇ":  # ng 뒤 모음
                if out and not _coda(out[-1]):
                    out[-1] = chr(ord(out[-1]) + 21)
                out.append(after)
            else:
                if c == "ㄹ" and out and not _coda(out[-1]):  # 모음 사이의 l은 ㄹㄹ로 적는다
                    out[-1] = chr(ord(out[-1]) + 8)
                body = after
                if lead in "ㅈㅊ":
                    body = {"야": "아", "여": "어", "요": "오", "유": "우", "예": "에", "연": "언", "얼": "얼"}.get(after, after)
                elif lead != "ㅅ" and after == "유" and lead in "ㄹ":
                    body = "우"
                out.append(chr(0xAC00 + _LEADS.index(lead) * 588 + (ord(body) - 0xAC00) % 588))
            k += 1
        else:
            open_ = bool(out) and not _coda(out[-1])
            short = open_ and unicodedata.normalize("NFD", out[-1])[1] in "\u1162\u1166\u1175\u1165\u1161\u1169\u116d" and (k < 2 or sounds[k - 1] != "이" or sounds[k - 2] not in "에아오")
            nasal = {"ㅁ": 16, "ㄴ": 4, "ㅇ": 21, "ㄹ": 8}.get(c)
            stop = {"ㅋ": 1, "ㅍ": 17, "ㅌ": 19}.get(c)
            final = k + 1 == len(sounds)
            if nasal and open_:
                out[-1] = chr(ord(out[-1]) + nasal)
            elif stop and short and (final or sounds[k + 1] not in "ㄹrㅅ" or sounds[k + 1:] == ["ㅅ"]):
                out[-1] = chr(ord(out[-1]) + stop)
            elif c == "ㄱ" and short and not final and sounds[k + 1] == "ㅅ":  # x의 앞소리
                out[-1] = chr(ord(out[-1]) + 1)
            elif c == "r":
                if not out or not final:
                    out.append("르")
            elif nasal or c == "f" or c in _LEADS:
                body = "이" if c in "ㅈㅊ" and final else "으"
                out.append(chr(0xAC00 + _LEADS.index({"ㅇ": "ㄴ", "f": "ㅍ"}.get(c, c)) * 588 + (ord(body) - 0xAC00) % 588))
        k += 1
    return "".join(out)


def _english_word(word: str, on_unknown: Callable[[str], None] | None) -> str:
    got = _known(word)
    if got:
        return got
    parts = re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+", word)
    if len(parts) > 1 and all(_known(p) for p in parts):  # CamelCase
        return " ".join(_known(p) for p in parts)
    if on_unknown:
        on_unknown(word)
    out = []
    for part in parts if len(parts) > 1 else [word]:
        if _known(part):
            out.append(_known(part))
        elif not re.search(r"[aeiouy]", part, re.I):
            out.append("".join(LETTERS[c] for c in part.upper()))
        else:
            out.append(spell(part) or "".join(LETTERS[c] for c in part.upper()))
    return " ".join(out)


def expand_english(s: str, on_unknown: Callable[[str], None] | None = None) -> str:
    s = re.sub(r"(?<![A-Za-z])(?:[A-Za-z]\.){2,}(?![A-Za-z])", lambda m: m[0].replace(".", "").upper(), s)  # U.S.A.
    s = re.sub(r"(?<![A-Za-z])(Mr|Mrs|Ms|Dr|St|vs|etc|Inc|Ltd|Co|Corp|Jr|Sr)\.", r"\1", s)
    s = re.sub(r"(?<=[A-Za-z가-힣])\.(com|net|org|kr|io|ai)(?![A-Za-z])", lambda m: {"com": " 닷컴", "net": " 닷넷"}.get(m[1], f" 점 {m[1].upper()}"), s)
    s = re.sub(r"(?<=[A-Za-z])\.(?=[A-Za-z])", " 점 ", s)
    s = re.sub(r"(?<![\w가-힣.])\.(?=[A-Za-z]{2})", "점 ", s)  # .env
    s = re.sub(r"(?<![A-Za-z])([A-Z])\s?&\s?([A-Z])(?![A-Za-z])", lambda m: f"{LETTERS[m[1]]}앤{LETTERS[m[2]]}", s)  # Q&A
    s = re.sub(r"(?<![A-Za-z/])([A-Z])/([A-Z])(?![A-Za-z/])", lambda m: LETTERS[m[1]] + LETTERS[m[2]], s)  # A/S
    s = re.sub(r"(?<![A-Za-z])a(?= [A-Za-z])", "어", s)

    def hyphen(m: re.Match) -> str:
        return LOANWORDS.get(m[0].lower().replace("-", ""), m[0].replace("-", " "))

    def one(m: re.Match) -> str:
        word = m[0]
        if "'" in word:
            whole = LOANWORDS.get(word.lower())
            if whole:
                return whole
            base, _, tail = word.partition("'")
            read = _english_word(base, on_unknown)
            if tail.lower() != "s":
                return read + _english_word(tail, on_unknown)
            return read + ("스" if _coda(read[-1]) in (1, 17, 19) or read[-1] in "크프트" else "즈")
        return _english_word(word, on_unknown)

    s = re.sub(r"[A-Za-z]+(?:-[A-Za-z]+)+", hyphen, s)
    return re.sub(r"[A-Za-z]+(?:'[A-Za-z]+)?", one, s)


# ── 기호와 구두점 ─────────────────────────────────────────

def _unify(text: str) -> str:
    """전각 문자, 단위 기호, 따옴표 모양을 통일한다. 낱자는 그대로 둔다."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("ㆍ", "·").replace("㎡", "m²").replace("㎥", "m³").replace("㎢", "km²").replace("㎠", "cm²").replace("₂", "2")
    text = re.sub(r"[‘’‚‛`´′＇]", "'", text)
    text = re.sub(r"[〜～∼˜]", "~", text)
    text = re.sub(r"[−－]", "-", text)
    text = re.sub(r"…|⋯", "...", text)
    keep = "²³·ℓ℃"
    out = []
    for c in text:
        if c.isascii() or "가" <= c <= "힣" or "ㄱ" <= c <= "ㅣ" or c in keep:
            out.append(c)
        elif "①" <= c <= "⑳":
            out.append(f" {ord(c) - 0x245F} ")
        elif c in "½⅓¼¾⅔":
            out.append({"½": " 1/2", "⅓": " 1/3", "¼": " 1/4", "¾": " 3/4", "⅔": " 2/3"}[c])
        else:
            out.append(unicodedata.normalize("NFKC", c) if unicodedata.category(c)[0] in "LNPSZ" else c if c.isspace() else " ")
    return "".join(out).replace("℃", "°C").replace("μ", "μ").replace("⁄", "/")


def clean_markup(text: str) -> str:
    """마크다운과 주소를 걷어낸다. MEDIA: 줄은 채팅 도구가 붙이는 첨부 표시다."""
    text = re.sub(r"```.*?(?:```|\Z)", "\n", text, flags=re.S)
    text = re.sub(r"^\s*MEDIA:.*$", "", text, flags=re.M)
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"https?://[^\s가-힣<>\"']+|(?<![A-Za-z0-9.@])www\.[^\s가-힣<>\"']+", "링크", text)
    text = re.sub(r"^\s*(?:#{1,6}|>|[-*+•])\s+", "", text, flags=re.M)
    return re.sub(r"\*\*|__|`|~~", "", text)


def apply_dictionary(text: str, words: Mapping[str, str]) -> str:
    for word in sorted(words, key=len, reverse=True):
        # 영문은 낱말 단위로만 바꾼다. 뒤에 한글 조사가 붙는 것은 허용한다.
        pre = r"(?<![A-Za-z0-9])" if re.match(r"[A-Za-z0-9]", word) else ""
        post = r"(?![A-Za-z0-9])" if re.search(r"[A-Za-z0-9]$", word) else ""
        text = re.sub(pre + re.escape(word) + post, lambda _: words[word], text, flags=re.I)
    return text


def _email(m: re.Match) -> str:
    return re.sub(r"[._+-]", lambda p: {".": " 점 ", "_": " 언더바 ", "+": " 플러스 ", "-": " 다시 "}[p[0]], m[1]) + " 골뱅이 " + m[2]


def _symbols(s: str) -> str:
    s = re.sub(r"([가-힣])\s?=\s?", lambda m: m[1] + ("은 " if _coda(m[1]) else "는 "), s)
    s = re.sub(r"#\s?(?=(?:버튼|키|을|를))", "샵", s)
    s = re.sub(r"\*\s?(?=(?:버튼|키|을|를|표))", lambda m: "별표 " if s[m.end():m.end() + 1] != "표" else "별", s)
    s = re.sub(r"(?<=[가-힣])\s*~\s*(?=[가-힣])", lambda m: "에서 " if len(m[0]) != 2 or m[0][0] == " " else " ", s)  # "네~ 알겠"은 늘임표다
    s = re.sub(r"(?<=[가-힣])\s*/\s*(?=[가-힣])", ", ", s)
    for mark, value in ((" & ", " 앤 "), ("&", " 앤 "), ("+", " 플러스 "), ("%", " 퍼센트 "), ("@", " 골뱅이 "), ("☎", " 전화 "), ("₩", " 원 "), ("$", " 달러 "), ("€", " 유로 ")):
        s = s.replace(mark, value)
    return s


def _jamo(s: str) -> str:
    s = re.sub(r"[ㅠㅜ]{2,}|(?<![ㄱ-ㅣ])[ㅠㅜ](?=\s|$)", " ", s)
    s = re.sub(r"(ㅋ|ㅎ)\1{3,}", r"\1\1", s)
    s = re.sub(r"(ㅋ|ㅎ)\1\1", r"\1\1", s)
    for short, value in _SLANG:
        s = s.replace(short, f" {value} ")
    s = re.sub(r"(?<![ㄱ-ㅣ])[ㅋㅎ](?=\s|$|[.!?,])", lambda m: {"ㅋ": " 크 ", "ㅎ": " 흐 "}[m[0]], s)
    return re.sub(r"[ㄱ-ㅣ]", lambda m: _JAMO_NAMES.get(m[0], " "), s)


def _punctuate(line: str) -> str:
    """구두점을 정리하고 문장 끝을 닫는다."""
    s = re.sub(r"[\"'“”„‟«»‹›「」『』《》〈〉]", "", line)
    s = re.sub(r"\s-+\s|-{2,}|[()\[\]{}<>【】〔〕–—―:;|·•→⇒、，]", ", ", s)
    s = re.sub(r"\.(?:\s?\.)+", "…", s).replace("。", ".")
    s = re.sub(r"[^가-힣\s,.?!…]", " ", s)

    def pick(m: re.Match) -> str:
        return next(c for c in "?!….," if c in m[0]) + " "

    s = re.sub(r"\s*[,.?!…][\s,.?!…]*", pick, s)
    s = re.sub(r"\s+", " ", s).strip().lstrip(" ,.?!…")
    if not s:
        return ""
    s = s.rstrip(", ")
    return s if s[-1] in ".?!…" else s + "."


# ── 바깥에서 쓰는 함수 ────────────────────────────────────

def spoken(text: str, words: Mapping[str, str] | None = None, on_unknown: Callable[[str], None] | None = None) -> str:
    """글을 말하는 한글 문장으로 푼다. 읽을 것이 없으면 빈 문자열을 돌려준다.

    words는 먼저 바꿀 고유명사 사전이다. 사전에 없어서 철자 규칙으로 읽은 영어 낱말은 on_unknown으로 알린다.
    """
    s = clean_markup(_unify(text))
    return " ".join(p for p in (_line(line, words, on_unknown) for line in s.splitlines()) if p)


def _line(s: str, words: Mapping[str, str] | None, on_unknown: Callable[[str], None] | None) -> str:
    if words:
        s = apply_dictionary(s, words)
    s = re.sub(r"([A-Za-z0-9][\w.+-]*)@([A-Za-z0-9-]+(?:\.[A-Za-z]+)+)", _email, s)
    s = expand_english(expand_numbers(s), on_unknown)
    s = _jamo(_symbols(s))
    return _punctuate("".join(_HANJA.get(c, c) for c in s))


def chunk(text: str, limit: int = MAX_CHUNK) -> list[tuple[str, bool]]:
    """(조각, 문장 끝인지) 목록. 긴 문장은 쉼표나 띄어쓰기에서 나눈다."""
    out: list[tuple[str, bool]] = []
    for sentence in re.split(r"(?<=[.?!…])\s+|\n+", text):
        sentence = sentence.strip()
        if not re.search(r"[가-힣A-Za-z]", sentence):
            continue
        while len(sentence) > limit:
            head = sentence[:limit]
            cut = head.rfind(", ") + 1
            if cut < limit // 3:
                cut = head.rfind(" ")
            if cut <= 0:
                cut = limit
            out.append((sentence[:cut].rstrip(" ,") + ",", False))
            sentence = sentence[cut:].strip()
        if sentence:
            sentence = sentence.rstrip(" ,:;")
            out.append((sentence if sentence[-1:] in ".?!…" else sentence + ".", True))
    return out
