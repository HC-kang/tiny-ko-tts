"""말하는 한글 문장을 소리 나는 대로 적은 한글로 바꾼다.

    pronounce("꽃잎이 많고, 못 먹어요.") -> "꼰니피 만코, 몬 머거요."

빈칸과 구두점은 그대로 두고 음절 수를 바꾸지 않는다. 끝소리는 ㄱ ㄴ ㄷ ㄹ ㅁ ㅂ ㅇ 일곱 개만 남는다.
표준 라이브러리만 쓴다.

처리 순서
1. 구두점으로 나눈다. 구두점을 넘는 변동은 없다.
2. 어절마다 사전과 어미 규칙으로 바탕 표기를 고친다(_respell). 된소리와 ㄴ 첨가처럼 글자만 보고는 알 수 없는 변동이다.
3. 앞뒤 어절을 보고 붙여 읽을 자리를 정한다(_link). 의존명사, "못", "안", 수와 단위처럼 붙여 읽는 일이 흔한 자리만 잇는다.
4. 이어지는 두 음절에 연음, 구개음화, 비음화, 유음화, 거센소리되기, 된소리되기를 적용한다(_pair).

근거는 표준 발음법이다. 둘 이상을 허용하거나 현실 발음과 다르면 요즘 서울말 낭독에서 흔한 쪽을 골랐다.
- 낱말 첫머리가 아닌 "의"는 [이], 조사 "의"는 [에]로 읽는다(제5항 다만 4).
- "예, 례" 밖의 ㅖ는 [ㅔ]로 읽는다(제5항 다만 2). 시계[시게].
- ㅈ, ㅉ, ㅊ 뒤의 ㅑ, ㅕ, ㅛ, ㅠ는 ㅏ, ㅓ, ㅗ, ㅜ로 적는다. 소리가 같다. 가져[가저], 하죠[하조].
- 맛있다[마싣따], 멋있다[머싣따](제15항 다만), 김밥[김빱], 불법[불뻡], 거든요[거든뇨].

pronunciation.json의 표기법
- "문'법"      작은따옴표 뒤 첫소리를 된소리로 바꾼다.
- "꽃+잎"      뒤 음절에 ㄴ을 넣는다(제29항).
- "생산~량"    ㄹ을 ㄴ으로 바꾼다(제20항 다만).
- "맛|없"      앞 받침을 대표음으로 바꾼 뒤 이어 읽는다(제15항).
- 앞에 *가 있으면 어절 어디에서나, 없으면 어절 첫머리에서만 찾는다. "!"뒤 글자가 바로 앞에 오면 적용하지 않는다.
- 뒤에 $가 있으면 어절 끝이나 조사 앞에서만 적용한다.

음운 변동 규칙은 공개된 코드(Apache-2.0)를 고쳐 쓴 것이다. 출처는 README.md의 "만든 방법"에 있다. 고친 내용은 다음과 같다.
- 겹받침 처리를 다시 썼다. 원본은 ㄵ, ㄼ, ㄾ 뒤 된소리와 ㄶ, ㅀ 뒤 자음, 겹받침 뒤 ㅎ에서 틀린다.
- 용언 어간, 관형사형, 한자어, 사잇소리의 된소리되기와 ㄴ 첨가, "의", ㅖ, ㅕ 규칙을 새로 썼다.
- 어절을 넘는 변동을 넣었다.
"""

from __future__ import annotations

import json
from pathlib import Path
import re

_DATA = json.loads(Path(__file__).with_name("pronunciation.json").read_text(encoding="utf-8"))

# 유니코드 한글 음절의 번호. 첫소리 0-18, 가운뎃소리 0-20, 끝소리 0-27.
_L = {c: i for i, c in enumerate("ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ")}
_V = {c: i for i, c in enumerate("ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ")}
_T = {c: i for i, c in enumerate(["", *"ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ"])}
_TENSE = {_L[a]: _L[b] for a, b in zip("ㄱㄷㅂㅅㅈ", "ㄲㄸㅃㅆㅉ")}
_ASPIRATE = {_L[a]: _L[b] for a, b in zip("ㄱㄷㅂㅈ", "ㅋㅌㅍㅊ")}
# 받침의 대표음(제9-11항).
_NEUTRAL = {_T[a]: _T[b] for a, b in zip("ㄱㄲㅋㄳㄺㄴㄵㄶㄷㅅㅆㅈㅊㅌㅎㄹㄼㄽㄾㅀㅁㄻㅂㅍㅄㄿㅇ", "ㄱㄱㄱㄱㄱㄴㄴㄴㄷㄷㄷㄷㄷㄷㄷㄹㄹㄹㄹㄹㅁㅁㅂㅂㅂㅂㅇ")}
_NEUTRAL[0] = 0
# 이어 읽을 때 (남는 받침, 넘어가는 첫소리). 겹받침의 ㅅ은 된소리로 넘어간다(제14항).
_LIAISON = {_T[a]: (_T[b], _L[c]) for a, b, c in [
    ("ㄱ", "", "ㄱ"), ("ㄲ", "", "ㄲ"), ("ㄴ", "", "ㄴ"), ("ㄷ", "", "ㄷ"), ("ㄹ", "", "ㄹ"), ("ㅁ", "", "ㅁ"), ("ㅂ", "", "ㅂ"), ("ㅅ", "", "ㅅ"), ("ㅆ", "", "ㅆ"),
    ("ㅈ", "", "ㅈ"), ("ㅊ", "", "ㅊ"), ("ㅋ", "", "ㅋ"), ("ㅌ", "", "ㅌ"), ("ㅍ", "", "ㅍ"), ("ㄳ", "ㄱ", "ㅆ"), ("ㄵ", "ㄴ", "ㅈ"), ("ㄶ", "", "ㄴ"), ("ㄺ", "ㄹ", "ㄱ"),
    ("ㄻ", "ㄹ", "ㅁ"), ("ㄼ", "ㄹ", "ㅂ"), ("ㄽ", "ㄹ", "ㅆ"), ("ㄾ", "ㄹ", "ㅌ"), ("ㄿ", "ㄹ", "ㅍ"), ("ㅀ", "", "ㄹ"), ("ㅄ", "ㅂ", "ㅆ"),
]}


def _split(ch: str) -> list[int]:
    n = ord(ch) - 0xAC00
    return [n // 588, n % 588 // 28, n % 28]


def _join(s: list[int]) -> str:
    return chr(0xAC00 + s[0] * 588 + s[1] * 28 + s[2])


def _coda(ch: str) -> str:
    """받침 자모. 없으면 빈 문자열."""
    return _CODAS[(ord(ch) - 0xAC00) % 28] if ch else ""


_CODAS = list(_T)


def _onset(ch: str, table: dict[int, int]) -> str:
    s = _split(ch)
    return _join([table.get(s[0], s[0]), s[1], s[2]])


def _tense(ch: str) -> str:
    return _onset(ch, _TENSE)


def _add_n(ch: str) -> str:
    return _onset(ch, {_L["ㅇ"]: _L["ㄴ"]})


# ── 사전 ─────────────────────────────────────────────────

def _compile(entry: str) -> tuple[str, str, str, bool, bool]:
    """사전 표기를 (찾을 글자, 바꿀 글자, 바로 앞에 오면 안 되는 글자, 어디서나, 조사 앞에서만)으로 푼다."""
    body, _, block = entry.partition("!")
    anywhere, bounded = body.startswith("*"), body.endswith("$")
    body = body.strip("*$")
    word, out, mark = "", "", ""
    for c in body:
        if c in "'+~|":
            mark = c
            continue
        word += c
        if mark == "'":
            c = _tense(c)
        elif mark == "+":
            c = _add_n(c)
        elif mark == "~":
            c = _onset(c, {_L["ㄹ"]: _L["ㄴ"]})
        elif mark == "|":  # 맛|없 -> 마덦
            prev, cur = _split(out[-1]), _split(c)
            rest, moved = _LIAISON[_NEUTRAL[prev[2]]]
            out = out[:-1] + _join([prev[0], prev[1], rest])
            c = _join([moved, cur[1], cur[2]])
        mark = ""
        out += c
    return word, out, block, anywhere, bounded


_START: dict[str, tuple[str, bool]] = {}
_ANYWHERE: dict[str, tuple[str, str]] = {}
for _kind in ("된소리", "ㄴ첨가", "ㄴ뒤ㄹ", "끊어잇기"):
    for _entry in _DATA[_kind]:
        _word, _out, _block, _any, _bounded = _compile(_entry)
        if _any:
            _ANYWHERE[_word] = (_out, _block)
        else:
            _START[_word] = (_out, _bounded)
for _a, _rest in _DATA["ㄹ한자어"].items():  # 한자어 ㄹ 뒤 ㄷ, ㅅ, ㅈ(제26항)
    for _b in _rest:
        _START.setdefault(_a + _b, (_a + _tense(_b), False))
_START.update({w: (w, False) for w in _DATA["그대로"]})
_START.update({w: (v, False) for w, v in _DATA["바꿔쓰기"].items()})
_LONGEST = max(map(len, [*_START, *_ANYWHERE]))

_JOSA = (r"(?=$|이$|이[나란라며고다랑었에야]|가[^입치격구능족정공]|가$|은|는|을|를|의|에|로|으로|와|과|도|만|까지|부터|보다|마다|처럼|밖에|조차|마저|뿐"
         r"|입니|인|였|예요|이에요|들|별|대비|기준|상승|하락|상한|제)")
_JOSA_RE = re.compile(_JOSA)

_UI_NOUN = frozenset(_DATA["의명사"])
_ISM = frozenset(_DATA["주의명사"])
_L_STEM = tuple(_DATA["ㄹ어간"])
_L_NOUN = frozenset(_DATA["ㄹ체언"])
_L_NOUN_LONG = tuple(w for w in _L_NOUN if len(w) > 1)
_C_STEM = frozenset(_DATA["받침용언"])

# 용언 어간 끝 ㄴ, ㅁ 뒤에서 된소리가 되는 어미(제24항). 피동, 사동의 "기"는 넣지 않는다(제24항 다만).
_ENDING = (r"(?:고(?:서|는|도|야|만|요|나서)?|고(?:있|싶|나).*|다(?:가|가도|가는|고|는|면|며|니|던|지|시피|네|만|거나)?|지(?:만|도|는|를|요|마|말고|만은|않.*|못.*)?|게(?:끔|도|는|만|나|요)?"
           r"|자마자|던(?:데|가|지)?|든(?:지|가)?|더(?:니|라|라도|라고|라면|군|군요|냐|라니까|니만)|도록|거나|거든(?:요)?|거니와|거라|건만|구나|군요|습니.*|습디.*|죠|잖.*|기(?:로|조차|란|보다|까지|는커녕))$")
_NM_STEM = re.compile(rf"^(?P<stem>{'|'.join(sorted(_DATA['ㄴㅁ어간'], key=len, reverse=True))})(?P<end>{_ENDING})")
_NM_SUFFIX = re.compile(rf"^(?P<stem>.*[아어여워와켜려쳐져겨](?:안|신|감|남|담|참|숨|심|품|넘))(?P<end>{_ENDING})")
# 같은 글자의 명사나 다른 용언이 있어서 앞뒤 어절을 보아야 하는 꼴.
_WEAR = re.compile(r"(?:신발|구두|양말|운동화|버선|스타킹|부츠|장화|슬리퍼|하이힐|짚신|고무신|나막신|덧신|축구화|등산화|스케이트|스키|신)(?:을|를|도|만)?$")
_HUG = re.compile(r"(?:아이|아기|애|딸|아들|품에|가슴에|팔로|꼭|꽉|덥석|와락|인형|베개|강아지|고양이|짐|책임|부담|고민|문제|상처|아픔|병|한|빚|무릎|배|머리)(?:을|를)?$")
_NEG = re.compile(r"(?:않|못|마[라세시]|말[고아자]|아니)")

# 관형사형 -(으)ㄹ 뒤에서 된소리가 되는 말(제27항).
_BOUND = re.compile(
    r"(?:것.*|거(?:$|야|예요|에요|에|다|니|니까|라|라고|라는|라면|면|지|지만|죠|고|냐|든|든요|인|는|도|잖.*|란|를|가|로|만)|걸(?:요|로|까)?|건(?:데|데요|가|가요|지|지요|지도|만)?|게(?:요)?"
    r"|겁니.*|수(?:$|가|는|도|를|만|밖에|밖엔|야|요|조차|까지|록)|줄(?:$|을|도|은|만|로|이야|만은)|데(?:$|가|는|도|를|에|로|까지|서|라도|라고|다|나|마다)|바(?:$|를|가|는|에|와|도|이다)"
    r"|지(?:$|도|는|를|요|만|라도|가)|듯.*|적(?:$|에|엔|에는|이|의|은|부터|마다|만)|성(?:싶|부).*|법(?:$|하.*|한.*|도|이.*|은)|즈음.*|겸)$"
)
_FREE = re.compile(
    r"(?:사람|곳|생각|계획|정도|시간|방법|준비|자리|자신|경우|기회|가능성|작정|도리|장소|동안|지경|대상|자격|가치|겨를|구석|시기|시점|집|돈|거리|단계|상황|조건|사이|때마다|셈|거예요|겨를|조짐|기세|길|권리|기분|기미|세라)"
    r"(?=$|이|가|은|는|을|를|의|에|로|으로|과|와|도|만|까지|부터|들|인|입|임|있|없|보|조)"
)
_L_VERB = re.compile(
    r"(?:할|될|갈|올|볼|릴|낼|킬|만들|살|쓸|줄|머물|놀|잠잘|들어설|나설|일어설|다닐|보일|죽일|줄일|높일|붙일|먹일|쓰일|모일|끓일|움직일|벌일|속일|받아들일"
    r"|만날|떠날|일어날|나타날|태어날|끝날|지날|늘어날|달아날|벗어날|살아날|생각날|즐길|맡길|남길|옮길|넘길|숨길|생길|이길|챙길|당길|여길|벗길|섬길|안길"
    r"|고칠|미칠|마칠|다칠|지칠|펼칠|끼칠|그칠|놓칠|합칠|훔칠|거칠|가질|던질|만질|빠질|떨어질|어질|커질|려질|도울|세울|배울|채울|지울|깨울|싸울|외울|태울|치울|키울|피울|다울|로울|려울|까울|머무를|서두를|떠오를|저지를|문지를|둘러볼"
    r"|아닐|어떨|그럴|이럴|둘|탈|펼|설|건널|견딜|느낄|아낄|바뀔|멈출|갖출|맞출|춤출|나눌|바꿀|꿈꿀|가꿀|꺼낼)$|^(?:부를|모를|오를|고를|따를|누를|기를|흐를)$"
)
_COPULA_TIME = frozenset(("내일", "매일", "종일", "온종일", "제일", "휴일", "평일", "생일", "금일", "당일"))

# 수. 한자어 수와 고유어 수 뒤의 단위는 붙여 읽는다.
_SINO = re.compile(r"[영공일이삼사오육칠팔구십백천만억조]+")
_SINO_WORD = re.compile(r"(?:제|약|총|수|몇)?[영공일이삼사오육칠팔구십백천만억조]+여?$")
_NATIVE_WORD = re.compile(r"(?:(?:열|스물|서른|마흔|쉰|예순|일흔|여든|아흔)?(?:한|두|세|네|다섯|여섯|일곱|여덟|아홉)|열|스무|서른|마흔|쉰|예순|일흔|여든|아흔|[백천만]+(?:한|두|세|네|다섯|여섯|일곱|여덟|아홉)|석|넉|서너|두세|네다섯|대여섯|예닐곱|일고여덟)$")
_NUMBER_TAIL = re.compile(r"[일이삼사오육칠팔구십백천][영일이삼사오육칠팔구십백천만억조]*[십백천만억조](?!리)|[일이삼사오육칠팔구십][일이삼사오육칠팔구십]*(?=$|에|이고|입|이며|을|를|으로|로)")
_UNIT = re.compile(
    r"(?:년|명|만|억|조|월|원|위|인|일(?![영공일이삼사오육칠팔구])|분|초|층|호|번|회|세|점|도|등|대|장|시|개|개월|주|주일|퍼센트|프로|미터|그램|마리|메가|밀리|킬로|센티|기가|테라|제곱|시간|배|권|칸|쪽|페이지|단계|차|자리|달러|유로|엔|위안"
    r"|번지|학년|반|박|인분|인승|층|평|동|호선|항|조|절|살|잔|병|달|해|곳|가지|사람|그릇|조각|송이|자루|켤레|군데|건|채|곡|편|줄|벌|쌍|통|컵|봉지|상자|박스|묶음|바퀴|걸음|방울|포기|차례|마디|모금|끼|척|톤|와트|볼트|헤르츠|데시벨|포인트|마일|인치|칼로리|여|섬|말(?=$)|되(?=$)|리(?:$|도|를|나|길|밖|가|는|쯤|에|터))"
)
# 약과 병실을 세는 단위. _UNIT은 뒤 어절의 첫 글자만 볼 때도 쓰므로 따로 둔다.
_DOSE = re.compile(r"(?:단위|정(?=$|씩|을|만|까지|이|입)|알(?=$|씩|을|만|까지|이|입|로)|포(?=$|씩|를|만|까지|이|입)|인실|교대|캡슐|팩|앰플|바늘)")
_L_COUNTER = re.compile(r"(?:개(?!월)|정(?=$|씩|을|만|까지|이|입)|바늘|시(?!리)|살|달(?!러)|번|배|잔|장|병|권|대|곳|가지|사람|군데|건|송이|자루|조각|줄|그릇|벌|봉지|상자|방울|바퀴|걸음|가구|다발|병)")
_SINO_COUNTER = re.compile(r"(?:점|세(?!트)|시(?!리)|조|주(?!소|인)|장|단계|대|등(?!을|의|이$|에|으로|$)|도(?!$)|종|절|단(?!지)|동|초점)")

_NOT_SUFFIX = frozenset(("방법", "마법", "위법", "사법", "무법", "범법", "보증", "인증", "검증", "수증", "고증", "논증", "반증", "예증", "방증", "공증", "기증", "변증", "가증",
                         "달성", "결성", "두권", "세권", "네권", "한권", "강권"))
_OBSTRUENT = frozenset("ㄱㄲㅋㄳㄺㄷㅅㅆㅈㅊㅌㅂㅍㅄ")
_NOT_YO = ("필요", "중요", "긴요", "강요", "동요", "민요", "담요", "종요", "소요", "절요")
# 역 이름이 아닌 "-역". 앞 글자까지 두 글자로 견준다.
_NOT_STATION = frozenset(("번역", "영역", "통역", "전역", "면역", "현역", "병역", "방역", "광역", "반역", "권역", "검역", "단역", "악역", "직역", "완역", "징역", "용역", "음역"))
_N_COMPOUND = re.compile(r"(?<=[가-힣])(?:잎|여름|이불|연필|열차|(?<![참관기])여행|요리|요금|연구[소원실팀비자]|연습|이야기|여섯|여덟|여든|영화[제관]|유람선|야채|양념|윷|엿|약국|양복점)")
_NOT_MEDICINE = frozenset(("협약", "공약", "청약", "절약", "한약", "신약", "농약", "선약", "생약", "만약", "확약", "밀약", "집약", "혈약", "언약", "성약", "강약", "빈약", "백약", "독약", "극약", "탕약", "환약", "명약", "감약"))
_NOT_YONG = frozenset(("이용", "사용", "인용", "활용", "적용", "작용", "운용", "신용", "통용", "겸용", "전용", "관용", "채용", "비용", "내용", "미용", "고용", "허용", "수용", "공용", "실용",
                       "효용", "식용", "약용", "포용", "남용", "혼용", "병용", "상용", "착용", "임용", "유용", "복용", "응용", "중용", "원용", "준용", "차용", "조용", "무용", "범용", "소용", "등용", "선용"))


def _is_l_modifier(word: str, noun_like: bool = False) -> bool:
    """관형사형 어미 -(으)ㄹ로 끝나는 어절인지 짐작한다. noun_like면 확실한 활용형만 고른다."""
    if not word or _coda(word[-1]) != "ㄹ":
        return False
    if word in _L_NOUN or any(word.endswith(n) for n in _L_NOUN_LONG) and not _L_VERB.search(word):
        return False
    if word[-1] == "을":  # 받침 있는 용언 + 을. 조사 "을"과 가른다.
        return len(word) > 1 and (word[-2] in _C_STEM or _coda(word[-2]) == "ㅆ") and not (noun_like and word[-2:] in ("집을", "입을", "신을", "안을", "감을", "속을", "물을", "낮을", "나을", "이을", "부을", "달을", "실을", "막을", "품을", "담을", "숨을", "박을", "업을", "굽을", "빗을", "김을", "밭을", "삶을"))
    if word[-1] in "를칠팔일" and not _L_VERB.search(word):
        return word[-1] == "일" and not noun_like and len(word) > 1 and word not in _COPULA_TIME
    if word[-1] == "들":  # 사람들, 그들
        return word in ("들", "만들", "흔들", "떠들", "힘들", "잠들", "물들", "거들", "시들") or len(word) > 1 and word[-2] in "어아여져와"
    return bool(_L_VERB.search(word)) if noun_like else True


def _l_stem(head: str) -> bool:
    """-지, -게, -거나 앞의 ㄹ이 어간에 속하는지 본다. 알지, 만들지."""
    if head in ("날", "줄", "어떨"):
        return False
    for s in _L_STEM:
        if head == s or len(s) > 1 and head.endswith(s):
            return True
        if len(s) == 1 and head.endswith(s) and (s in "들물불풀끌" or len(head) > 1 and head[-2] in "아어여져와려켜"):
            return True
    return False


def _tense_at(word: str, i: int) -> str:
    return word[:i] + _tense(word[i]) + word[i + 1:]


def _nasal_at(word: str, i: int) -> str:
    return word[:i] + _add_n(word[i]) + word[i + 1:]


def _lookup(word: str) -> str:
    """사전에 있는 낱말의 바탕 표기를 바꾼다."""
    out, i = "", 0
    while i < len(word):
        for n in range(min(_LONGEST, len(word) - i), 1, -1):
            part = word[i:i + n]
            if i == 0 and part in _START:
                value, bounded = _START[part]
                if not bounded or _JOSA_RE.match(word, n):
                    break
            if part in _ANYWHERE:
                value, block = _ANYWHERE[part]
                if not (i and word[i - 1] in block):
                    break
        else:
            out += word[i]
            i += 1
            continue
        out += value
        i += n
    return out


def _numbers(word: str, out: str) -> str:
    """수를 이은 말: 십육[심뉵], 칠십[칠씹], 스물여섯[스물려섣]."""
    chars = list(out)
    for m in _SINO.finditer(word):
        if len(m[0]) < 2:
            continue
        for i in range(m.start() + 1, m.end()):
            prev, cur = word[i - 1], word[i]
            if cur == "육" and _coda(prev):
                chars[i] = "뉵"
            elif cur in "삼사십조" and prev in "일칠팔" and word[i - 1:i + 1] != "일삼":
                chars[i] = _tense(cur)
    m = re.match(r"(열|스물)(다섯|세|셋|댓)", word)
    if m:
        chars[len(m[1])] = _tense(word[len(m[1])])
    if re.match(r"(?:열|여덟)", word):  # 열 개를 붙여 쓴 꼴
        n = 1 if word[0] == "열" else 2
        if _L_COUNTER.match(word, n) and not re.match(r"열(?:대[야류]|병합|장부|개봉|시스)", word):
            chars[n] = _tense(word[n])
    return "".join(chars)


def _verb_tense(word: str, prev: str, nxt: str, alone: bool) -> int | None:
    """ㄴ, ㅁ으로 끝나는 용언 어간 뒤 어미의 자리. 된소리가 되지 않으면 None."""
    m = _NM_STEM.match(word) or _NM_SUFFIX.match(word)
    if not m:
        # "담기 위해"처럼 명사형임이 분명할 때만 "기"를 된소리로 읽는다. 감기, 남기, 신기는 명사나 사동사가 더 흔하다.
        m = re.match(r"(안|신|감|남|담|참|숨|심|품|넘|젊|닮|굶|옮|삶|다듬|껴안|끌어안|뛰어넘)기(?:에|가|도|만|는)?$", word)
        if m and re.match(r"(?:위|힘들|어렵|어려|쉽|쉬|때문|시작|전|싫|좋|까지|바쁘|편하|불편|마련|십상)", nxt):
            return len(m[1])
        return re.match(r"(?:줄넘|뛰어넘)", word).end() if re.match(r"(?:줄넘기|뛰어넘기)", word) else None
    stem, end, at = m["stem"], m["end"], len(m["stem"])
    if word.startswith(("남다르", "삼고초려", "심지어", "참고인", "참고서", "신고식", "신고자", "안다미")):
        return None
    if word == "안다":
        # "안다"는 거의 늘 "알다"의 활용이다("안다"의 현재형은 "안는다"). 낱말만 따로 읽을 때는 기본형으로 본다.
        return at if alone or _HUG.search(prev) else None
    if stem == "안" and end.startswith(("지", "다면", "다고", "다는", "다니", "다네", "다만", "다며", "다지", "다거", "죠", "던데")):
        return at if _HUG.search(prev) or (end == "지" and _NEG.match(nxt)) else None
    if stem == "신" and end.startswith("고"):
        # 상담과 뉴스에서는 신고(申告)가 흔하다. 신는 물건이 앞에 있거나 뒤에 다니다, 나가다가 올 때만 용언으로 본다.
        return at if _WEAR.search(prev) or end == "고" and re.match(r"(?:다니|다녔|나가|나갔|나왔|뛰|걸)", nxt) else None
    if stem == "신" and end.startswith("지"):
        return at if _NEG.match(nxt) or _WEAR.search(prev) else None
    if stem == "참" and end.startswith("고"):
        # 참고(參考)는 하다, 로, 자료와 붙는다. 홀로 쓰인 "참고"는 참다의 활용이 더 흔하다.
        return None if re.match(r"(?:하|했|해|할|한|로|자료|문헌|도서|사항|바랍|부탁|삼아|삼)", nxt) or len(end) > 1 and not re.match(r"고(?:서|는|만|있|나|싶)", end) else at
    if stem in ("감", "검", "심", "숨", "담") and end[0] == "지" and end != "지만":
        # 감지(感知), 검지, 심지, 숨지다가 있다. 부정하는 말이 뒤에 올 때만 용언으로 본다.
        return at if stem == "담" or _NEG.match(nxt) or _NEG.match(end[1:]) else None
    if stem == "삼" and end[0] not in "고다지게" or stem == "삼" and _SINO_WORD.match(prev):
        return None
    return at


def _suffix_rules(word: str, out: str, nxt: str) -> str:
    """어절 안의 어미와 접미사: 할게[할께], 할수록[할쑤록], 서울역[서울력], 할인율[하린뉼]."""
    m = re.match(r"(.*?[가-힣])(수록|지언정|진대|세라)", word)
    if m and _coda(m[1][-1]) == "ㄹ":
        out = _tense_at(out, len(m[1]))
    m = re.match(r"(.+?)(수(?:있|없|가|는|도|밖|를|록)|줄(?:을|도|은|만|로)?$|것|거(?:야|예요|에요|다|니까|라고|라는|죠|잖|같)|겁니|듯|만하|데(?:가|도|는|를|에)?$).*", word)
    if m and _coda(m[1][-1]) == "ㄹ" and _is_l_modifier(m[1]) and not (m[2][0] == "거" and _l_stem(m[1])) and not re.match(r"들것|별것", word):
        out = _tense_at(out, len(m[1]))
    m = re.match(r"(.*[가-힣])(지(?:도|는|를|요|만|가|라도|도요|에|의|조차|며|니|니라|어다|마는)?|게(?:요|나)?|걸(?:요|세)?|건(?:데|가|가요|데요)?|거(?:나|든|든요|니)|세)$", word)
    if m and m[2].startswith("건") and re.search(r"(?:뻘|벌|검붉|물)$", m[1]):  # 시뻘건, 물건
        m = None
    if m and _coda(m[1][-1]) == "ㄹ" and (m[1] not in _L_NOUN or _l_stem(m[1])) and m[1][-1] not in "을" or m and len(m[1]) > 1 and m[1][-1] == "을" and (m[1][-2] in _C_STEM or _coda(m[1][-2]) == "ㅆ"):
        head, end = m[1], m[2]
        stem = _l_stem(head)
        if end[0] == "지":
            # 살지 모르겠다, 알지 궁금하다: 어간 끝 ㄹ이어도 추측의 -ㄹ지면 된소리다.
            guess = re.match(r"(?:모르|모를|몰[라랐]|궁금|고민|결정|정하|정해|정했|의문|미지수)", nxt)
            plain = stem or head[-1] in "일발달월할" and head in ("출발", "관할", "배달", "발", "별", "일", "월") or head == "줄" and _NEG.match(nxt)
            tense = not plain or bool(guess) and not word.endswith("발지")
        elif end[0] == "게":
            tense = not stem or end == "게요" or end == "게" and not nxt and head not in ("길", "달", "멀", "둥글", "가늘", "힘들", "서툴", "거칠")
            tense = tense and head not in ("물", "꽃", "수월", "대")
        elif end in ("거나", "거든", "거든요", "거니"):
            tense = False
        else:
            tense = head not in ("물", "별") and not (stem and end.startswith("거"))
        if head in _L_NOUN and not stem or any(head.endswith(n) for n in ("출발", "관할", "개발", "재활")):
            tense = False
        if tense:
            out = _tense_at(out, len(head))
    if re.search(r"[가-힣]수$", word) and _coda(word[-2]) == "ㄹ" and re.match(r"(?:있|없)", nxt):  # 알수 없는
        out = _tense_at(out, len(word) - 1)
    # 뒷말의 첫소리가 늘 된소리로 나는 사잇소리(제28항): 분홍빛[분홍삗], 호통소리[호통쏘리]
    for m in re.finditer(r"(?<=[가-힣])(?:빛|소리(?!없))", word):
        if _coda(word[m.start() - 1]) in ("ㄴ", "ㅁ", "ㅇ", "ㄹ") and not re.match(r"(?:잔|큰|군|흰|딴|볼멘|센|된|쓴|단|선|한|무슨|맨|그런|이런|[가-힣]*는)소리", word):
            out = _tense_at(out, m.start())
    # ㄹ + 적(的), ㄹ + 값
    for m in re.finditer(r"(?<=[가-힣])적(?=$|인|으로|이|일|임)", word):
        if _coda(word[m.start() - 1]) == "ㄹ":
            out = _tense_at(out, m.start())
    for m in re.finditer(r"(?<=[가-힣])값", word):
        if word[m.start() - 1] != "제":
            out = _tense_at(out, m.start())
    # 한자어 접미사 -법(法), -권(權, 券, 圈), -증(症, 證)과 ㄹ 뒤의 -성(性). 세 음절 이상인 명사에서만 본다.
    m = re.match(r"([가-힣]{2,}?)([법권증성])(?=$|이|은|을|의|에|으로|과|도|만|까지|부터|보다|상)", word)
    if m and m[1][-1] + m[2] not in _NOT_SUFFIX and not re.search(r"(?:한|두|세|네|섯|곱|덟|홉|열|스무|몇|[십백천만])$", m[1]):
        if (m[2] != "성" or _coda(m[1][-1]) == "ㄹ") and word[m.end():m.end() + 1] != ("상" if m[2] == "증" else None):  # 금단증상의 증은 증상(症狀)이다
            out = _tense_at(out, len(m[1]))
    # ㄴ 첨가(제29항)
    for m in _N_COMPOUND.finditer(word):
        i = m.start()
        if _coda(word[i - 1]) and out[i] == word[i]:
            out = _nasal_at(out, i)
    m = re.match(r"([가-힣]{2,})역(?=$|에|은|이|을|으로|까지|부터|과|의|도|만|입|앞|방면|방향|근처|사거리|행)", word)
    if m and _coda(m[1][-1]) and m[1][-1] + "역" not in _NOT_STATION:
        out = _nasal_at(out, len(m[1]))
    m = re.match(r"([가-힣]{2,})용(?=$|으로|품|이|은|을|의|도|기|만|과)", word)
    if m and _coda(m[1][-1]) not in ("", "ㅇ") and m[1][-1] + "용" not in _NOT_YONG:
        out = _nasal_at(out, len(m[1]))
    m = re.match(r"(?:[일이삼사오육칠팔구십]+일|일주일|이틀|사흘|나흘|열흘|보름|한달)분(?=$|을|이|은|만|의|입|씩|으로|까지)", word)  # 오일분[오일뿐]
    if m:
        out = _tense_at(out, m.end() - 1)
    if re.match(r"[일이삼사오육칠팔구십]+인용", word):  # 일인용, 이인용
        out = _nasal_at(out, word.index("인용") + 1)
    m = re.match(r"([가-힣]{2,})약(?=$|이|은|을|의|과|도|만|에|으로|까지|부터|보다|입|인|처럼)", word)  # 약 이름: 혈압약[혀람냑]
    if m and _coda(m[1][-1]) and m[1][-1] + "약" not in _NOT_MEDICINE:
        out = _nasal_at(out, len(m[1]))
    m = re.match(r"([가-힣]+[가-힣])율(?=$|이|은|을|의|로|과|도|만|에|인|입)", word)
    if m and len(m[1]) > 1 and _coda(m[1][-1]) == "ㄴ" and m[1][-1] + "율" not in ("환율", "운율", "선율"):
        out = _nasal_at(out, len(m[1]))
    if len(word) > 1 and word[-1] == "요" and _coda(word[-2]) and not word.endswith(_NOT_YO):
        out = _nasal_at(out, len(word) - 1)
    return out


# 홀로 쓰면 "명사 + 조사 의"가 더 흔하지만, 뒤에 이 말이 오면 한 낱말로 보는 것
_UI_CONTEXT = {
    "이의": r"제기|신청|있|없", "성의": r"표시|있|없|껏", "본의": r"아니", "수의": r"계약", "악의": r"없|있", "선의": r"경쟁|피해|거짓", "열의": r"있|없|보",
}
# 단위로도 쓰는 말: 세 명의[세 명에], 이번 주의[이번 주에]
_UI_UNIT = frozenset(("명의", "건의", "회의", "편의", "동의", "주의"))


def _ui(word: str, out: str, prev: str, nxt: str) -> str:
    """낱말 첫머리가 아닌 의는 [이], 조사 의는 [에]."""
    chars = list(out)
    for i in range(1, len(word)):
        if word[i] == "의" and chars[i] == "의":
            last = i == len(word) - 1
            stem = word[:i]
            noun = word in _UI_NOUN or word.endswith("주의") and word[:-2] in _ISM or word in _UI_CONTEXT and re.match(_UI_CONTEXT[word], nxt)
            if word in _UI_UNIT and (_SINO_WORD.match(prev) or _NATIVE_WORD.match(prev) or re.search(r"(?:몇|여러|수십|수백|수천|이번|다음|지난|매|첫|마지막)$", prev)):
                noun = False
            chars[i] = "에" if last and stem and not noun else "이"
    return "".join(chars)


def _respell(word: str, prev: str, nxt: str, alone: bool) -> str:
    out = _numbers(word, _lookup(word))
    at = _verb_tense(word, prev, nxt, alone)
    if at is not None:
        out = word[:at] + _tense(word[at]) + word[at + 1:]
    out = _suffix_rules(word, out, nxt)
    # 앞뒤를 보아야 하는 명사
    if word.startswith("인용") and _SINO_WORD.match(prev):
        out = _nasal_at(out, 1)
    elif re.match(r"안과(?!병원|의원)", word) and not re.match(r"(?:밖|바깥|겉|뚝|떨어|다르|다른|달리)", nxt):
        out = _tense_at(out, 1)  # "안과 밖"만 빼면 병원 이름이 흔하다
    elif word == "시가" and re.match(r"(?:총액|기준|대비|표시|수준)", nxt):
        out = "시까"
    elif re.match(r"(?:문|이)과(?:$|를|로|는|가|계|대)", word) and re.match(r"(?:문|이)과|.*(?:학생|출신|나왔|졸업|전공|계열|수학|취업)", nxt + prev):
        out = _tense_at(out, 1)
    elif word.startswith("인적") and (word[2:3] in ("이", "은", "도", "을") or re.match(r"(?:드문|없|끊|뜸)", nxt)):
        out = "인적" + out[2:]  # 인적(人跡)
    elif re.match(r"(?:판매|매매|전세|월세|공시|출고|소매|도매|경매|시초|현재|소비자|거래|최고|회원)가(?:는|를|의|로|도|에|와|보다|입니다|대비)", word):
        out = _tense_at(out, word.index("가", 1))
    elif word == "열도" and re.search(r"일본|한반도", prev):
        out = "열또"
    if re.search(r"ㄹ지$", _decompose_tail(prev)) and re.match(r"말지", word):
        out = _tense_at(out, 1)  # 할지 말지
    return _ui(word, out, prev, nxt)


def _decompose_tail(word: str) -> str:
    return _coda(word[-2]) + word[-1] if len(word) > 1 else ""


# ── 어절 사이 ────────────────────────────────────────────

_NI_VERB = re.compile(r"(?:이기|이겨|이긴|이길|잊|읽|입[고어었는을지혀]|입[^니장구]|열[고리려었린릴어]|여[는니]|엮|이루|이뤄|이룰|이룬|익[^숙]|예[쁘뻐쁜])")
_WORK = re.compile(r"일(?:$|이|을|은|도|만|로|에|과|의|들|입|인|하|처럼|까지|부터|이야|거리)")
_ADNOMINAL = re.compile(r"(?:은|한|된|던|간|온|본|른|런|떤|든|슨|난|진|친|킨|긴|린|낸|[하되있없않가오보먹쓰리르드기지]는)$")
_PREFIX_WORD = frozenset(("몇", "첫", "각", "옛", "온", "맏", "뭇"))


def _link(prev: str, word: str, after: str) -> tuple[bool, bool, bool]:
    """(이어 읽는지, 첫소리를 된소리로 바꾸는지, ㄴ을 넣는지)를 돌려준다."""
    if not prev:
        return False, False, False
    sino, native = bool(_SINO_WORD.match(prev)), bool(_NATIVE_WORD.match(prev))
    n_word = word[0] in "이일입잎야약여연열영예요용유육윷"
    # 수와 수, 수와 단위
    if sino and prev[-1] in "십백천만억조" and _NUMBER_TAIL.match(word):  # 만 이천, 이십억 육천. 전화번호의 도막은 잇지 않는다
        return True, False, word[0] == "육"
    if prev[-1] == "점" and _SINO_WORD.match(word):  # 이 점 육
        return word[0] == "육", False, word[0] == "육"
    if sino and word == "점" and _SINO_WORD.match(after):  # 소수점은 [쩜]으로 읽는다
        return True, True, False
    if prev.endswith("일") and word == "일" and sino:  # 일일 일 회: 앞은 날수이고 뒤는 횟수다
        return False, False, False
    if sino and (_UNIT.match(word) or _DOSE.match(word)):
        return True, prev[-1] in "일칠팔" and bool(_SINO_COUNTER.match(word)), False
    if native and (_UNIT.match(word) or _DOSE.match(word)):
        return True, bool(re.search(r"(?:열|여덟)$", prev)) and bool(_L_COUNTER.match(word)), False
    if prev in _PREFIX_WORD or re.match(r"몇(?:십|백|천|만)?$", prev):
        return True, False, prev in ("옛", "첫") and n_word and word[:2] not in ("인상", "인사", "이유")
    if prev == "쉴" and word.startswith("새"):  # 쉴 새 없이
        return False, True, False
    if prev == "올" and re.match(r"(?:여름|연말|연초|연휴)", word):
        return True, False, True
    if sino and word.startswith("인용"):  # 이 인용
        return True, False, False
    # 부정 부사
    if prev == "못" and not re.match(r"(?:을|이$)", word) or prev in ("안", "잘") and _NI_VERB.match(word):
        return True, False, bool(_NI_VERB.match(word))
    if prev == "안" and re.match(r"(?:아[프픈파팠]|와|왔|오[고는지면]|온|올|했|해|하|한|할|함|합|외|울|웃|올라|알려|어울|없|아깝|어려|얼)", word):
        return True, False, False
    # 의존명사와 보조용언
    if re.search(r"[것거]$", prev) and re.match(r"(?:같|아니|없)", word) and prev[-1] == "것":
        return True, False, False
    if prev == "적" and re.match(r"(?:있|없)", word) or prev == "듯" and re.match(r"(?:하|한|해|했|합|싶)", word):
        return True, False, False
    if re.search(r"(?:웃음|울음|신음|기침|종|총|발|신발|말|숨|문|물|새|바람|벨|고함|비명|천둥|방울|노래|파도)$", prev) and re.match(r"소리(?!없)", word):
        return False, True, False
    if prev in ("신발", "발") and word.startswith("자국"):
        return False, True, False
    if _coda(prev[-1]) in _OBSTRUENT and re.match(r"하(?:[였여고는지면겠니게기며려자던]|$)|[했해](?:[서요야도다던겠지]|$)|합니", word) and len(prev) > 1:
        return True, False, False  # 띄어 쓴 접미사 "하다": 윤택 하였다
    if re.match(r"(?:밥|국)$", prev) and re.match(r"먹", word):
        return True, False, False
    if prev in ("옷", "책", "글") and re.match(r"입[고어었는을지다으은혀히습거던]|읽", word):
        return True, False, True
    if _is_l_modifier(prev):
        if _BOUND.match(word) and not (word[0] == "줄" and re.match(r"(?:사람|수|것|거|게|때|돈)", after)):
            return False, True, False
        if re.match(r"수(?:$|가|는|도|밖|록|를)", word):
            return False, True, False
    elif _coda(prev[-1]) == "ㄹ" and re.match(r"수(?:$|가|는|도)", word) and re.match(r"(?:있|없|밖)", after):
        return False, True, False
    if _is_l_modifier(prev, noun_like=True):
        if _WORK.match(word) and not _UNIT.match(after[:1] or "-") or re.match(r"(?:이유|예정|이야기|얘기|여유|여지)", word):
            return True, False, True
        if _FREE.match(word):
            return False, True, False
    if _ADNOMINAL.search(prev) and _WORK.match(word) and prev not in ("나는", "저는", "너는", "이는", "리는", "그는") and not (word == "일" and _UNIT.match(after[:1] or "-")):
        return True, False, True
    if prev in ("한", "큰", "맨") and re.match(r"(?:입|잎)(?:$|에|만|으로|크기|베|먹)", word):
        return True, False, True
    if word in ("역", "역에", "역에서", "역은", "역이", "역까지") and _coda(prev[-1]) and len(prev) > 1 and not _ADNOMINAL.search(prev):
        return True, False, True
    return False, False, False


# ── 음운 변동 ────────────────────────────────────────────

def _pair(cur: list[int], nxt: list[int], cur_ch: str, across: bool) -> None:
    """이어지는 두 음절 사이의 변동을 적용한다. across는 어절을 넘는 자리다."""
    t = _CODAS[cur[2]]
    if across:  # 어절을 넘을 때는 대표음으로 바꾼 뒤 잇는다. 못 와[모돠]
        if t not in ("ㅎ", "ㄶ", "ㅀ"):
            cur[2] = _NEUTRAL[cur[2]]
            t = _CODAS[cur[2]]
    if not t:
        return
    c, v = nxt[0], nxt[1]
    front = v in (_V["ㅣ"], _V["ㅕ"])
    if c == _L["ㅇ"]:
        if t == "ㅇ":
            return
        if t in ("ㄷ", "ㅌ", "ㄾ") and front and not across:  # 구개음화(제17항)
            nxt[0], cur[2] = _L["ㅈ" if t == "ㄷ" else "ㅊ"], _T["ㄹ" if t == "ㄾ" else ""]
        elif t == "ㅎ":
            cur[2] = 0
        else:
            cur[2], nxt[0] = _LIAISON[cur[2]]
        return
    if c == _L["ㅎ"]:  # 거센소리되기(제12항). ㄴ, ㄹ, ㅁ, ㅇ 뒤의 ㅎ은 그대로 둔다.
        close = front and not across
        table = {
            "ㄱ": ("", "ㅋ"), "ㄲ": ("", "ㅋ"), "ㅋ": ("", "ㅋ"), "ㄳ": ("", "ㅋ"), "ㄺ": ("ㄹ", "ㅋ"), "ㅂ": ("", "ㅍ"), "ㅍ": ("", "ㅍ"), "ㅄ": ("", "ㅍ"), "ㄼ": ("ㄹ", "ㅍ"), "ㄿ": ("ㄹ", "ㅍ"),
            "ㄷ": ("", "ㅊ" if close else "ㅌ"), "ㅌ": ("", "ㅊ" if close else "ㅌ"), "ㅈ": ("", "ㅊ" if close else "ㅌ"), "ㄵ": ("ㄴ", "ㅊ"), "ㅊ": ("", "ㅌ"), "ㅅ": ("", "ㅌ"), "ㅆ": ("", "ㅌ"),
            "ㅎ": ("", "ㅎ"), "ㄶ": ("ㄴ", "ㅎ"), "ㅀ": ("ㄹ", "ㅎ"), "ㄾ": ("ㄹ", "ㅊ" if close else "ㅌ"),
        }
        if t in table:
            cur[2], nxt[0] = _T[table[t][0]], _L[table[t][1]]
        else:
            cur[2] = _NEUTRAL[cur[2]]
        return
    if t in ("ㅎ", "ㄶ", "ㅀ"):
        rest = {"ㅎ": "", "ㄶ": "ㄴ", "ㅀ": "ㄹ"}[t]
        if c in _ASPIRATE or c == _L["ㅅ"]:
            cur[2], nxt[0] = _T[rest], _ASPIRATE.get(c, _L["ㅆ"])
            return
        cur[2] = _T[rest] if rest else _T["ㄷ"]
    elif t == "ㄺ" and c == _L["ㄱ"] and cur_ch not in "닭흙칡삵":  # 용언의 ㄺ은 ㄱ 앞에서 [ㄹ](제11항 다만)
        cur[2], nxt[0] = _T["ㄹ"], _L["ㄲ"]
        return
    elif cur_ch == "밟" and not across:  # 밟-은 자음 앞에서 [밥](제10항 다만)
        cur[2] = _T["ㅂ"]
    elif t in ("ㄵ", "ㄾ") or t == "ㄼ" and cur_ch != "덟":  # 제24항, 제25항
        cur[2] = _NEUTRAL[cur[2]]
        nxt[0] = _TENSE.get(c, c)
    else:
        cur[2] = _NEUTRAL[cur[2]]
    t, c = _CODAS[cur[2]], nxt[0]
    nasal = {"ㄱ": "ㅇ", "ㄷ": "ㄴ", "ㅂ": "ㅁ"}
    if t in nasal:
        if c in (_L["ㄴ"], _L["ㅁ"], _L["ㄹ"]):  # 비음화(제18항, 제19항)
            cur[2] = _T[nasal[t]]
            if c == _L["ㄹ"]:
                nxt[0] = _L["ㄴ"]
        else:  # 된소리되기(제23항)
            nxt[0] = _TENSE.get(c, c)
    elif t in ("ㅁ", "ㅇ") and c == _L["ㄹ"]:
        nxt[0] = _L["ㄴ"]
    elif t == "ㄴ" and c == _L["ㄹ"]:  # 유음화(제20항)
        cur[2] = _T["ㄹ"]
    elif t == "ㄹ" and c == _L["ㄴ"]:
        nxt[0] = _L["ㄹ"]


_PLAIN_VOWEL = {_V[a]: _V[b] for a, b in zip("ㅑㅒㅕㅖㅛㅠ", "ㅏㅐㅓㅔㅗㅜ")}


def _finish(s: list[int]) -> None:
    onset = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"[s[0]]
    if s[1] == _V["ㅢ"] and onset != "ㅇ":
        s[1] = _V["ㅣ"]
    elif s[1] == _V["ㅖ"] and onset not in "ㅇㄹㄴ":
        s[1] = _V["ㅔ"]
    if onset in "ㅈㅉㅊ":
        s[1] = _PLAIN_VOWEL.get(s[1], s[1])


def _phrase(text: str) -> str:
    """구두점이 없는 한 도막."""
    parts = re.split(r"([가-힣]+)", text)
    words = parts[1::2]
    if not words:
        return text
    links = [(False, False, False)]
    links += [_link(words[i - 1], words[i], words[i + 1] if i + 1 < len(words) else "") for i in range(1, len(words))]
    syllables: list[list[int]] = []
    chars = ""
    starts = set()
    linked = set()
    for i, word in enumerate(words):
        base = _respell(word, words[i - 1] if i else "", words[i + 1] if i + 1 < len(words) else "", len(words) == 1)
        joined, tense, insert = links[i]
        if tense:
            base = _tense(base[0]) + base[1:]
        if insert:
            base = _add_n(base[0]) + base[1:]
        starts.add(len(chars))
        if joined:
            linked.add(len(chars))
        chars += word
        syllables += [_split(c) for c in base]
    for i, cur in enumerate(syllables):
        follows = i + 1 < len(syllables) and (i + 1 not in starts or i + 1 in linked)
        if follows:
            _pair(cur, syllables[i + 1], chars[i], i + 1 in linked)
        else:
            cur[2] = _NEUTRAL[cur[2]]
        _finish(cur)
    said = "".join(map(_join, syllables))
    at = 0
    for k in range(1, len(parts), 2):
        n = len(parts[k])
        parts[k] = said[at:at + n]
        at += n
    return "".join(parts)


def pronounce(spoken: str) -> str:
    """말하는 한글 문장에 음운 변동을 적용한다. 한글이 아닌 글자는 그대로 둔다."""
    return "".join(_phrase(p) if i % 2 == 0 else p for i, p in enumerate(re.split(r"([^가-힣 ]+)", spoken)))
