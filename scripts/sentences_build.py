"""문장 후보를 거르고, 겹친 것을 버리고, 학습, 검증, 평가로 나눠 고정한다.

    .venv/bin/python scripts/sentences_build.py --out data/sentences-draft   # 연습
    .venv/bin/python scripts/sentences_build.py                              # 평가, 검증, 파일럿을 고정한다
    .venv/bin/python scripts/sentences_build.py --extend --total 17500       # train.jsonl 뒤에 학습 문장을 덧붙인다

첫 실행은 평가 160개, 검증 160개, 파일럿 1,300개를 정한다. test.jsonl이 이미 있으면 아무것도 쓰지 않고 오류를 낸다.
--extend는 있는 줄을 하나도 바꾸지 않는다. 평가와 검증 파일의 sha256이 summary.json과 다르면 멈춘다.
입력(data/sources, data/raw)이 같으면 결과도 같다. id는 출처와 글의 sha256으로 정한다.

거르는 순서: 글자와 모양 -> 말투와 내용 -> 모델이 매긴 자연스러움 점수 -> 발음과 길이 -> 겹침 -> 첫머리와 말끝의 쏠림 -> 몫 채우기.
"""
import argparse, collections, hashlib, json, math, random, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
RAW = ROOT / "data/raw"
CV_SOURCE = ROOT / "data/sources/cv-ko-sentence-collector.txt"
CV_SHA256 = "75be2666283aa11750903644eb0dfae9994ffe1ecbac20fc4e0d607aed5ffd1d"
CV_COMMIT = "913cb7a6eedc177d07eeef9b3ea3191072d5baaf"
LICENSES = {"cv-ko": "CC0-1.0", "qwen3.6": "Apache-2.0(모델 출력)", "template": "project"}
PREFIX = {"cv-ko": "cv", "qwen3.6": "qw", "template": "tp"}
CATEGORIES = ("대화", "안내", "상담", "뉴스", "설명", "질문", "감탄", "숫자", "영어", "이야기")
SEED = 20261226

DUPLICATE, LEAK = 0.6, 0.5          # 3-gram Jaccard: 버리는 값, 학습과 평가 사이에 두면 안 되는 값
HEAD, TAIL = 12, 8                  # 첫머리와 말끝에서 보는 글자 수(빈칸과 구두점을 뺀다)
MAX_HEAD, MAX_TAIL = 3, 24          # 같은 첫머리, 같은 말끝이 나올 수 있는 최대 횟수
MAX_FIRST = 0.012                   # 같은 첫 어절이 차지할 수 있는 최대 비율
MAX_ENDING = 0.05                   # 같은 마지막 네 글자(「있습니다」, 「겠습니다」)가 차지할 수 있는 최대 비율
LEAST_SCORE = {"cv-ko": 3.3, "qwen3.6": 4.5}  # 모델이 매긴 말과 뜻의 점수(1-5) 가운데 낮은 쪽의 최솟값
SOUND_SCORE = 4.3                   # 드문 소리를 채우려고 쓴 문장의 최솟값. 「걔」, 「얘」 같은 말은 점수가 낮게 나온다
GOOD_SCORE = 4.6                    # 이 점수 이상인 것을 먼저 고른다. 평가 문장은 모두 이 점수 이상이다
MAX_MULTI = 0.15                    # 두 문장 이상을 이어 쓴 항목이 차지할 수 있는 최대 비율
SHARE = {"cv-ko": 0.25, "template": 0.15}
BANDS = ((3, 10, 0.12), (11, 25, 0.33), (26, 45, 0.33), (46, 75, 0.20), (76, 85, 0.02))
# 갈래마다 차지할 수 있는 최대 비율. 대화, 안내, 상담을 합쳐 절반쯤으로 둔다.
CATEGORY_SHARE = {"대화": 0.18, "안내": 0.18, "상담": 0.17, "뉴스": 0.10, "설명": 0.11, "질문": 0.09, "감탄": 0.06, "숫자": 0.08, "영어": 0.08, "이야기": 0.05}
# 저절로는 모자라는 것을 이 비율까지 먼저 넣는다: 드문 소리를 채우려고 쓴 문장, 말줄임표, 로마자, 숫자, 쉼표, 「-니다」로 끝나지 않는 문장
FIRST = ((0.09, lambda r: r.get("sound")), (0.025, lambda r: "…" in r["text"]), (0.06, lambda r: re.search("[A-Z]", r["text"])),
         (0.18, lambda r: re.search(r"\d", r["text"])), (0.36, lambda r: "," in r["text"]), (0.6, lambda r: not re.search(r"니다[.?!…]$", r["text"])), (1.0, lambda r: True))
EVAL, PILOT = 160, 1300
POOL = 7000                         # 첫 실행에서 갈래와 길이의 비율을 맞춰 골라 두는 수. 여기서 평가, 검증, 파일럿을 뽑는다


# ---- 글을 다루는 작은 함수 ----

def key(text):
    """겹침을 볼 때 쓰는 글. 빈칸과 구두점을 지운다."""
    return re.sub(r"[^가-힣0-9A-Za-z]", "", text).lower()


def grams(text, n=3):
    k = key(text)
    return frozenset(k[i:i + n] for i in range(len(k) - n + 1)) or frozenset([k])


def jaccard(a, b):
    same = len(a & b)
    return same / (len(a) + len(b) - same) if same else 0.0


def copied(g, shown):
    """보기 문장과 3-gram이 절반 넘게 겹치는가. 긴 문장 속에 보기가 통째로 든 것도 찾으려고 짧은 쪽을 기준으로 잰다."""
    return any(len(g & e) >= 0.5 * min(len(g), len(e)) for e in shown)


def multi(text):
    return len(re.findall(r"[.?!…](?=\s|$)", text)) > 1


def syllables(spoken):
    return len(re.findall(r"[가-힣]", spoken))


def band(n):
    return next((i for i, (low, high, _) in enumerate(BANDS) if low <= n <= high), None)


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def make_id(source, text):
    return f"{PREFIX[source]}-{sha(text)[:12]}"


class Near:
    """3-gram Jaccard가 threshold 이상인 짝을 찾는다. 드문 gram 몇 개만 색인해도 빠뜨리지 않는다."""

    def __init__(self, threshold, frequency):
        self.threshold, self.frequency = threshold, frequency
        self.index, self.sets = collections.defaultdict(list), []

    def _prefix(self, g):
        ordered = sorted(g, key=lambda x: (self.frequency.get(x, 0), x))
        return ordered[:len(g) - math.ceil(self.threshold * len(g) - 1e-9) + 1]

    def matches(self, g):
        seen = set()
        for x in self._prefix(g):
            for i in self.index.get(x, ()):
                if i not in seen:
                    seen.add(i)
                    if jaccard(g, self.sets[i]) >= self.threshold:
                        yield i

    def add(self, g):
        for x in self._prefix(g):
            self.index[x].append(len(self.sets))
        self.sets.append(g)


def gram_frequency(sets):
    return collections.Counter(x for g in sets for x in g)


# ---- 규칙으로 거르기 ----

ALLOWED = re.compile(r"^[가-힣0-9A-Za-z ,.?!…%:\-]+$")
FOREIGN = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff\u0400-\u04ff]")
# 옛 소설, 성경, 사투리에서만 나오는 말끝과 표기
ARCHAIC = re.compile(
    r"(니라|리라|지라|도다|로다|나이다|소이다|사오|사외다|외다|웨다|하오|시오이다|느냐|더냐|거라|려무나|구려|그려|게나|일세|이오|겠소|았소|었소|했소|였소|있소|없소|하소|하게|시우|수다레|읍니다|올시다|으오|네그려|"
    r"인가베|구먼유|유우|드래요|당께|랑께|지라우|예유|이구마|데이|꾸마|노라|는고|던고|을꼬|할꼬|런가|을런지|으랴|하랴|이랴|리오|건만|건마는|지마는|더이다|었느|는지라|거늘|매|느뇨|니이다|세그려|ㅂ세|읍시요|십시요|시요)[.?!…]*$"
    r"|(하였|되었느|가로되|이르되|너희|여호와|하나님|예수|주께|그리하|아니하|못하였|하더니|더라도 이|말미암|행하|악인|의인|미련한 자|지혜로운 자|간음|율법|제사장|선지|이스라엘|유다|가라사대|"
    r"허구|헌테|현테|어데|그러허|못허|아니허|허지|허는|허면|허고|헐 |뵈구|두구|가지구|하구|이구,|읍내|순사|신작로|행랑|아씨|서방님|마님|나리|영감|기생|주재소|면장|소작|지주|마름|서방은|김첨지|첨지|유서방|이서방|생원|아범|어멈|계집|사내놈|"
    r"쌀섬|가마니|곰방|담뱃|궐련|전차|인력거|원 짜리|십 전|오 전|일 전|이십 전|사십 전|조선|왜놈|동무|여공|감독이|농민회|학원 집|회관|건배|덕호|신철|옥점|선비|간난|첫째|동혁|영신|춘우|기만이|기만은|원재|인숙|계숙|복순|개똥|치삼|백씨|길용|유복|풍헌|양석|정근|"
    r"위선|무시로|연해|별안간|이윽고|비로소 그|하였으나|되어지|아니라면은|인제|아즉|어찌하여|어찌나|여하간|좌우간|도무지 그|그네의|저희들끼리|그대|당신네|자네|임자)")
HARM = re.compile(
    r"(씨발|시발|씹|좆|병신|지랄|개새|새끼야|이놈|저놈|그놈|놈들|놈의|놈이|놈은|이년|저년|그년|년아|년이 |년의|오라질|육시|빌어먹|우라질|염병|미친놈|미친년|미친 |꺼져|닥쳐|죽여|죽이|살인|자살|목을 매|시체|송장|피를 흘|강간|성폭|섹스|창녀|기생|음란|야동|"
    r"가슴을 만|입을 맞추|입술을|키스|애무|벌거벗|벗은 몸|젖가슴|유방|엉덩이|깜둥이|흑인|동성애|게이|장애자|불구|절름발|귀머거리|벙어리|장님|소경|언청이|마약|대마초|담배|술집|(?<![가-힣])술[이을에만도은과 ]|술 취|소주|막걸리|맥주|와인|양주|만취|"
    r"대통령|국회|국무|총리|장관|선거|투표|의원[이은을과]|헌법|탄핵|총선|대선|여당|야당|민주당|국민의힘|좌파|우파|빨갱이|공산|사회주의|독재|계엄|정권|정당은|북한|김정|박근혜|문재인|윤석열|이재명|이명박|노무현|박정희|이승만|전두환|트럼프|바이든|시진핑|"
    r"하느님|부처님|목사|신부님|스님|교회|성당|기도하|예배|"
    r"주식|코인|비트코인|투자|수익률|매수|매도|도박|로또|처방|투약|복용량|항암|암에 걸)")
# 상표와 실존 회사. 흔한 일반 낱말과 겹치는 것은 넣지 않는다.
BRAND = re.compile(
    r"(환경부|교육부|국토부|국토교통부|복지부|문체부|행안부|농식품부|산업부|과기부|질병관리청|식약처|통계청|한국은행|금감원|빅스비|라이언|삼성|엘지|LG|현대차|현대자동차|기아차|에스케이|SKT|KT[^X]|KT$|유플러스|네이버|카카오|카톡|쿠팡|배달의민족|배민|당근마켓|토스|구글|애플|아이폰|아이패드|갤럭시|유튜브|유튜버|넷플릭스|페이스북|인스타|트위터|틱톡|마이크로소프트|윈도우|"
    r"엑셀|파워포인트|챗GPT|챗지피티|GPT|오픈AI|테슬라|벤츠|나이키|아디다스|스타벅스|맥도날드|이케아|다이소|올리브영|이마트|롯데|신세계|농심|오뚜기|CJ|비자카드|신한|국민은행|하나은행|우리은행|손흥민|김연아|방탄소년단|BTS|블랙핑크|아마존|줌으로|슬랙|노션|깃허브|포토샵|스팸|"
    r"초코파이|박카스|포스트잇|스카치|호치키스|코카콜라|펩시|한글과컴퓨터|서울대|연세대|고려대|카이스트|KBS|MBC|SBS|YTN|JTBC)")
PRIVATE = re.compile(r"\d{6}-\d{7}|주민\s?등록\s?번호는|계좌 번호는 \d|\S+@\S+")
OPEN_ENDING = re.compile(r"(고|며|나|자|서|니|면|는데|지만|의|을|를|은|는|이|가|에|와|과|로|도|만|던|한|된|할|될|적|채|듯|듯이|까지|부터|동안|그는|때|중에)[.…]?$")
CLOSED_ENDING = re.compile(r"(다|요|죠|까|니다|세요|네|지|어|아|야|자|래|게|군|구나|걸|냐|니|나|라|여|해|돼|봐|가|데|고|음|함)[.?!…]*$")
QUESTION = re.compile(r"(까요|나요|가요|니까|을까|를까|할까|일까|볼까|갈까|냐|습니까|ㅂ니까|은가|는가|던가)[.]?$")


TYPO = re.compile(r"니다면서|요면서|되요|됬|할께|갈께|드릴께|볼께|뵈요|몇일|어떻해|[렵쉽깝덥춥맙럽겁]으[니면므]|안되[요서]|금새 |왠만|오랫만|설레이|바래요")


def misspelled(text):
    """맞춤법이 틀린 말. 받침과 맞지 않는 조사(금요일으로, 책를)도 찾는다."""
    if TYPO.search(text):
        return True
    for m in re.finditer(r"([가-힣])(으로|를)(?![가-힣])", text):
        tail = (ord(m[1]) - 0xAC00) % 28
        if m[2] == "으로" and tail in (0, 8) or m[2] == "를" and tail:
            return True
    return False


def tidy(text, source):
    """모양만 고친다. 낱말은 바꾸지 않는다."""
    text = text.replace("\u200b", "").replace("...", "…").replace("‥", "…").replace("～", "~")
    text = re.sub(r"…+", "…", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = text.strip("\"“”'‘’「」 ")
    if text and text[-1] not in ".?!…" and (source == "cv-ko" or CLOSED_ENDING.search(text)):
        text += "?" if QUESTION.search(text) else "."
    text = re.sub(r"\s+([,.?!…])", r"\1", text)
    text = re.sub(r"([!?])\1+", r"\1", text)
    text = re.sub(r"…\.", "…", text)
    return text


def reject(text, source):
    """버릴 이유를 돌려준다. 남길 문장이면 None이다."""
    if FOREIGN.search(text):
        return "한자나 다른 글자"
    if not ALLOWED.match(text):
        return "쓰지 않는 기호"
    if text[-1] not in ".?!…":
        return "끝맺지 않은 문장"
    if not re.match(r"[가-힣0-9A-Z]", text):
        return "첫 글자"
    if re.search(r"[a-z]", re.sub(r"(?<=\d)(?:km|kg|cm|mm|ml|m|g)(?![a-zA-Z])", "", text)):
        return "로마자 소문자"
    if HARM.search(text):
        return "내용(욕설, 혐오, 성, 술, 정치, 종교, 투자)"
    if BRAND.search(text):
        return "실존 이름"
    if PRIVATE.search(text):
        return "개인정보 모양"
    if re.search(r"[가-힣]{14,}", text):
        return "띄어쓰기"
    if re.search(r"(.{2,})\1\1", key(text)) and source != "template":
        return "되풀이"
    if source == "qwen3.6":
        k = key(text)
        if len({k[i:i + 9] for i in range(len(k) - 8)}) < len(k) - 8:
            return "되풀이"
        if misspelled(text):
            return "맞춤법"
    if text.count(",") > 5:
        return "쉼표가 많다"
    if source == "cv-ko":
        if ARCHAIC.search(text):
            return "옛말이나 사투리"
        if not CLOSED_ENDING.search(text) or OPEN_ENDING.search(text) and not re.search(r"[?!]$", text) and not re.search(r"(네|지|어|아|게)[.]$", text):
            return "반쪽 문장"
    if source == "qwen3.6":
        if re.search(r"(니다|[할갈볼줄둘될낼릴칠길을]게요?|있다|없다|했다|한다|이다)\?$", text):
            return "묻는 말이 아닌데 물음표"
        if not CLOSED_ENDING.search(text) or re.search(r"[^라다자냐]고[.!]$|(며|면서|므로|때문에|으로|에서|에게|을|를|의|은|는)[.!]$", text) or re.search(r"(을|를|의|에서|으로|며)[?…]$", text) and syllables(text) > 8:
            return "반쪽 문장"
        if re.search(r"(문장|대본|주제|말끝|한글 \d+자)[은는이가을를]? ?[:：]", text) or text.startswith(("갈래", "상황", "주제")):
            return "모델의 군말"
        if re.match(r"(고객|상담원|직원|기사|손님|엄마|아빠|친구|A|B)\s?:", text):
            return "말하는 사람 표시"
    return None


CLEAR_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?\s?(?:만\s?\d*천?\s?)?(?:원|%|시간|시|분|층|명|개월|개|월|일|년|km|kg|cm|mm|ml|g|m|도|세|살|쪽|회|점|주|권|장|잔|병|마리|학년|리터|GB|MB)(?![가-힣]*째)")
CLEAR_WORDS = {"PDF", "USB", "QR", "GPS", "TV", "PC", "AI", "IT", "LED", "SNS", "API", "URL", "CCTV", "ATM", "KTX"}


def reads_one_way(text):
    """받아쓰기로 채점해도 되는 글인가. 번호, 전화번호, 버전, 비, 범위처럼 두 가지로 읽을 수 있는 것은 아니다."""
    rest = CLEAR_NUMBER.sub("", text)
    return not re.search(r"\d|%", rest) and set(re.findall(r"[A-Z]+", rest)) <= CLEAR_WORDS


# ---- 후보 읽기 ----

def read_jsonl(path):
    from sentences_llm import load
    return load(path)


LOANWORD = re.compile("업데이트|클라우드|스케줄|콘텐츠|와이파이|블루투스|이메일|메일|파일|다운로드|업로드|로그인|앱|링크|서버|데이터|소프트웨어|하드웨어|프로그램|프로젝트|피드백|미팅|온라인|오프라인|스마트폰|노트북|컴퓨터|"
                      "모니터|키보드|마우스|케이블|배터리|디자인|브라우저|웹|사이트|홈페이지|스트리밍|플레이리스트|카페|메뉴|디저트|스타일|패션|트레이닝|헬스|티켓|시스템|네트워크|인터넷|코드|테스트|버튼|폴더|백업|메시지|서비스")


def true_category(text, category):
    """주문한 갈래와 다르게 나온 문장의 갈래를 고친다. 숫자가 없는 「숫자」, 외래어가 없는 「영어」, 물음표가 없는 「질문」, 느낌이 없는 「감탄」은 대화로 센다."""
    if (category == "숫자" and not re.search(r"\d", text) or category == "영어" and not re.search(r"[A-Z]", text) and not LOANWORD.search(text)
            or category == "질문" and not text.endswith("?") or category == "감탄" and not re.search(r"[!…]$", text)):
        return "질문" if text.endswith("?") else "대화"
    return category


def cv_rows():
    raw = CV_SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CV_SHA256:
        raise SystemExit("Common Voice 원문이 적어 둔 sha256과 다르다")
    for line in raw.decode("utf-8").splitlines():
        if line.strip():
            text = tidy(line, "cv-ko")
            category = "질문" if text.endswith("?") else "감탄" if text.endswith("!") else "대화" if re.search(r"(요|죠|니다|네|지|어|아|야|자|게|군)[.…]$", text) else "이야기"
            yield {"text": text, "category": category, "source": "cv-ko", "template": None, "clear": True, "group": None}


def llm_rows():
    """모델 답의 문장. 시킨 줄 수를 크게 넘긴 뒷부분은 되풀이가 많아서 버린다. 보기 문장을 베낀 것도 버린다."""
    from sentences_llm import lines_of, shown_sentences
    shown = [grams(e) for e in shown_sentences() if len(key(e)) > 8]
    for path in sorted(RAW.glob("llm*.jsonl")) + sorted(RAW.glob("sounds*.jsonl")) + sorted(RAW.glob("focus*.jsonl")):
        for row in read_jsonl(path):
            for line in lines_of(row["reply"])[:16]:
                text = tidy(line, "qwen3.6")
                yield {"text": text, "category": true_category(text, row["category"]), "source": "qwen3.6", "template": None, "clear": True, "group": row["key"],
                       "copied": copied(grams(line), shown),
                       "sound": path.name.startswith("focus"), "long": path.name == "llm-long.jsonl"}


RARE_WORDS = re.compile("얘|걔|웬|웨|꿰|훼손|첫 통화|못 타|햇토마토|셋톱박스|핫케이크|핫팩|첫 페이지|컵케이크|의외로|의견|의자")


def template_rows(per=14):
    from sentences_templates import generate
    for row in generate(per):
        yield {**row, "text": tidy(row["text"], "template"), "source": "template", "group": None, "sound": bool(RARE_WORDS.search(row["text"]))}


def after_rules(rows, dropped, kept_exact=None):
    seen = set() if kept_exact is None else kept_exact
    for row in rows:
        if not row["text"]:
            continue
        reason = "주문서의 보기를 베꼈다" if row.get("copied") else reject(row["text"], row["source"])
        if not reason and key(row["text"]) in seen:
            reason = "같은 문장"
        if reason:
            dropped[row["source"]][reason] += 1
            continue
        seen.add(key(row["text"]))
        yield row


def candidates_to_score():
    """규칙을 통과한 Common Voice 문장과 모델 문장. 틀 문장은 점수를 매기지 않는다."""
    ignored = collections.defaultdict(collections.Counter)
    seen = set()
    return [r["text"] for r in after_rules(cv_rows(), ignored, seen)] + [r["text"] for r in after_rules(llm_rows(), ignored, seen)]


def read_scores():
    """글마다 두 점수(말, 뜻) 가운데 낮은 쪽."""
    return {row[0]: min(row[1:]) for r in read_jsonl(RAW / "scores.jsonl") for row in r["scores"]}


def good_short_rows(least=4.6):
    """긴 문장의 재료로 쓸 문장. 모델이 새로 쓴 것 가운데 점수가 높고 12-30음절인 것이다."""
    scores = read_scores()
    ignored = collections.defaultdict(collections.Counter)
    first = (r for r in llm_rows() if r["group"].startswith("w"))
    return [r for r in after_rules(first, ignored) if scores.get(r["text"], 0) >= least and 12 <= syllables(r["text"]) <= 30]


# ---- 발음 ----

class Speaker:
    """발음 모듈을 부른다. 같은 글은 한 번만 계산한다."""

    def __init__(self):
        from tiny_ko_tts.text import phonemize
        self.phonemize, self.cache = phonemize, {}

    def __call__(self, text):
        if text not in self.cache:
            try:
                p = self.phonemize(text)
                self.cache[text] = (p.spoken, p.pronounced, p.symbols, p.unknown)
            except Exception as error:  # 어떤 글에서 멈췄는지 세기 위해 잡는다
                self.cache[text] = ("", "", (), (f"{type(error).__name__}: {error}",))
        return self.cache[text]


# ---- 고르기 ----

def rank(row):
    """무작위이지만 언제나 같은 순서."""
    return sha(f"{SEED}:{row['text']}")


def drop_near(rows, threshold, dropped, base=(), reason=None, among=True):
    """앞에 온 문장을 남기고 비슷한 뒤 문장을 버린다. base와 비슷한 것도 버린다. among이 거짓이면 base하고만 견준다."""
    sets, held = [grams(r["spoken"]) for r in rows], [grams(r["spoken"]) for r in base]
    near, kept = Near(threshold, gram_frequency(held + sets)), []
    for g in held:
        near.add(g)
    for row, g in zip(rows, sets):
        if next(near.matches(g), None) is not None:
            dropped[row["source"]][reason or f"비슷한 문장({threshold} 이상)"] += 1
            continue
        if among:
            near.add(g)
        kept.append(row)
    return kept


def cap_edges(rows, dropped, max_head=MAX_HEAD, max_tail=MAX_TAIL, max_first=None, base=(), max_ending=None):
    """첫머리 열두 글자, 말끝 여덟 글자, 첫 어절이 한쪽으로 쏠리지 않게 한다. base는 이미 정한 문장이라 세기만 한다."""
    heads, tails, firsts, endings, kept = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter(), []
    max_first, max_ending = max_first or max(20, int(MAX_FIRST * len(rows))), max_ending or max(20, int(MAX_ENDING * len(rows)))
    for row in base:
        k = key(row["spoken"])
        heads[k[:HEAD]] += 1
        tails[k[-TAIL:]] += len(k) > TAIL
        firsts[row["text"].split()[0]] += 1
        endings[k[-4:]] += 1
    for row in rows:
        k = key(row["spoken"])
        head, tail, first = k[:HEAD], k[-TAIL:], row["text"].split()[0]
        long = len(k) > TAIL
        reason = ("첫머리 쏠림" if heads[head] >= max_head else "말끝 쏠림" if long and tails[tail] >= max_tail else "첫 어절 쏠림" if firsts[first] >= max_first else
                  "말끝 쏠림" if long and endings[k[-4:]] >= max_ending else None)
        if reason:
            dropped[row["source"]][reason] += 1
            continue
        heads[head] += 1
        tails[tail] += long
        firsts[first] += 1
        endings[k[-4:]] += 1
        kept.append(row)
    return kept


def choose(rows, total, dropped, base=()):
    """길이의 몫, 갈래와 출처의 상한을 지키며 base를 합쳐 total개까지 고른다. FIRST에 적은 것을 먼저 채운다."""
    quota = [round(total * share) for *_, share in BANDS]
    limit = {**{s: int(total * SHARE.get(s, 1)) for s in LICENSES}, **{c: int(total * share) for c, share in CATEGORY_SHARE.items()}}
    used, counts, chosen, taken = collections.Counter(band(r["syllables"]) for r in base), collections.Counter(), [], set()
    for row in base:
        counts.update((row["source"], row["category"]))
        counts["multi"] += multi(row["text"])
    limit["multi"] = int(total * MAX_MULTI)
    ordered = sorted(rows, key=lambda r: (r.get("score", 5) < GOOD_SCORE and r["source"] == "qwen3.6", rank(r)))
    for share, wanted in FIRST:
        have = sum(bool(wanted(r)) for r in [*base, *chosen])
        for row in ordered:
            if have >= share * total:
                break
            b = band(row["syllables"])
            if id(row) in taken or not wanted(row) or used[b] >= quota[b] or counts[row["source"]] >= limit[row["source"]] or counts[row["category"]] >= limit[row["category"]] or multi(row["text"]) and counts["multi"] >= limit["multi"]:
                continue
            used[b] += 1
            have += 1
            counts.update((row["source"], row["category"]))
            counts["multi"] += multi(row["text"])
            taken.add(id(row))
            chosen.append(row)
    for row in rows:
        if id(row) not in taken:
            dropped[row["source"]]["몫을 넘었다"] += 1
    return chosen


def split(rows, size=EVAL, seed=SEED):
    """평가와 검증을 뽑고, 그것과 비슷하거나 같은 틀에서 나온 문장을 학습에서 뺀다.

    평가 후보: 읽는 방법이 하나이고 자연스러움 점수가 4.6 이상인 문장, 말한 길이 5음절 이상, 둘레에 비슷한 문장이 없는 것.
    갈래마다 같은 수를 뽑고, 한 갈래 안에서는 출처를 섞고, 길이는 전체의 몫에 맞춘다.
    돌려주는 값은 (학습, 검증, 평가, 학습에서 뺀 이유별 수).
    """
    rng = random.Random(seed)
    sets = [grams(r["spoken"]) for r in rows]
    near = Near(LEAK, gram_frequency(sets))
    for g in sets:
        near.add(g)
    pool = collections.defaultdict(lambda: collections.defaultdict(list))
    for i, row in enumerate(rows):
        if row["clear"] and row["syllables"] >= 5 and row["category"] != "이야기":
            pool[row["category"]][row["source"]].append(i)
    for by_source in pool.values():
        for indexes in by_source.values():
            indexes.sort(key=lambda i: rank(rows[i]))
    taken, templates, groups, picked = set(), set(), set(), {"test": [], "validation": []}
    weight = {"qwen3.6": 2, "template": 1, "cv-ko": 1}  # 한 갈래 안에서 출처를 뽑는 비율
    categories = [c for c in CATEGORIES if pool.get(c)]

    def usable(i):
        row = rows[i]
        if i in taken or row["template"] in templates or row["group"] and row["group"] in groups:
            return False
        return bool(row["template"]) or sum(1 for _ in zip(near.matches(sets[i]), range(2))) == 1  # 자기 자신뿐이어야 한다

    for name in ("test", "validation"):
        turn, order = 0, categories[:]
        while len(picked[name]) < size and order:
            category = order[turn % len(order)]
            count = collections.Counter(rows[i]["source"] for i in picked[name] if rows[i]["category"] == category)
            lengths = collections.Counter(band(rows[i]["syllables"]) for i in picked[name])
            found = None
            for source in sorted(pool[category], key=lambda s: (count[s] / weight[s], s)):
                # 지금까지 모자란 길이부터 본다. 길이가 같으면 정해진 무작위 순서다.
                waiting = sorted(pool[category][source], key=lambda i: lengths[band(rows[i]["syllables"])] / BANDS[band(rows[i]["syllables"])][2])
                found = next((i for i in waiting if usable(i)), None)
                if found is not None:
                    break
            if found is None:
                order.remove(category)
                continue
            taken.add(found)
            templates.update({rows[found]["template"]} - {None})
            groups.update({rows[found]["group"]} - {None})
            picked[name].append(found)
            turn += 1
    held = [i for name in picked for i in picked[name]]
    check = Near(LEAK, gram_frequency(sets))
    for i in held:
        check.add(sets[i])
    held_keys = {key(rows[i]["spoken"]) for i in held} | {key(rows[i]["text"]) for i in held}
    train, removed = [], collections.Counter()
    for i, row in enumerate(rows):
        if i in taken:
            continue
        if row["template"] and row["template"] in templates:
            removed["평가나 검증과 같은 틀"] += 1
        elif key(row["spoken"]) in held_keys or key(row["text"]) in held_keys or next(check.matches(sets[i]), None) is not None:
            removed["평가나 검증과 비슷하다"] += 1
        else:
            train.append(row)
    rng.shuffle(train)
    return train, [rows[i] for i in picked["validation"]], [rows[i] for i in picked["test"]], removed


def mark_pilot(train, size=PILOT, least=30):
    """갈래와 길이의 비율을 지키며 고른 뒤, 자모마다 least번이 될 때까지 드문 소리가 든 문장으로 바꾼다."""
    size = min(size, len(train))
    ordered = sorted(train, key=lambda r: sha("pilot:" + r["text"]))
    cells = collections.defaultdict(list)
    for row in ordered:
        cells[row["category"], band(row["syllables"])].append(row)
    chosen = []
    shares = {c: len(v) * size / len(train) for c, v in cells.items()}
    counts = {c: int(s) for c, s in shares.items()}
    for c in sorted(shares, key=lambda c: (counts[c] - shares[c], str(c)))[:size - sum(counts.values())]:
        counts[c] += 1
    for c, rows in cells.items():
        chosen += rows[:counts[c]]
    picked = {id(r) for r in chosen}
    total = collections.Counter(s for r in chosen for s in r["phones"])
    every = collections.Counter(s for r in train for s in r["phones"])
    for phone in sorted(every, key=lambda p: every[p]):
        for row in ordered:
            if total[phone] >= min(least, every[phone]):
                break
            if id(row) in picked or phone not in row["phones"]:
                continue
            # 같은 칸에서, 빼도 모자라는 소리가 생기지 않는 문장과 맞바꾼다.
            cell = row["category"], band(row["syllables"])
            for old in chosen:
                if (old["category"], band(old["syllables"])) != cell or phone in old["phones"]:
                    continue
                if all(total[p] - n >= min(least, every[p]) for p, n in collections.Counter(old["phones"]).items()):
                    chosen.remove(old)
                    chosen.append(row)
                    picked.discard(id(old))
                    picked.add(id(row))
                    total.subtract(old["phones"])
                    total.update(row["phones"])
                    break
    return {id(r) for r in chosen}


# ---- 쓰기 ----

def output(row, pilot=False):
    return {"id": make_id(row["source"], row["text"]), "text": row["text"], "spoken": row["spoken"], "category": row["category"], "source": row["source"],
            "license": LICENSES[row["source"]], "template": row["template"], "syllables": row["syllables"], "pilot": pilot}


def describe(rows):
    n = max(1, len(rows))
    count = lambda f: dict(sorted(collections.Counter(map(f, rows)).items(), key=lambda kv: str(kv[0])))
    return {"문장": len(rows), "갈래": count(lambda r: r["category"]), "출처": count(lambda r: r["source"]),
            "길이": {f"{BANDS[b][0]}-{BANDS[b][1]}": c for b, c in count(lambda r: band(r["syllables"])).items()},
            "음절": sum(r["syllables"] for r in rows), "예상 시간(초당 5.5음절)": round(sum(r["syllables"] for r in rows) / 5.5 / 3600, 1),
            "두 문장 이상": sum(multi(r["text"]) for r in rows), "쉼표 있음": round(sum("," in r["text"] for r in rows) / n, 3),
            "끝 구두점": count(lambda r: r["text"][-1]), "숫자 든 글": sum(bool(re.search(r"\d", r["text"])) for r in rows), "로마자 든 글": sum(bool(re.search(r"[A-Z]", r["text"])) for r in rows)}


def leaks(train, held):
    """학습과 평가/검증 사이에 같거나 비슷한 문장, 같은 틀이 몇 개인지 센다. 0이어야 한다."""
    sets = [grams(r["spoken"]) for r in held]
    near = Near(LEAK, gram_frequency(sets))
    for g in sets:
        near.add(g)
    keys = {key(r["spoken"]) for r in held}
    templates = {r["template"] for r in held} - {None}
    return {"같은 글": sum(key(r["spoken"]) in keys for r in train), "비슷한 글": sum(next(near.matches(grams(r["spoken"])), None) is not None for r in train),
            "같은 틀": sum(r["template"] in templates for r in train)}


def candidates(dropped, read, strange):
    """모든 출처에서 읽어 모양, 내용, 점수, 발음, 길이까지 통과한 문장."""
    def counted(rows):
        for row in rows:
            read[row["source"]] += 1
            yield row

    seen, scores, speak = set(), read_scores(), Speaker()
    denied = set((RAW / "deny.txt").read_text(encoding="utf-8").splitlines()) if (RAW / "deny.txt").exists() else set()
    out = []
    for source in (cv_rows, llm_rows, template_rows):
        for row in after_rules(counted(source()), dropped, seen):
            tally, least = dropped[row["source"]], SOUND_SCORE if row.get("sound") and row["source"] == "qwen3.6" else LEAST_SCORE.get(row["source"], 0)
            score = scores.get(row["text"]) if least else 5.0
            if row["text"] in denied:
                tally["읽어 보고 버렸다"] += 1
                continue
            if score is None or score < least:
                tally["점수가 없다" if score is None else f"자연스러움 점수 {least} 미만"] += 1
                continue
            spoken, _, symbols, unknown = speak(row["text"])
            n = syllables(spoken)
            if unknown:
                tally["모르는 글자"] += 1
                strange.append({"text": row["text"], "unknown": sorted(set(unknown))})
            elif band(n) is None:
                tally["길이(3음절 미만, 85음절 초과)"] += 1
            else:
                phones = tuple(s for s in symbols if len(s) == 1 and "\u1100" <= s <= "\u11ff")
                out.append({**row, "clear": row["clear"] and reads_one_way(row["text"]) and (score >= GOOD_SCORE or row["source"] == "cv-ko") and (row["category"] != "영어" or bool(re.search("[A-Z]", row["text"]))), "score": score, "spoken": spoken, "syllables": n, "phones": phones})
    return sorted(out, key=lambda r: (not r.get("sound"), r["score"] < GOOD_SCORE and r["source"] == "qwen3.6", rank(r)))


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="data/sentences")
    parser.add_argument("--extend", action="store_true", help="평가, 검증, 파일럿은 두고 학습 문장만 덧붙인다")
    parser.add_argument("--total", type=int, default=17500, help="--extend 뒤의 학습 문장 수의 상한")
    a = parser.parse_args()
    out = ROOT / a.out
    paths = {name: out / f"{name}.jsonl" for name in ("train", "validation", "test")}
    if not a.extend and any(p.exists() for p in paths.values()):
        raise SystemExit(f"{a.out}에 문장이 이미 있다. 평가 문장은 고정했으므로 덮어쓰지 않는다. 학습 문장을 늘리려면 --extend를 쓴다.")

    dropped, read, strange = {source: collections.Counter() for source in LICENSES}, collections.Counter(), []
    if a.extend:
        old = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        for name, path in paths.items():
            if hashlib.sha256(path.read_bytes()).hexdigest() != old["파일"][name]["sha256"]:
                raise SystemExit(f"{path.name}이 summary.json에 적힌 것과 다르다")
        train, validation, test = (read_rows(paths[name]) for name in ("train", "validation", "test"))
        held = validation + test
        ids, templates, keys = {r["id"] for r in train + held}, {r["template"] for r in held} - {None}, {key(r[f]) for r in held for f in ("text", "spoken")}
        rows = []
        for row in candidates(dropped, read, strange):
            reason = ("이미 있는 문장" if make_id(row["source"], row["text"]) in ids else "평가나 검증과 같은 틀" if row["template"] in templates else
                      "평가나 검증과 비슷하다" if key(row["text"]) in keys or key(row["spoken"]) in keys else None)
            if reason:
                dropped[row["source"]][reason] += 1
            else:
                rows.append(row)
        rows = drop_near(rows, LEAK, dropped, held, "평가나 검증과 비슷하다", among=False)
        rows = cap_edges(drop_near(rows, DUPLICATE, dropped, train), dropped, max_first=int(MAX_FIRST * a.total), base=train, max_ending=int(MAX_ENDING * a.total))
        pool, removed = len(rows), collections.Counter()
        added = choose(rows, a.total, dropped, train)
        random.Random(SEED).shuffle(added)
        bodies = {"train": paths["train"].read_text(encoding="utf-8") + "".join(json.dumps(output(r), ensure_ascii=False) + "\n" for r in added)}
        train = train + [output(r) for r in added]
    else:
        rows = cap_edges(drop_near(candidates(dropped, read, strange), DUPLICATE, dropped), dropped)
        pool = len(rows)
        train, validation, test, removed = split(choose(rows, POOL, dropped))
        pilot = mark_pilot(train)
        train, validation, test = [output(r, True) for r in train if id(r) in pilot], [output(r) for r in validation], [output(r) for r in test]
        bodies = {name: "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in part) for name, part in (("train", train), ("validation", validation), ("test", test))}

    ids = [r["id"] for r in train + validation + test]
    assert len(ids) == len(set(ids)), "id가 겹친다"
    out.mkdir(parents=True, exist_ok=True)
    for name, body in bodies.items():
        paths[name].write_text(body, encoding="utf-8")
    summary = {"읽은 후보": dict(read), "버린 수": {s: dict(c.most_common()) for s, c in dropped.items()}, "고르기 전에 남은 문장": pool, "학습에서 뺀 수": dict(removed),
               "파일": {name: {"sha256": hashlib.sha256(paths[name].read_bytes()).hexdigest(), **describe(part)} for name, part in (("train", train), ("validation", validation), ("test", test))},
               "파일럿": describe([r for r in train if r["pilot"]]), "학습과 평가, 검증 사이": leaks(train, validation + test), "평가와 검증 사이": leaks(validation, test),
               "학습의 출처 비율": {s: round(sum(r["source"] == s for r in train) / len(train), 3) for s in LICENSES},
               "입력": {"cv-ko": {"commit": CV_COMMIT, "sha256": CV_SHA256}, **{p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(RAW.glob("*.jsonl"))}}}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if strange:
        (out / "unknown.json").write_text(json.dumps(strange, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
