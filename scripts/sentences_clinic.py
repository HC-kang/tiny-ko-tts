"""병원과 약국에서 쓰는 말, 상담 전화, 숫자와 시간이 든 문장을 만들어 학습 문장 뒤에 덧붙인다.

    .venv/bin/python scripts/gpu.py --name clinic-write -- .venv/bin/python scripts/sentences_clinic.py write
    .venv/bin/python scripts/gpu.py --name clinic-score -- .venv/bin/python scripts/sentences_clinic.py score
    .venv/bin/python scripts/sentences_clinic.py build --dry    # 세어 보기만 한다
    .venv/bin/python scripts/sentences_clinic.py build          # 평가와 검증을 고정하고 train.jsonl 뒤에 덧붙인다

처음 만든 학습 문장에는 병 이름과 처방 이야기가 거의 없었다. sentences_llm.py의 주문서가 병 진단 이야기를 막았고,
sentences_build.py가 「처방」, 「투약」이 든 문장을 버렸기 때문이다. 여기서는 낱말 목록을 주고 그 낱말이 든 문장을 받는다.
문장은 로컬 Qwen3.6이 쓰고, 숫자가 많은 문장은 직접 만든 틀(CLINIC_TEMPLATES)로 만든다. 거르는 규칙과 겹침 검사는 sentences_build.py와 같다.
평가 문장(test-clinic.jsonl)과 검증 문장(validation-clinic.jsonl)은 한 번 만들면 바꾸지 않는다. 먼저 만든 평가 160문장은 건드리지 않는다.
"""
import argparse, collections, hashlib, json, random, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import sentences_build as build
import sentences_llm as llm
import sentences_templates as templates

RAW, OUT, VERSION, SEED = ROOT / "data/raw", ROOT / "data/sentences", 1, 20261227
WRITTEN, SCORED = RAW / "clinic.jsonl", RAW / "clinic-scores.jsonl"
LEAST = 4.3          # 말과 뜻 점수의 최솟값. 전문 용어가 든 문장은 점수가 조금 낮게 나온다
TOTAL, HELD_TEST, HELD_VALIDATION = 3000, 120, 60
HELD_TEMPLATES = {"test-clinic": 16, "validation-clinic": 8}  # 여기 든 틀은 학습에 쓰지 못하므로 적게 둔다
TEMPLATE_DUPLICATE, PER_TEMPLATE = 0.85, 10                   # 틀 문장은 숫자만 달라도 쓸모가 있어 겹침을 느슨하게 본다

# 자리 | 어울리는 갈래 | 낱말. 낱말은 사전에 있는 일반 용어만 적는다. 상표와 실제 기관은 적지 않는다.
TERMS = """
진료 접수와 예약 전화 | 상담 안내 질문 | 초진, 재진, 예약 변경, 예약 취소, 접수 창구, 번호표, 진료 의뢰서, 진료 시간, 점심시간, 휴진, 대기 시간, 문진표, 신분증, 건강 보험증, 보호자, 당일 접수, 야간 진료, 주말 진료, 예약 확인 문자, 담당 의사, 주치의, 전문의, 진료과, 원무과, 접수 번호
진료과 안내 | 상담 안내 질문 | 내과, 외과, 소화기내과, 순환기내과, 호흡기내과, 내분비내과, 신장내과, 류마티스내과, 감염내과, 혈액종양내과, 신경과, 신경외과, 정형외과, 성형외과, 흉부외과, 산부인과, 소아청소년과, 안과, 이비인후과, 피부과, 비뇨의학과, 재활의학과, 영상의학과, 진단검사의학과, 마취통증의학과, 응급의학과, 가정의학과, 정신건강의학과, 치과, 치과교정과, 한방내과
검사 전 주의 사항 | 상담 안내 질문 | 혈액 검사, 소변 검사, 대변 검사, 조직 검사, 심전도 검사, 심장 초음파, 복부 초음파, 갑상선 초음파, 유방 촬영, 골밀도 검사, 위내시경, 대장 내시경, 수면 내시경, 폐 기능 검사, 청력 검사, 시력 검사, 알레르기 검사, 운동 부하 검사, 근전도 검사, 엑스레이, 엠알아이, 씨티 촬영, 조영제, 장 정결제, 금식, 채혈, 공복, 검사 동의서, 수면 마취, 틀니
검사 결과 설명 | 상담 설명 질문 | 혈압, 공복 혈당, 식후 혈당, 당화혈색소, 콜레스테롤, 중성 지방, 간 수치, 염증 수치, 백혈구, 적혈구, 혈소판, 헤모글로빈, 체질량 지수, 골밀도, 산소 포화도, 맥박, 사구체 여과율, 단백뇨, 요산, 갑상선 호르몬, 정상 범위, 재검사, 추적 관찰, 양성, 음성, 용종, 결절, 조직 검사 결과, 소견서
약 먹는 법과 약국 | 상담 안내 설명 질문 대화 | 처방전, 식전, 식후, 취침 전, 공복, 복용, 복용량, 부작용, 졸음, 진통제, 소염제, 해열제, 항생제, 소화제, 제산제, 지사제, 변비약, 감기약, 혈압약, 당뇨약, 두통약, 수면제, 안정제, 이뇨제, 항응고제, 항히스타민제, 스테로이드, 철분제, 유산균, 연고, 안약, 점안액, 알약, 물약, 가루약, 시럽, 캡슐, 좌약, 파스, 흡입기, 인슐린 주사, 냉장 보관, 유통 기한, 약사, 조제
증상 묻고 답하기 | 상담 질문 대화 | 발열, 오한, 기침, 가래, 콧물, 재채기, 인후통, 두통, 편두통, 어지럼증, 구토, 메스꺼움, 속 쓰림, 소화 불량, 복통, 설사, 변비, 가슴 통증, 호흡 곤란, 두근거림, 부종, 저림, 마비, 경련, 발진, 두드러기, 가려움증, 출혈, 멍, 이명, 코막힘, 코피, 불면증, 식욕 부진, 체중 감소, 피로감, 근육통, 관절통, 요통, 치통, 생리통, 통증, 붓기, 물집, 목이 붓다, 열이 나다
흔한 병 이해하기 | 설명 상담 질문 대화 | 고혈압, 저혈압, 당뇨병, 고지혈증, 빈혈, 독감, 폐렴, 기관지염, 천식, 비염, 축농증, 중이염, 편도염, 결핵, 위염, 장염, 식도염, 역류성 식도염, 위궤양, 간염, 담석증, 요로 결석, 방광염, 맹장염, 과민성 대장 증후군, 관절염, 류마티스 관절염, 골다공증, 골절, 디스크, 척추 측만증, 오십견, 족저근막염, 통풍, 아토피 피부염, 습진, 무좀, 대상포진, 수두, 수족구병, 결막염, 백내장, 녹내장, 안구 건조증, 갑상선 기능 저하증, 갑상선 기능 항진증, 심근경색, 협심증, 부정맥, 심부전, 뇌졸중, 뇌출혈, 뇌경색, 치매, 파킨슨병, 우울증, 공황 장애, 수면 무호흡증, 이석증, 충치, 치주염, 알레르기 비염, 열사병, 식중독, 화상
수술과 입원과 퇴원 | 상담 안내 질문 | 입원 수속, 퇴원 수속, 병실, 다인실, 일인실, 중환자실, 수술실, 회복실, 병동, 간호사실, 면회 시간, 간병인, 수술 동의서, 전신 마취, 국소 마취, 수혈, 링거, 수액, 식염수, 소독, 붕대, 거즈, 깁스, 보조기, 목발, 휠체어, 실밥, 봉합 부위, 합병증, 회진, 환자식, 낙상, 퇴원 후 외래, 물리 치료, 재활 치료, 도수 치료, 투석, 항암 치료, 방사선 치료
진료비와 서류와 보험 | 상담 안내 질문 | 진료비, 본인 부담금, 비급여, 급여 항목, 건강 보험, 의료 급여, 실손 보험, 보험금 청구, 진단서, 소견서, 입퇴원 확인서, 진료비 영수증, 세부 내역서, 의무 기록 사본, 처방전 재발급, 산정 특례, 수납 창구, 무인 수납기, 카드 결제, 분할 납부, 환불, 위임장, 가족 관계 증명서
예방 접종과 건강 검진 | 상담 안내 설명 질문 | 예방 접종, 독감 백신, 폐렴구균 백신, 대상포진 백신, 파상풍 주사, 간염 예방 접종, 추가 접종, 접종 간격, 이상 반응, 건강 검진, 종합 검진, 국가 검진, 암 검진, 공단 검진, 검진 결과표, 채용 검진, 영유아 검진, 구강 검진, 면역력, 항체
응급 상황 | 안내 상담 설명 | 응급실, 구급차, 심폐 소생술, 자동 심장 충격기, 의식, 호흡, 출혈, 지혈, 골절, 화상, 기도, 구토, 경련, 저혈당 쇼크, 알레르기 반응, 응급 처치, 해열, 탈수, 보호자 연락처
몸과 생활 습관 | 설명 대화 상담 | 심장, 폐, 간, 위, 신장, 콩팥, 방광, 췌장, 쓸개, 십이지장, 소장, 대장, 갑상선, 전립선, 자궁, 척추, 골반, 무릎 연골, 인대, 힘줄, 근육, 혈관, 동맥, 정맥, 림프절, 잇몸, 사랑니, 발목, 손목, 어깨, 규칙적인 운동, 저염식, 금연, 금주, 수분 섭취, 체중 관리, 스트레칭, 수면 습관, 식이 섬유, 임신부, 수유
치과와 눈과 귀 | 상담 안내 질문 | 스케일링, 신경 치료, 임플란트, 교정 치료, 충치 치료, 사랑니 발치, 잇몸 치료, 보철, 틀니, 시력 교정, 안압, 동공, 렌즈, 난시, 근시, 노안, 백내장 수술, 보청기, 청력, 귀지, 편도, 코골이
전화 상담 연결 | 상담 안내 질문 | 상담원 연결, 통화량, 통화 녹음, 본인 확인, 생년월일, 연락처, 성함, 상담 가능 시간, 다시 전화, 문자 안내, 담당 부서, 우물 정자, 별표, 대기 순서, 예약 번호, 회신, 접수 완료, 처리 결과, 불편 사항, 주차 안내, 찾아오시는 길, 셔틀버스
""".strip().split("\n")

# 숫자를 넣어 쓰는 자리. 단위까지 적어 준다.
NUMBERS = """
진료 예약 날짜와 시각을 확인하는 전화 | 상담 | 「12월 28일 오전 10시 15분」, 「오후 2시 30분」, 「다음 주 화요일 3시」
진료 시간과 점심시간 안내 | 안내 | 「오전 9시부터 오후 6시까지」, 「12시 30분부터 1시 30분까지」
약 먹는 횟수와 간격 설명 | 안내 | 「1일 3회」, 「식후 30분」, 「한 번에 2알」, 「6시간 간격」, 「5일치」, 「하루 2번」
검사 전 금식 시간 안내 | 안내 | 「8시간 전부터」, 「전날 밤 10시 이후」, 「물은 200ml까지」
검사 수치 설명 | 상담 | 「혈압은 130에 85」, 「공복 혈당 110」, 「체온 37.8도」, 「정상 범위는 5.7% 아래」
대기 순번과 대기 시간 안내 | 안내 | 「27번 고객님」, 「3번 진료실」, 「대기 인원 5명」, 「약 25분」
진료비와 보험 금액 안내 | 상담 | 「15,400원」, 「본인 부담금 30%」, 「영수증 2장」
입원과 퇴원 일정 안내 | 상담 | 「3박 4일」, 「7층 702호」, 「퇴원 후 2주」, 「면회는 하루 2회」
예방 접종 간격과 나이 안내 | 안내 | 「만 65세 이상」, 「생후 6개월」, 「2차 접종은 4주 뒤」, 「1년에 1번」
체온과 증상이 이어진 기간을 묻고 답하는 전화 | 상담 | 「38.5도」, 「사흘째」, 「2시간 전부터」, 「3일 넘게」
응급 상황에서 시간을 재며 알려 주는 말 | 안내 | 「1분에 100번」, 「30번 누르고」, 「10분 이상」, 「119에」
예약 시간에 늦는다는 전화 | 상담 | 「15분쯤」, 「20분 늦게」, 「11시까지」
상담 전화 연결 안내 | 안내 | 「1번을 누르세요」, 「평일 9시부터 6시까지」, 「대기 고객 4명」, 「3분 안에」
물리 치료와 재활 운동 횟수 설명 | 안내 | 「10초씩 5번」, 「하루 3회」, 「주 2회」, 「6주 동안」
배송과 결제와 환불 상담 | 상담 | 「3일 안에」, 「48,000원」, 「영업일 기준 5일」, 「오후 4시 전」
기차와 버스와 모임 시각을 맞추는 대화 | 대화 | 「7시 40분」, 「35분쯤」, 「8시 50분까지」, 「2시간 반」
""".strip().split("\n")

SYSTEM = "너는 병원과 고객 센터의 안내 방송, 전화 상담 대본을 오래 써 온 한국인 작가다. 소리 내어 읽었을 때 진짜 사람이 하는 말처럼 들리는 문장만 쓴다. 다른 말 없이 대본만 출력한다."
OLD_RULE = "- 실제 회사, 상표, 사람 이름과 정치, 종교, 병 진단, 투자, 폭력, 성, 술, 담배 이야기는 쓰지 않는다."
NEW_RULE = "- 의학 사실에 어긋나는 말, 병이 확실하다고 단정하거나 겁을 주는 말은 쓰지 않는다. 실제 병원, 회사, 약 상표, 사람 이름은 쓰지 않는다."
SHOWN = ["접수하신 다음에 이 층 채혈실로 올라가시면 됩니다.", "약을 드시고 속이 불편하시면 바로 말씀해 주세요.", "어제저녁부터 열이 나고 목이 많이 부었어요.", "검사 결과는 사흘 뒤에 문자로 알려 드리겠습니다."]
CALLERS = ["간호사가 환자에게 차분하게", "접수창구 직원이", "상담원이 전화로 친절하게", "환자가 상담원에게", "약사가 손님에게", "의사가 환자에게 알기 쉽게", "보호자가 간호사에게", "녹음된 전화 안내"]


def term_groups():
    for line in TERMS:
        scene, kinds, words = (part.strip() for part in line.split("|"))
        yield scene, kinds.split(), [w.strip() for w in words.split(",")]


def missing_orders(rounds=4, per=4, least=4):
    """data/clinic-draft를 만들어 본 뒤, 네 번도 나오지 않은 낱말만 다시 주문한다."""
    count = collections.Counter(t for r in build.read_rows(ROOT / "data/clinic-draft/train.jsonl") for t in terms_in(r["text"]))
    made = []
    for scene, kinds, words in term_groups():
        words = [w for w in words if count[w] < least]
        for turn in range(rounds if words else 0):
            rng = random.Random(f"{SEED}:missing:{turn}:{scene}")
            rng.shuffle(words)
            for at in range(0, len(words), per):
                chosen, category = words[at:at + per], rng.choice([k for k in kinds if k != "질문"])
                text = (f"자리는 「{scene}」이다. 아래 낱말마다 그 낱말이 그대로 들어간 문장을 세 개씩 써라. 낱말: {', '.join(chosen)}\n"
                        "낱말의 뜻을 사전처럼 풀이하지 말고, 그 자리에서 실제로 할 말을 쓴다. 한 문장에 낱말은 하나나 둘만 쓴다.")
                made.append(finish_order(rng, f"m{VERSION}-{turn}-{llm.digest(scene + ' '.join(chosen))[:8]}", category, rng.choice(CALLERS[:6]), text, chosen, *rng.choice([(11, 25), (20, 40), (26, 45)]), False, max(6, len(chosen) * 3)))
    return made


def finish_order(rng, key, category, speaker, scene, topics, low, high, multi, n):
    order = llm.write_order(rng, key, category, speaker, scene, topics, low, high, multi, n, llm.SHAPES.get(category, "").format(kind=llm.QUESTIONS[2]))
    assert OLD_RULE in order["prompt"]
    order["prompt"] = order["prompt"].replace(OLD_RULE, NEW_RULE)
    shown = "\n".join(rng.sample(SHOWN, 2))
    order["prompt"] = re.sub(r"(말투와 길이의 보기\(베끼지 않는다\)\n)", lambda m: m[1] + shown + "\n", order["prompt"])
    return order


def orders(rounds=3, per=4):
    """낱말 목록을 여러 바퀴 돌며 네 개씩 묶는다. 바퀴마다 섞는 순서, 갈래, 말하는 사람, 길이가 다르다."""
    made = []
    for turn in range(rounds):
        for scene, kinds, words in term_groups():
            rng = random.Random(f"{SEED}:{turn}:{scene}")
            rng.shuffle(words)
            words = words + words[:-len(words) % per]
            for at in range(0, len(words), per):
                chosen, category = words[at:at + per], rng.choice(kinds)
                speaker = rng.choice(CALLERS) if category in ("상담", "안내", "설명") and rng.random() < 0.7 else rng.choice(llm.SPEAKERS[category])
                low, high = rng.choice([(11, 25), (20, 40), (26, 45), (46, 75)] if category != "질문" else [(11, 25), (20, 40)])
                multi = low >= 26 and category != "질문" and rng.random() < 0.3
                text = (f"자리는 「{scene}」이다. 아래 낱말마다 그 낱말이 그대로 들어간 문장을 세 개씩 써라. 낱말: {', '.join(chosen)}\n말투는 「{speaker}」이다. "
                        "낱말의 뜻을 사전처럼 풀이하지 말고, 그 자리에서 실제로 할 말을 쓴다. 한 문장에 낱말은 하나나 둘만 쓴다.")
                key = f"c{VERSION}-{turn}-{llm.digest(scene + ' '.join(chosen))[:8]}"
                made.append(finish_order(rng, key, category, speaker, text, chosen, low, high, multi, per * 3))
        for line in NUMBERS:
            scene, category, samples = (part.strip() for part in line.split("|"))
            for part in range(3):
                rng = random.Random(f"{SEED}:n:{turn}:{part}:{scene}")
                low, high = [(11, 25), (20, 40), (26, 45)][part]
                speaker = rng.choice(CALLERS if category != "대화" else llm.SPEAKERS["대화"])
                text = f"「{scene}」 대본을 써라. 말투는 「{speaker}」이다. 문장마다 {samples} 같은 수를 넣되, 보기의 수를 그대로 쓰지 말고 실제로 있을 만한 다른 수로 바꾼다."
                order = finish_order(rng, f"n{VERSION}-{turn}-{part}-{llm.digest(scene)[:8]}", "숫자", speaker, text, [scene], low, high, False, 12)
                made.append({**order, "category": category})
    return made


# ── 거르기 ───────────────────────────────────────────────

# 병원 이야기에서는 써야 하는 말을 막는 목록에서 뺀다.
_ALLOW = ["처방|투약|복용량|항암|암에 걸", "담배|", "(?<![가-힣])술[이을에만도은과 ]|", "유방|", "의원[이은을과]|", "엉덩이|", "피를 흘|"]
_harm = build.HARM.pattern
for part in _ALLOW:
    assert part in _harm, part
    _harm = _harm.replace("|" + part if not part.endswith("|") else part, "")
HARM = re.compile(_harm)
BRAND = re.compile(build.BRAND.pattern + r"|타이레놀|게보린|판콜|판피린|활명수|부루펜|훼스탈|베아제|후시딘|마데카솔|비아그라|보톡스|서울아산|세브란스|삼성서울|인사돌|이가탄|박카스")
ALARM = re.compile(r"(사망|죽[을는었음]|시한부|가망|말기 암|확실히 암|무조건 낫|완치를 보장|100% 낫)")
UNITS = r"(?<=\d)(?:mg/dL|g/dL|mmHg|km|kg|cm|mm|ml|mL|mg|cc|m|g)(?![a-zA-Z])"


def reject(text, source):
    """sentences_build.reject와 같다. 의료 낱말, 단위, 빗금과 물결표만 더 받아들인다."""
    if HARM.search(text) or ALARM.search(text):
        return "내용(욕설, 혐오, 성, 정치, 종교, 투자, 겁주는 말)"
    if BRAND.search(text):
        return "실존 이름"
    plain = re.sub(UNITS, "", text)
    if source == "template":
        plain = plain.replace("/", " ").replace("~", " ")
    held = build.HARM, build.BRAND
    build.HARM = build.BRAND = re.compile(r"(?!)")
    try:
        return build.reject(plain, source)
    finally:
        build.HARM, build.BRAND = held


CLINIC_TEMPLATES = """
안내|{과} 진료는 [평일|주중] 오전 {8~10}시부터 오후 {4~7}시까지입니다.
안내|점심시간은 오후 [12시 30분부터 1시 30분|1시부터 2시]까지이며, 그동안 {과} 접수는 받지 않습니다.
안내|{접수순번} 환자분, {진료실번} 진료실로 들어오세요.
안내|{과} 대기 인원은 {작은명}이고, 예상 대기 시간은 {분}입니다.
상담|{날짜} {시각}에 {과} 예약되셨습니다.
상담|예약하신 시간은 {날짜} {시각}이고, {5~30/5}분 전까지 오시면 됩니다.
상담|{과}는 {날짜}이 가장 빠른데, {시각} 괜찮으세요?
상담|{요일} {시각} 예약을 {날짜} {시각:으로} 바꿔 드렸습니다.
안내|{약:은} 1일 {2~3}회, 식후 30분에 {1~3}정씩 복용하세요.
안내|{약:을} 한 번에 {1~3}알씩, 하루 {2~4}번 드시면 됩니다.
안내|{약:은} {4~12/2}시간 간격으로 드시고, 하루 {4~8}알을 넘기지 마세요.
안내|항생제는 증상이 나아져도 {일치}를 끝까지 다 드세요.
상담|{약} {일치}를 처방해 드렸습니다.
상담|{약:은} {용량}짜리 {1~2}정을 취침 전에 드시면 됩니다.
상담|시럽은 {3~15}ml씩 하루 {2~4}번 먹이시고, 남은 약은 냉장고에 넣어 두세요.
안내|안약은 양쪽 눈에 {1~2}방울씩, 하루 {3~6}번 넣어 주세요.
안내|연고는 하루 {2~3}번, 상처를 씻은 뒤에 얇게 발라 주세요.
상담|혈압이 {수축}/{이완}mmHg로 나왔습니다. {5~10}분 쉬었다가 다시 재 보겠습니다.
상담|오늘 혈압은 {수축}에 {이완}이고, 맥박은 {맥박}회입니다.
상담|공복 혈당은 {혈당}mg/dL이고, 당화혈색소는 {당화}%입니다.
설명|공복 혈당은 100mg/dL 미만, 당화혈색소는 5.7% 미만이면 정상으로 봅니다.
상담|총 콜레스테롤이 {콜}mg/dL로 나왔습니다. {3~6}개월 뒤에 다시 검사해 보시죠.
상담|체온이 {열}도까지 올라서 해열제를 드렸습니다.
질문|열이 {열}도까지 오른 지 며칠이나 되셨어요?
질문|{증상:이} 시작된 지 {2~10}일쯤 되셨나요, 아니면 {2~4}주가 넘으셨나요?
상담|[기침이|가래가|호흡 곤란이] {2~7}일 넘게 이어지면 [호흡기내과|가정의학과]에서 진료를 받아 보시는 게 좋겠습니다.
상담|[허리 통증이|목 통증이|무릎 통증이|손발 저림이] {2~4}주 넘게 이어지면 [정형외과|신경외과|재활의학과|마취통증의학과]에 와 보세요.
안내|[발진이|두드러기가|가려움증이] {2~7}일 넘게 가라앉지 않으면 피부과 진료를 받으세요.
상담|[복통이|설사가|속 쓰림이|변비가] {2~10}일째 계속되면 소화기내과로 예약해 드릴게요.
안내|{금식검사} 전 {6~12/2}시간 동안은 물도 드시지 마세요.
안내|{검사:은} {분} 정도 걸리고, 결과는 {2~10}일 뒤에 나옵니다.
안내|{금식검사} 전날 저녁은 {6~8}시까지 가볍게 드시고, 밤 {9~11}시부터는 금식하세요.
상담|{검사} 비용은 {진료비}이고, 보험이 되면 {20~60/10}%만 내시면 됩니다.
상담|오늘 진료비는 {진료비}이고, 약값은 따로 {진료비}입니다.
상담|본인 부담금 {진료비} 결제되었습니다. 영수증은 {1~3}장 드릴까요?
안내|{서류2:은} 1층 {1~9}번 창구에서 한 통에 {서류값}에 떼실 수 있습니다.
안내|입원실은 {3~12}층이고, 면회는 하루 {1~2}회, {10~30/10}분씩 하실 수 있습니다.
상담|{2~6}인실은 하루 {병실값}이고, 1인실은 하루 {큰병실값}입니다.
상담|수술은 {1~5}시간 정도 걸리고, {2~9}박 {3~10}일쯤 입원하셔야 합니다.
상담|실밥은 수술하고 {7~14}일 뒤에 풀고, 샤워는 {2~4}일 지나서 하세요.
안내|퇴원하신 뒤 {1~4}주 동안은 무거운 물건을 들지 마세요.
안내|{백신:은} {4~8}주 간격으로 {2~3}번 맞으셔야 합니다.
안내|{백신:은} 만 {연령}세 이상이면 [무료로|보건소에서] 맞으실 수 있습니다.
안내|생후 {2~15}개월에 {1~3}차 접종을 하고, 만 {4~6}세에 추가 접종을 합니다.
상담|{검진:은} {1~2}년에 1번 받으시면 되고, 올해는 {월} 말까지입니다.
상담|키 {키}cm에 몸무게 {몸무게}kg이면 체질량 지수는 {체질량}입니다.
설명|어른의 안정 시 맥박은 1분에 60회에서 100회 사이입니다.
안내|가슴 한가운데를 1분에 100번에서 120번 속도로 강하고 빠르게 눌러 주세요.
안내|{큰증상:이} {5~20/5}분 넘게 계속되면 바로 119에 신고하세요.
안내|찬물로 {10~20/5}분 이상 식힌 다음 깨끗한 거즈로 덮고 병원으로 오세요.
안내|재활 운동은 {10~30/5}초씩 {5~15}번, 하루 {2~4}회 해 주세요.
상담|물리 치료는 주 {2~3}회, {4~12}주 동안 받으시는 걸 권해 드려요.
안내|인슐린은 아침 식전에 {4~24/2}단위를 맞으시고, 저녁에는 {2~12/2}단위로 줄이세요.
안내|수액은 {30~120/10}분 동안 천천히 들어가니 {2~5}번 침대에서 쉬고 계세요.
상담|{이인:은} {연세}세이시고, {지난날}에 수술받으셨습니다.
상담|임신 {5~39}주 {1~6}일째이시고, 다음 검사는 {2~4}주 뒤입니다.
안내|{약:은} 뚜껑을 연 뒤 {1~6}개월이 지나면 버리셔야 합니다.
상담|주차는 {2~4}시간까지 무료이고, 그다음부터 {10~30/10}분에 {5~15}00원입니다.
상담|{과} 상담은 {전화}번으로 전화하시고, 안내가 나오면 {1~9}번을 누르세요.
상담|생년월일 6자리와 휴대폰 번호 뒤 4자리를 불러 주시겠어요?
상담|확인해 보니 {과} 예약이 {날짜} {시각}, {검사:이} 같은 날 {시각:으로} 잡혀 있네요.
안내|지금은 상담원이 모두 통화 중입니다. 대기 고객은 {작은명}이고, 약 {2~15}분 뒤에 연결됩니다.
안내|진료 예약은 {1~3}번, 검사 결과 문의는 {4~6}번, 상담원 연결은 0번을 눌러 주세요.
안내|응급실은 하루 24시간, 1년 365일 운영합니다.
안내|채혈실은 오전 7시 30분에 문을 열고, 번호표는 {10~30/10}분 전부터 나눠 드립니다.
질문|{약:을} 드신 지 {1~12}시간이 지났나요?
질문|{과}에 마지막으로 오신 게 {2~11}개월 전 맞으시죠?
질문|{검사:은} {요일} {시각}하고 {요일} {시각} 가운데 언제가 편하세요?
대화|{금식검사} 받으려고 어제 {6~9}시부터 굶었더니 배고파 죽겠어.
대화|{과}에서 {한두시간}이나 기다렸는데 진료는 {2~5}분 만에 끝났어요.
대화|아버지 혈압이 {수축}까지 올라서 혈압약을 {개월}째 드시고 계세요.
대화|[기침이|두통이|콧물이|목감기가] {2~6}일째 안 나아서 {요일}에 [가정의학과|이비인후과|동네 내과] 예약해 뒀어.
""".strip().split("\n")

LISTS = {
    "과": "내과 외과 치과 안과 피부과 신경과 신경외과 정형외과 성형외과 산부인과 이비인후과 소아청소년과 비뇨의학과 재활의학과 영상의학과 가정의학과 정신건강의학과 소화기내과 순환기내과 호흡기내과 내분비내과 신장내과 류마티스내과 흉부외과 마취통증의학과",
    "약": "진통제 소염제 해열제 항생제 소화제 제산제 지사제 변비약 감기약 혈압약 당뇨약 두통약 수면제 이뇨제 항응고제 항히스타민제 스테로이드제 철분제 유산균 알레르기약 위장약 갑상선약 근육이완제 영양제",
    "증상": "기침 가래 두통 복통 설사 어지럼증 구토 가슴_통증 허리_통증 목_통증 발진 두드러기 가려움증 인후통 코막힘 근육통 관절통 속_쓰림 소화_불량 변비 불면증 이명 부종 손발_저림",
    "큰증상": "가슴_통증 호흡_곤란 경련 심한_출혈 마비_증상",
    "검사": "혈액_검사 소변_검사 위내시경 대장_내시경 복부_초음파 갑상선_초음파 심장_초음파 심전도_검사 골밀도_검사 조직_검사 폐_기능_검사 근전도_검사 MRI_검사 CT_촬영 청력_검사 알레르기_검사 유방_촬영",
    "서류2": "진단서 소견서 입퇴원_확인서 진료비_영수증 세부_내역서 의무_기록_사본 진료_확인서 통원_확인서",
    "백신": "독감_백신 간염_백신 대상포진_백신 폐렴구균_백신 파상풍_백신 수두_백신 홍역_백신",
    "검진": "위암_검진 유방암_검진 대장암_검진 자궁경부암_검진 구강_검진 일반_건강_검진",
    "이인": "환자분 어머님 아버님",
    "금식검사": "혈액_검사 위내시경 대장_내시경 수면_내시경 복부_초음파",
}
SLOTS = {name: (lambda values: lambda r: r.choice(values))([w.replace("_", " ") for w in words.split()]) for name, words in LISTS.items()}
SLOTS |= {
    "접수순번": lambda r: f"{r.randint(1, 180)}번", "진료실번": lambda r: f"{r.randint(1, 12)}번", "일치": lambda r: f"{r.choice([2, 3, 5, 7, 10, 14, 28, 30])}일치", "용량": lambda r: f"{r.choice([5, 10, 20, 25, 50, 75, 100, 200, 250, 400, 500, 650])}mg",
    "수축": lambda r: str(r.randint(98, 168)), "이완": lambda r: str(r.randint(58, 97)), "맥박": lambda r: str(r.randint(54, 108)), "혈당": lambda r: str(r.randint(76, 212)), "당화": lambda r: f"{r.randint(5, 9)}.{r.randint(1, 9)}",
    "콜": lambda r: str(r.randint(142, 288)), "열": lambda r: f"{r.randint(37, 39)}.{r.randint(1, 9)}", "진료비": lambda r: f"{r.randint(31, 1890) * 100:,}원", "서류값": lambda r: f"{r.choice([1000, 2000, 3000, 5000, 10000, 15000, 20000]):,}원",
    "병실값": lambda r: f"{r.randint(3, 16)}만 원", "큰병실값": lambda r: f"{r.randint(18, 45)}만 원", "연령": lambda r: str(r.choice([12, 18, 19, 50, 60, 65])), "연세": lambda r: str(r.randint(45, 91)),
    "키": lambda r: str(r.randint(148, 188)), "몸무게": lambda r: str(r.randint(43, 96)), "체질량": lambda r: f"{r.randint(17, 31)}.{r.randint(1, 9)}", "한두시간": lambda r: r.choice(["1시간", "2시간", "1시간 반", "2시간 반", "1시간 20분", "50분"]),
}


def template_rows(per=14):
    templates.SLOTS.update(SLOTS)
    for number, line in enumerate(CLINIC_TEMPLATES, 1):
        category, template, _ = templates.parse(line)
        rng, seen = random.Random(f"{SEED}:{template}"), set()
        for _ in range(per * 3):
            text = build.tidy(templates.fill(template, rng), "template")
            # 이완기 혈압이 수축기보다 높거나, 기간이 거꾸로이면 버린다
            pressure = re.search(r"(\d{2,3})(?:/|에 )(\d{2,3})(?=mmHg|이고, 맥박)", text)
            stay = re.search(r"(\d+)박 (\d+)일", text)
            if pressure and int(pressure[1]) - int(pressure[2]) < 25 or stay and int(stay[2]) != int(stay[1]) + 1:
                continue
            if text not in seen:
                seen.add(text)
                yield {"text": text, "category": category, "source": "template", "template": f"k{number:03d}", "group": None}
            if len(seen) == per:
                break


def written_rows():
    shown = [build.grams(e) for e in [*llm.shown_sentences(), *SHOWN] if len(build.key(e)) > 8]
    for row in llm.load(WRITTEN):
        for line in llm.lines_of(row["reply"])[:14]:
            text = build.tidy(line, "qwen3.6")
            yield {"text": text, "category": build.true_category(text, row["category"]) if row["category"] == "질문" else row["category"], "source": "qwen3.6", "template": None, "group": row["key"], "copied": build.copied(build.grams(line), shown)}


def passed(rows, dropped, seen):
    for row in rows:
        if not row["text"]:
            continue
        reason = "주문서의 보기를 베꼈다" if row.get("copied") else reject(row["text"], row["source"])
        if not reason and build.key(row["text"]) in seen:
            reason = "같은 문장"
        if reason:
            dropped[row["source"]][reason] += 1
            continue
        seen.add(build.key(row["text"]))
        yield row


ALL_TERMS = sorted({w for _, _, words in term_groups() for w in words}, key=len, reverse=True)
MEDICAL = re.compile("|".join(map(re.escape, [w for w in ALL_TERMS if len(w) > 1])))


def terms_in(text):
    flat = text.replace(" ", "")
    return [w for w in ALL_TERMS if w.replace(" ", "") in flat]


def make(dry):
    from tiny_ko_tts.text import phonemize
    dropped = {s: collections.Counter() for s in ("qwen3.6", "template")}
    base = {name: build.read_rows(OUT / f"{name}.jsonl") for name in ("train", "validation", "test")}
    held = base["validation"] + base["test"]
    seen = {build.key(r[f]) for rows in base.values() for r in rows for f in ("text", "spoken")}
    scores = {row[0]: min(row[1:]) for r in llm.load(SCORED) for row in r["scores"]}
    denied = set((RAW / "clinic-deny.txt").read_text(encoding="utf-8").splitlines()) if (RAW / "clinic-deny.txt").exists() else set()
    read, rows = collections.Counter(), []

    def counted(source):
        for row in source:
            read[row["source"]] += 1
            yield row

    for source in (written_rows(), template_rows()):
        for row in passed(counted(source), dropped, seen):
            tally = dropped[row["source"]]
            score = 5.0 if row["source"] == "template" else scores.get(row["text"])
            if row["text"] in denied:
                tally["읽어 보고 버렸다"] += 1
            elif score is None or score < LEAST:
                tally["점수가 없다" if score is None else f"자연스러움 점수 {LEAST} 미만"] += 1
            else:
                p = phonemize(row["text"])
                n = build.syllables(p.spoken)
                if p.unknown or build.band(n) is None:
                    tally["모르는 글자" if p.unknown else "길이(3음절 미만, 85음절 초과)"] += 1
                else:
                    rows.append({**row, "spoken": p.spoken, "syllables": n, "score": score, "terms": terms_in(row["text"])})
    rows.sort(key=lambda r: build.sha(f"{SEED}:{r['text']}"))
    rows = build.drop_near(rows, build.LEAK, dropped, held, "평가나 검증과 비슷하다", among=False)
    filled = build.drop_near([r for r in rows if r["template"]], TEMPLATE_DUPLICATE, dropped, base["train"])
    rows = build.drop_near([r for r in rows if not r["template"]], build.DUPLICATE, dropped, base["train"])
    rows = build.cap_edges(rows, dropped, max_first=60, max_ending=170) + filled
    rows.sort(key=lambda r: build.sha(f"{SEED}:{r['text']}"))

    # 평가와 검증: 점수가 높고 둘레에 비슷한 문장이 없는 것을 낱말이 고루 나오게 고른다. 틀 문장은 넷 중 하나다.
    sets, old = [build.grams(r["spoken"]) for r in rows], [build.grams(r["spoken"]) for r in base["train"]]
    near = build.Near(build.LEAK, build.gram_frequency(sets + old))
    for g in sets + old:
        near.add(g)
    alone = [sum(1 for _ in zip(near.matches(g), range(2))) == 1 for g in sets]
    known = build.Near(build.LEAK, build.gram_frequency(old))
    for g in old:
        known.add(g)
    touches_old = [next(known.matches(g), None) is not None for g in sets]
    uses, used_templates, used_groups, picked = collections.Counter(), set(), set(), {"test-clinic": [], "validation-clinic": []}
    for name, size in (("test-clinic", HELD_TEST), ("validation-clinic", HELD_VALIDATION)):
        for source, quota in (("template", HELD_TEMPLATES[name]), ("qwen3.6", size)):
            while len(picked[name]) < quota:
                pool = [i for i, r in enumerate(rows) if r["source"] == source and not r.get("held") and (r["template"] not in used_templates and not touches_old[i] if source == "template" else
                        r["group"] not in used_groups and alone[i] and r["score"] >= build.GOOD_SCORE and r["terms"] and 8 <= r["syllables"] <= 60)]
                if not pool:
                    raise SystemExit(f"{name}에 넣을 {source} 문장이 모자란다")
                best = max(pool, key=lambda i: (sum(1 / (1 + uses[t]) for t in rows[i]["terms"]) / (1 + len(rows[i]["terms"])) ** 0.5, -i))
                rows[best]["held"] = name
                uses.update(rows[best]["terms"])
                used_templates.add(rows[best]["template"])
                used_groups.add(rows[best]["group"])
                picked[name].append(rows[best])
    away = picked["test-clinic"] + picked["validation-clinic"]
    rest = [r for r in rows if not r.get("held") and not (r["template"] and r["template"] in used_templates)]
    dropped["template"]["평가나 검증과 같은 틀"] += sum(bool(not r.get("held") and r["template"] and r["template"] in used_templates) for r in rows)
    rest = build.drop_near(rest, build.LEAK, dropped, away, "평가나 검증과 비슷하다", among=False)

    # 학습: 덜 나온 낱말이 든 문장부터 넣는다. 틀 문장은 셋 중 하나를 넘지 않는다.
    kept, rest = collections.Counter(), sorted(rest, key=lambda r: (not r["template"], -min(r["score"], build.GOOD_SCORE)))
    for row in rest[:]:
        kept[row["template"]] += 1
        if row["template"] and kept[row["template"]] > PER_TEMPLATE:
            rest.remove(row)
            dropped["template"]["몫을 넘었다"] += 1
    count, chosen, sources = collections.Counter(t for r in base["train"] for t in terms_in(r["text"])), [], collections.Counter()
    before = collections.Counter(count)
    waiting = rest[:]
    for least in (4, 8, 1000):
        left = []
        for row in waiting:
            if len(chosen) < TOTAL and sources[row["source"]] < (TOTAL // 3 if row["source"] == "template" else TOTAL) and (least == 1000 or any(count[t] < least for t in row["terms"])):
                chosen.append(row)
                sources[row["source"]] += 1
                count.update(row["terms"])
            else:
                left.append(row)
        waiting = left
    for row in waiting:
        dropped[row["source"]]["몫을 넘었다"] += 1
    random.Random(SEED).shuffle(chosen)

    def output(row):
        return build.output(row) | {"topic": "clinic"}

    fresh = {name: [output(r) for r in part] for name, part in {**picked, "train": chosen}.items()}
    everything = [r["id"] for part in (*base.values(), *fresh.values()) for r in part]
    assert len(everything) == len(set(everything)), "id가 겹친다"
    train = base["train"] + fresh["train"]
    all_held = held + fresh["test-clinic"] + fresh["validation-clinic"]
    summary = {"읽은 후보": dict(read), "버린 수": {s: dict(c.most_common()) for s, c in dropped.items()}, "더한 학습 문장": build.describe(fresh["train"]), "평가": build.describe(fresh["test-clinic"]), "검증": build.describe(fresh["validation-clinic"]),
               "쓴 틀": len({r["template"] for r in chosen} - {None}), "학습과 평가, 검증 사이": build.leaks(train, all_held), "평가와 검증 사이": build.leaks(fresh["test-clinic"], fresh["validation-clinic"] + held),
               "낱말": {"목록": len(ALL_TERMS), "전에 한 번도 없던 것": sum(before[t] == 0 for t in ALL_TERMS), "지금 한 번도 없는 것": [t for t in ALL_TERMS if count[t] == 0], "네 번 미만": [t for t in ALL_TERMS if 0 < count[t] < 4]}}
    if not dry:
        if any((OUT / f"{name}.jsonl").exists() for name in picked):
            raise SystemExit("의료 평가 문장이 이미 있다. 고정했으므로 다시 만들지 않는다.")
        body = lambda part: "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in part)
        for name in picked:
            (OUT / f"{name}.jsonl").write_text(body(fresh[name]), encoding="utf-8")
        with (OUT / "train.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(body(fresh["train"]))
        summary["파일"] = {name: hashlib.sha256((OUT / f"{name}.jsonl").read_bytes()).hexdigest() for name in ("train", *picked)}
        summary["입력"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (WRITTEN, SCORED)}
        (OUT / "summary-clinic.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    else:
        folder = ROOT / "data/clinic-draft"
        folder.mkdir(exist_ok=True)
        for name, part in fresh.items():
            (folder / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in part), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["show", "write", "score", "build"])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--minutes", type=float, default=30)
    parser.add_argument("--missing", action="store_true", help="write: data/clinic-draft에 모자란 낱말만 주문한다")
    parser.add_argument("--dry", action="store_true", help="build: data/clinic-draft에 써 보기만 한다")
    a = parser.parse_args()
    if a.mode == "show":
        made = orders(a.rounds)
        print(len(made), "주문\n", made[0]["prompt"], "\n" + "=" * 40 + "\n", made[-1]["prompt"])
    elif a.mode == "write":
        llm.SYSTEM = SYSTEM
        llm.Writer.__call__.__defaults__ = (SYSTEM,)
        llm.run(missing_orders() if a.missing else orders(a.rounds), WRITTEN, a.minutes, 48, 0.8, 0.92)
    elif a.mode == "score":
        dropped = collections.defaultdict(collections.Counter)
        llm.score([r["text"] for r in passed(written_rows(), dropped, set())], SCORED, a.minutes, 48)
    else:
        make(a.dry)


if __name__ == "__main__":
    main()
