"""이 맥에서 도는 언어 모델로 문장을 새로 쓰고, 문장의 질을 매긴다.

    source scripts/env.sh
    $PY scripts/gpu.py --name sentences -- $PY scripts/sentences_llm.py write --count 1200 --minutes 22
    $PY scripts/gpu.py --name sentences -- $PY scripts/sentences_llm.py extend --count 1200 --minutes 22
    $PY scripts/gpu.py --name sentences -- $PY scripts/sentences_llm.py sounds --count 260 --minutes 22
    $PY scripts/gpu.py --name sentences -- $PY scripts/sentences_llm.py score --minutes 22

write는 갈래, 주제, 말끝, 길이를 무작위로 섞은 주문서를 만들고, 한 주문에 문장 열 개쯤을 받는다.
extend는 점수가 높은 짧은 문장을 재료로 주고, 까닭이나 조건을 이어 붙인 긴 문장을 받는다(모델이 처음부터 길게 쓰지 못해서다).
sounds는 드문 소리가 든 낱말을 하나씩 주고 그 낱말이 들어간 문장을 받는다.
focus는 센 뒤에 모자란 소리가 든 말을 주고 문장을 받는다.
score는 Common Voice 문장과 모델이 쓴 문장을 하나씩 다시 읽혀 자연스러움을 1-5점으로 매긴다.
결과는 data/raw/의 jsonl에 한 묶음씩 덧붙인다. 같은 명령을 다시 실행하면 남은 것부터 이어서 한다.
주문서는 번호로 정해지므로 언제 만들어도 같다.
"""
import argparse, hashlib, json, random, re, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/raw"
MODEL = "mlx-community/Qwen3.6-35B-A3B-4bit"
REVISION = "38740b847e4cb78f352aba30aa41c76e08e6eb46"
PROMPT_VERSION = 6  # 4판은 길이를 글자 수로 주문해서 짧은 문장이 많았다. 6판부터 어절 수로 늘려 주문한다
CV_SOURCE = ROOT / "data/sources/cv-ko-sentence-collector.txt"

# 갈래마다 주문 비율. 상담, 안내, 대화를 합쳐 절반을 조금 넘긴다.
WEIGHTS = {"대화": 17, "안내": 19, "상담": 15, "뉴스": 12, "설명": 12, "질문": 8, "감탄": 6, "숫자": 5, "영어": 9}
# (최소, 최대, 비율): 바라는 말의 음절 수. 짧은 문장은 저절로 많이 나오므로 긴 쪽을 더 주문한다.
LENGTHS = [(3, 10, 10), (11, 25, 6), (26, 45, 32), (46, 75, 48), (60, 85, 4)]
# 모델은 글자 수를 세지 못하고 시킨 것보다 짧게 쓴다. 재 보니 절반쯤으로 줄어서, 주문은 바라는 길이보다 늘려 적는다.
ASK = {3: "한 어절에서 세 어절(한글 3자에서 10자)", 11: "다섯 어절에서 아홉 어절(한글 15자에서 30자)", 16: "일곱 어절에서 열두 어절(한글 20자에서 40자)", 20: "열 어절에서 열다섯 어절(한글 30자에서 50자)",
       26: "열여덟 어절에서 스물다섯 어절(한글 46자에서 75자)", 46: "스물여덟 어절에서 서른다섯 어절(한글 80자에서 110자)", 60: "서른다섯 어절에서 마흔 어절(한글 100자에서 130자)"}

TOPICS = {
    "대화": """날씨가 갑자기 추워진 이야기|점심 메뉴 고르기|주말 나들이 계획|이사 준비와 짐 정리|키우는 고양이|산책 좋아하는 강아지|감기 기운과 몸 상태|
        어제 본 영화 감상|밀린 집안일|김장과 반찬 나눔|옆집 소음|아이 학교 행사|운동을 새로 시작한 이야기|길을 잘못 든 이야기|약속 시간 바꾸기|생일 선물 고르기|
        화분이 시든 이야기|머리 모양을 바꾼 이야기|중고로 산 물건|버스를 놓친 이야기|시장 구경|캠핑 준비|낚시 다녀온 이야기|등산 후기|악기 배우기|뜨개질과 바느질|
        빵 굽기 실패담|새로 생긴 가게|동네 도서관|부모님 안부|오랜만에 만난 친구|회사 첫 출근|회의가 길어진 날|야근과 퇴근|휴가 계획|기차 여행|바닷가 산책|
        잃어버린 우산|고장 난 세탁기|냉장고 정리|운전 연습|자전거 타기|시험 공부|졸업과 진로|결혼식 하객 옷차림|돌잔치 초대|꿈 이야기|어릴 적 추억|잠이 안 오는 밤|
        커피와 차 취향|매운 음식|치과에 가기 싫은 마음|비 오는 날의 기분|눈길 미끄러움|텃밭 가꾸기|벼룩시장|사진 정리|휴대폰 바꾸기|드라마 결말|새해 다짐|
        청소 당번 정하기|택배가 늦는 이야기|늦잠 잔 아침|선물 받은 과일|아기 재우기|할머니 댁 방문|축구 경기 관람|전시회 관람|외국어 공부|요리 비법 묻기""",
    "안내": """지하철 승강장|버스 노선 변경|공항 탑승 수속|기차역 매표소|병원 접수 창구|건강 검진 준비|약국 이용|은행 창구 번호표|백화점 휴무일|대형 마트 할인 행사|
        박물관 관람 규칙|도서관 책 반납|영화관 상영 시작|수영장 안전 수칙|놀이공원 기구 이용|주차장 출입|엘리베이터 점검|아파트 관리사무소 방송|단수와 정전 안내|재활용품 배출|
        택배 배송 알림|음식 배달 도착|식당 예약 확인|미용실 예약 변경|숙소 입실과 퇴실|렌터카 반납|앱 업데이트|비밀번호 바꾸기|결제 완료 알림|회원 가입 절차|
        고객 센터 전화 연결|통화 녹음 고지|상담원 연결 대기|업무 시간이 끝난 전화|행사장 입장|공연장 좌석|학교 가정 통신|학원 수업 변경|체육관 이용|시청 민원실|
        여권 신청 서류|분실물 보관소|안전 대피 요령|비상구 위치|날씨 알림|미세 먼지 알림|길 안내 음성|주유소 셀프 주유|무인 계산대|무인 발급기|
        세탁소 맡긴 옷|수리 접수|전자레인지 사용법|로봇 청소기 상태 알림|스마트폰 충전|등산로 통제|해수욕장 개장|캠핑장 이용|유람선 승선|셔틀버스 시간|
        반려견 동반 규칙|흡연 구역|유실 아동 보호 방송|설문 참여 부탁|보증 기간 확인|교환과 환불 절차|좌석 벨트 착용|환승 통로|에스컬레이터 이용|개인 물품 보관함""",
    "상담": """배송이 늦어진 문의|상품이 파손되어 도착한 문의|주문 취소 요청|환불 진행 상황|교환할 치수 문의|결제가 두 번 된 문의|쿠폰이 적용되지 않는 문의|적립금 소멸 문의|
        회원 정보 변경|로그인이 안 되는 문의|인증 문자가 오지 않는 문의|앱이 자꾸 꺼지는 문의|인터넷이 끊기는 문의|요금이 많이 나온 문의|요금제 변경|해지 절차|
        진료 예약 변경|검사 전 주의 사항 문의|예약 시간에 늦는 고객|숙소 예약 취소|비행기 좌석 변경|수하물 분실|렌터카 사고 접수|음식이 식어서 온 문의|메뉴가 빠진 문의|
        가전 수리 기사 방문|부품 재고 확인|설치 일정 조율|보증 기간이 지난 제품|학원 수강 문의|수강료 납부 확인|도서 연체 문의|헬스장 이용권 정지|회의실 대관 문의|
        단체 예약 문의|주차 등록 문의|세금 서류 발급|서류 누락 안내|상담원 이관|본인 확인 절차|통화 품질이 나쁜 상황|화가 난 고객 응대|같은 문의를 반복한 고객|
        처리 결과 알림|답변이 늦은 것에 대한 사과|재고가 없는 상품|선물 포장 요청|주소 변경 요청|부재중 재배송|영수증 재발급|정기 구독 해지|무료 체험 종료|
        행사 당첨 문의|분실 카드 신고 접수|앱 사용법이 어려운 어르신|처음 이용하는 고객|상담을 마무리하는 인사|상담을 시작하는 인사|고객의 말을 다시 확인하는 상황|추가 비용 안내""",
    "뉴스": """주말 날씨 전망|장마와 호우|폭설과 한파|도로 정체와 통행량|지하철 새 노선 개통|지역 축제 소식|농산물 작황과 가격|수산물 어획|과학 연구 성과|우주 관측|
        신약이 아닌 생활 과학 연구|로봇 기술|전기차 충전소|재생 에너지|멸종 위기 동물 복원|철새 도래|산불 예방|해안 쓰레기 수거|문화재 복원|박물관 새 전시|
        도서관 개관|독서 문화 조사|청소년 체육 대회|마라톤 대회|야구 경기 결과|수영 기록|관광객 증가|항공편 증편|수출입 통계|소비자 물가 통계|
        전통 시장 활성화|빈집 활용 사업|마을 버스 도입|학교 급식 개선|대학 연구팀 발표|건설 현장 안전 점검|겨울철 화재 예방|식중독 예방|헌혈 참여|자원봉사 활동|
        영화 관객 수|음악회 개최|한글 관련 행사|국제 학술 대회|반도체 산업|조선업 수주|게임 산업|중소기업 지원|청년 일자리 행사|공원 조성""",
    "설명": """김치가 익는 원리|밥을 맛있게 짓는 법|커피를 내리는 방법|빵 반죽이 부푸는 까닭|무지개가 생기는 원리|천둥과 번개|밀물과 썰물|달의 모양 변화|별자리 찾기|지진이 일어나는 과정|
        화산과 용암|바람이 부는 까닭|구름의 종류|나뭇잎 색이 변하는 까닭|씨앗이 싹트는 조건|벌이 꿀을 모으는 과정|철새의 이동|고래의 호흡|거미줄의 구조|개미의 생활|
        한옥 온돌의 구조|한복의 곡선|한글의 글자 구조|도자기 굽는 과정|종이를 만드는 과정|유리의 성질|비누가 때를 빼는 원리|냉장고의 원리|전자레인지의 원리|배터리 오래 쓰는 법|
        무선 통신의 원리|압축 파일의 개념|데이터베이스의 개념|인공지능이 배우는 방식|비밀번호를 안전하게 만드는 법|사진의 노출과 초점|피아노 소리가 나는 원리|북의 울림|합창의 화음|체스와 장기의 차이|
        배구 경기 규칙|수영 호흡법|달리기 자세|스트레칭 방법|화분 물 주기|옷감에 따른 세탁법|곰팡이 없애는 법|칼 가는 법|못 박는 요령|벽지 바르는 순서|
        지도를 읽는 법|기차가 굽은 길을 도는 원리|다리의 구조|엘리베이터의 안전장치|시계의 역사|우표의 쓰임|향신료의 쓰임|차 우리는 온도|치즈가 만들어지는 과정|소금을 얻는 방법|
        글을 짧게 쓰는 법|발표를 준비하는 순서|회의록 쓰는 법|기억을 오래 남기는 공부법|잠이 드는 과정|꿀을 고르는 법|재활용의 과정|물이 순환하는 과정|사막의 기후|극지방의 여름""",
    "질문": """길 묻기|영업 시간 묻기|물건 값과 재고 묻기|예약 가능 여부|음식 주문|약속 정하기|건강 안부|취미 묻기|고장 증상 묻기|여행 계획|수업 내용|
        업무 진행 상황|회의 시간|서류 제출 방법|교통편|날씨|이름과 호칭|좋아하는 음식|주말 일정|책과 영화 추천|의견 묻기|이유 묻기|방법 묻기|
        둘 가운데 하나 고르기|허락 구하기|부탁하기|상담원이 고객에게 증상 묻기|상담원이 고객에게 날짜 확인하기|상담원이 주문 상품 확인하기|기분 묻기|기억 확인하기|
        소리나 냄새의 정체|처음 보는 물건의 쓰임|아이가 궁금해하는 자연 현상|요리 순서|동물의 습성|이사할 집의 조건|배송 도착 시점|결제 방법|포장 여부|분실물 찾기|비밀번호를 잊은 상황""",
    "감탄": """뜻밖의 선물|멋진 풍경|맛있는 음식|시험 합격|오랜만의 만남|응원과 격려|첫눈|아기의 첫걸음|놀라운 소식|아슬아슬한 순간|아까운 실수|고마운 도움|
        축하 인사|멋진 연주|경기 역전|깜짝 놀란 벌레|엄청난 더위|매서운 추위|귀여운 동물|새집 구경|꽃이 활짝 핀 정원|밤하늘의 별|잃어버린 물건을 찾은 기쁨|
        뜨거운 냄비에 놀람|퇴근의 기쁨|칭찬|감동적인 편지|탐스러운 과일|시원한 바람|완성된 작품|늦어서 당황한 순간|재미있는 농담|아이의 재치|무사히 도착한 안도|아쉬운 작별""",
    "숫자": """버스 번호와 도착 시간|아파트 동과 호수|회의 날짜와 시각|상품 가격과 할인율|몸무게와 키|기온과 습도|거리와 속도|요리 재료의 양|경기 점수|참가 인원|
        책의 쪽수|층수와 엘리베이터|할부 개월 수와 금액|대기 순번|나이와 학년|건물의 높이|운동 횟수와 시간|용량과 충전율|좌석 번호|택배 개수와 무게|
        기차 출발 시각|행사 기간|설문 응답 비율|농구 기록|입장료|월세와 관리비|물 온도|수업 시간표|주문 수량|유통 기한""",
    "영어": """앱과 API 연동|PDF 파일 보내기|USB 충전 단자|QR 코드 찍기|GPS가 잡히지 않는 상황|TV 화면 문제|LED 조명 교체|CCTV 설치 안내|SNS에 사진 올리기|PC와 노트북 고르기|
        IT 부서 업무|AI 번역기 사용|URL 주소 입력|CPU와 GPU 성능|SSD 교체|HDMI 케이블|DIY 가구 조립|FAQ 확인|아이디와 ID 카드|CEO 인사말|BGM 고르기|VIP 라운지|ATM 위치|
        VR 체험|UI 디자인 회의|SQL 질의 배우기|CSV 파일 정리|HTML 배우기|VPN 접속|IP 주소|PPT 발표 자료|KTX 예매|OST 감상|MP3 파일|JPG 사진|PR 행사|QA 시험|
        와이파이와 블루투스|클라우드 저장 공간|이메일 첨부 파일|소프트웨어 업데이트|프로젝트 일정과 피드백|온라인 쇼핑 장바구니|스트리밍 서비스|카페 메뉴와 디저트|헬스장 트레이닝|패션과 스타일""",
}
TOPICS = {k: [t.strip() for t in v.replace("\n", "").split("|") if t.strip()] for k, v in TOPICS.items()}

SPEAKERS = {
    "대화": ["친한 친구끼리 반말로", "직장 동료끼리 존댓말로", "이웃끼리 해요체로", "부부끼리 편한 해요체로", "부모와 다 큰 자녀가", "선배가 후배에게 부드러운 반말로", "단골손님과 가게 주인이 해요체로",
             "처음 만난 사람끼리 정중하게", "취미 모임 사람들끼리 해요체로", "형제자매끼리 반말로", "선생님과 학부모가 존댓말로", "동료끼리 해요체로"],
    "안내": ["녹음된 전화 안내", "매장 안내 방송", "역이나 차 안의 안내 방송", "앱이 읽어 주는 알림", "창구 직원의 말", "시설 관리 직원의 방송", "예약 담당 직원의 말", "길 안내 음성"],
    "상담": ["차분한 상담원이 사과하는 말", "상담원이 확인 결과를 알리는 말", "상담원이 사정을 되묻는 말", "상담원이 고객의 마음에 공감하는 말", "상담원이 다른 방법을 권하는 말", "상담원이 절차를 설명하는 말",
             "상담원이 어려운 사정을 정중하게 거절하는 말", "고객이 전화로 사정을 말하는 말", "상담원이 통화를 마무리하는 말", "상담원이 고객의 말을 다시 정리하는 말"],
    "뉴스": ["방송 기자가 -습니다로 전하는 말", "신문 기사처럼 -다로 끝나는 글", "앵커가 소식을 여는 말", "현장 기자가 상황을 전하는 말", "라디오 단신"],
    "설명": ["다큐멘터리 해설", "강사가 쉽게 풀어 주는 말", "설명서의 글", "교양 책의 -다로 끝나는 글", "아이에게 다정하게 풀어 주는 말", "라디오 교양 방송"],
    "질문": ["정중한 존댓말로", "해요체로", "친한 사이의 반말로", "상담원이 고객에게", "고객이 상담원에게", "아이가 어른에게"],
    "감탄": ["해요체로", "친한 사이의 반말로", "혼잣말로", "정중한 존댓말로", "라디오 진행자가"],
    "숫자": ["안내 직원이", "해요체로 말하는 동료가", "상담원이", "뉴스 기자가", "친구끼리 반말로"],
    "영어": ["직장 동료끼리 해요체로", "상담원이", "강의하는 사람이", "친구끼리 반말로", "안내 방송이"],
}
ENDINGS = {
    "존댓말": ["-습니다", "-ㅂ니다", "-어요", "-아요", "-네요", "-죠", "-거든요", "-는데요", "-ㄹ까요", "-세요", "-ㄹ게요", "-겠습니다", "-군요", "-나요", "-더라고요", "-잖아요", "-고요", "-ㄹ래요", "-는데", "-던데요", "-답니다", "-ㄴ가요", "-지요", "-려고요"],
    "반말": ["-어", "-아", "-네", "-지", "-거든", "-는데", "-ㄹ까", "-자", "-ㄹ게", "-구나", "-더라", "-잖아", "-니", "-냐", "-ㄹ래", "-다니까", "-던데", "-고", "-려고"],
    "-다": ["-했다", "-이다", "-ㄴ다", "-는다", "-었다", "-ㄹ 것이다", "-고 있다", "-기 때문이다", "-ㄹ 수 있다", "-로 보인다", "-ㄴ 셈이다"],
    "뉴스": ["-습니다", "-ㅂ니다", "-었습니다", "-고 있습니다", "-로 보입니다", "-ㄹ 전망입니다", "-ㄹ 예정입니다", "-기로 했습니다", "-ㄴ데요", "-는데요", "-ㄴ 셈입니다", "-ㄹ 것으로 예상됩니다", "-었는데요"],
    "안내": ["-습니다", "-ㅂ니다", "-세요", "-시기 바랍니다", "-주십시오", "-시면 됩니다", "-겠습니다", "-됩니다", "-고 있습니다", "-드립니다", "-해 주세요", "-ㄹ 수 있습니다", "-었습니다", "-입니다"],
    "상담": ["-습니다", "-어요", "-세요", "-겠습니다", "-ㄹ까요", "-는데요", "-거든요", "-네요", "-죠", "-시겠어요", "-드릴게요", "-었는데요", "-셨군요", "-ㄴ가요", "-고요", "-으실까요", "-었습니다", "-ㄹ게요"],
}
PUNCT = [" 쉼표는 쓰지 않는다.", " 쉼표가 있는 문장과 없는 문장을 섞는다.", " 쉼표가 있는 문장과 없는 문장을 섞는다.", " 쉼표가 있는 문장과 없는 문장을 섞는다.", " 두 줄쯤은 말끝을 흐려 말줄임표(…)로 끝낸다.",
         " 몇 줄은 네, 아, 음, 글쎄요, 저기, 그럼 같은 짧은 말로 연다."]

# 주제를 한 번 더 나누는 말. 같은 주제라도 다른 장면이 나오게 한다.
ANGLES = {
    "대화": ["처음 말을 꺼내는 장면", "서로 의견이 다른 장면", "부탁하고 들어주는 장면", "지난 일을 들려주는 장면", "걱정하고 달래는 장면", "농담을 주고받는 장면", "계획을 정하는 장면", "고마움을 전하는 장면", "헤어지기 전에 다음을 약속하는 장면", "뜻밖의 소식을 듣는 장면", "실수를 털어놓는 장면", "조언을 구하는 장면"],
    "안내": ["평소의 안내", "일정이나 장소가 바뀐 안내", "안전을 위해 주의를 주는 안내", "처음 온 사람에게 순서를 알려 주는 안내", "늦어지는 까닭을 알리는 안내", "마감이 가까운 안내", "준비물을 알리는 안내", "끝났음을 알리는 안내", "자주 하는 실수를 막아 주는 안내", "이용해 주어 고맙다는 인사가 든 안내"],
    "상담": ["고객이 막 전화를 걸어 온 장면", "문제를 확인하는 장면", "원인을 알려 주는 장면", "고객이 서두르는 장면", "고객이 속상해하는 장면", "해 줄 수 없는 일을 설명하는 장면", "두 가지 방법을 견주는 장면", "처리를 마치고 확인하는 장면", "다시 연락하기로 하는 장면", "고객이 잘 모르고 있던 것을 알려 주는 장면"],
    "뉴스": ["첫 소식", "현장의 모습", "시민의 반응", "까닭과 배경", "앞으로의 일정", "지난해와 견준 변화", "전문가의 설명", "주의할 점"],
    "설명": ["처음 듣는 사람을 위한 설명", "순서대로 풀어 가는 설명", "까닭을 밝히는 설명", "흔한 오해를 바로잡는 설명", "일상의 보기를 드는 설명", "다른 것과 견주는 설명"],
    "질문": ["처음 만난 자리", "일을 하는 자리", "집", "가게", "전화 통화", "학교나 학원", "여행지", "길거리"],
    "감탄": ["방금 겪은 순간", "남의 이야기를 듣고 난 뒤", "상대를 북돋우는 순간", "혼자 있을 때", "여럿이 함께 있을 때"],
    "숫자": ["일상의 말", "전화 통화", "안내", "일터의 말", "집안의 말"],
    "영어": ["일터의 말", "전화 통화", "안내", "일상의 말", "쉬운 설명"],
}
# 말투를 보여 주는 보기. 주문서에만 쓰고 학습 문장에는 넣지 않는다(비슷한 문장도 버린다).
EXAMPLES = {
    "대화": [["응, 알았어.", "벌써 가려고?", "그럼요, 괜찮아요.", "아직 멀었어?", "저는 좋아요."],
            ["어제 산 화분, 벌써 꽃이 폈더라고요.", "나 지금 거의 다 왔으니까 먼저 시켜.", "그 집은 국물이 진해서 자꾸 생각나요.", "우산 하나 더 있는데 빌려줄까?"],
            ["아침에 버스를 코앞에서 놓치는 바람에 회의에 십 분이나 늦었어요.", "그 영화는 중간까지 좀 지루한데, 마지막 이십 분이 정말 좋더라.", "동생이 빵을 구웠는데 겉은 새까맣게 타고 속은 하나도 안 익은 거 있죠."],
            ["주말에 부모님 모시고 바닷가에 다녀왔는데, 바람이 어찌나 세게 부는지 사진은 한 장도 못 건지고 해물칼국수만 실컷 먹고 왔어요.", "네가 지난번에 추천해 준 책 말이야, 처음에는 무슨 얘긴지 잘 모르겠더니 뒤로 갈수록 손에서 놓을 수가 없더라.",
             "이번 여름에는 멀리 가지 말고, 할머니 댁 근처 계곡에 텐트 하나 쳐 놓고 수박이나 깨 먹으면서 하루 종일 쉬다 오는 게 어때요?"]],
    "안내": [["문이 닫힙니다.", "잠시 후 도착합니다.", "번호표를 뽑아 주세요.", "저장되었습니다."],
            ["이번 역에서는 왼쪽 문이 열립니다.", "맡기신 옷이 준비되었으니 찾아가 주세요.", "우물 정자를 누르시면 처음으로 돌아갑니다."],
            ["비가 와서 바닥이 미끄러우니 계단을 내려가실 때 난간을 꼭 잡아 주세요.", "지금은 상담 시간이 아니므로, 성함과 연락처를 남겨 주시면 내일 오전에 전화드리겠습니다."],
            ["오늘 저녁부터 승강기 점검이 있어서 일 층부터 오 층까지는 계단을 이용하셔야 하고, 짐이 많으신 분은 경비실에 말씀해 주시면 도와드리겠습니다.",
             "오늘 비가 많이 내려서 야외 공연은 실내 체육관으로 자리를 옮겨 진행하니, 표를 가지고 계신 분은 정문이 아니라 주차장 옆 입구로 들어와 주시기 바랍니다."]],
    "상담": [["네, 맞습니다.", "확인됐습니다.", "성함이 어떻게 되세요?", "아, 그러셨군요."],
            ["주문하신 색상은 지금 품절이에요.", "제가 바로 다시 보내 드리겠습니다.", "혹시 상자도 같이 젖어 있었나요?", "아까 전화드렸던 사람인데요."],
            ["기사님이 주소를 잘못 보고 옆 동에 두고 가셨다고 하네요. 정말 죄송합니다.", "오래 기다리셨죠. 담당 부서에 물어보니 오늘 안에는 처리가 어렵다고 합니다."],
            ["말씀하신 증상은 전원 선이 헐거울 때 자주 생기는데요, 번거로우시겠지만 뒤쪽 선을 뺐다가 다시 꽂아 보시고 그래도 안 되면 기사님을 보내 드리겠습니다.",
             "제가 지금 화면으로 보니까 주문은 들어왔는데 결제가 중간에 멈춘 것 같아요. 카드에서 돈이 빠져나갔는지 한번 확인해 보시고, 안 빠져나갔으면 다시 주문해 주시겠어요?"]],
    "뉴스": [["축제가 막을 올렸습니다.", "피해는 없었습니다."], ["밤사이 내린 눈으로 출근길이 크게 막혔습니다.", "올가을 단풍은 예년보다 늦게 든다."],
            ["남부 지방에 밤새 많은 비가 내리면서 하천 옆 산책로 여러 곳의 출입이 막혔습니다.", "마을 주민들이 비어 있던 창고를 고쳐 작은 도서관을 열었다."],
            ["연구진은 바닷가에 버려진 조개껍데기를 갈아 넣은 벽돌이 일반 벽돌보다 가볍고 단단하다는 사실을 확인하고, 내년부터 산책로 공사에 써 볼 계획이라고 밝혔습니다.",
             "지난주부터 이어진 추위로 강 상류가 얼어붙으면서, 해마다 이맘때 열리던 얼음낚시 축제가 삼 년 만에 예정대로 문을 열 수 있게 됐습니다."]],
    "설명": [["이게 바로 밀물입니다.", "순서는 간단합니다."], ["소금물은 맹물보다 낮은 온도에서 언다.", "반죽은 오래 치댈수록 쫄깃해져요."],
            ["낮에는 바다에서 땅으로 바람이 불고, 밤에는 거꾸로 땅에서 바다로 바람이 붑니다.", "양파를 물에 잠깐 담가 두면 매운 성분이 빠져서 썰 때 눈이 덜 매워요."],
            ["가을이 되어 기온이 내려가면 잎에서 초록빛을 내던 성분이 먼저 사라지고, 그동안 가려져 있던 노란빛과 붉은빛이 드러나면서 단풍이 듭니다.",
             "쌀을 씻은 다음 바로 불에 올리지 말고 삼십 분쯤 물에 불려 두면, 쌀알 속까지 물이 고르게 스며들어서 밥이 훨씬 부드럽고 찰지게 됩니다."]],
    "질문": [["언제 오세요?", "이거 매워요?", "누구세요?", "진짜야?"], ["여기서 시청까지 걸어갈 수 있나요?", "왜 이렇게 일찍 일어났어?", "포장해 드릴까요, 드시고 가실 거예요?"],
            ["어제 보내 드린 자료에서 빠진 부분이 있었는데, 혹시 확인해 보셨어요?", "아이가 처음 배우는 건데 일주일에 몇 번쯤 오는 게 좋을까요?"], []],
    "감탄": [["와, 눈 온다!", "정말 잘됐네요!", "아이, 깜짝이야!", "고마워요!"], ["세상에, 이걸 혼자 다 만들었어요?", "드디어 우리 팀이 이겼어!", "이렇게 맛있는 김치는 처음 먹어 봐요!"],
            ["잃어버린 줄 알았던 반지가 겨울 코트 주머니에서 나왔지 뭐예요!", "비가 그치자마자 무지개가 떴는데, 두 겹이나 되더라고요!"], []],
    "숫자": [["지금 7시야.", "모두 12명입니다."], ["표는 1장에 8,000원이에요.", "회의는 3시 30분에 시작해요.", "우리 집은 9층이에요."],
            ["지난달보다 전기 요금이 15%나 줄어서 48,000원만 냈어요.", "5월 12일 오후 2시에 두 분 예약되셨습니다."],
            ["아침에는 기온이 4도까지 떨어졌다가 낮에는 17도까지 올라가니, 얇은 옷을 2벌쯤 겹쳐 입고 나가시는 게 좋겠습니다.",
             "기차는 9시 40분에 떠나는데 집에서 역까지 35분쯤 걸리니까, 늦어도 8시 50분에는 나가야 표도 찾고 물도 1병 살 수 있어요."]],
    "영어": [["PDF로 주세요.", "TV 좀 꺼 줘."], ["QR 코드가 잘 안 찍히네요.", "그 파일은 클라우드에 올려 뒀어요.", "USB를 어디에 뒀는지 모르겠어."],
            ["와이파이는 잡히는데 앱에 로그인이 안 돼서 데이터로 바꿔서 쓰고 있어요.", "API 문서가 바뀌었으니까 개발팀에 한번 물어보는 게 빠를 거예요."],
            ["GPS가 건물 안에서는 잘 안 잡히니까, 내비게이션이 엉뚱한 길을 알려 주면 일단 큰길로 나온 다음에 다시 켜 보세요.",
             "발표 자료는 PDF로 한 번 저장해 두고, 혹시 몰라서 USB에도 넣어 가면 회의실 PC에서 파일이 안 열려도 당황하지 않을 거예요."]],
}

COMMON = """- 한 줄에 {unit} 하나씩 {n}줄. 줄마다 마침표, 물음표, 느낌표 가운데 하나로 끝낸다. 번호, 따옴표, 괄호, 이모지, 말하는 사람 이름은 쓰지 않는다.
- {length}
- 한국 사람이 평소에 하는 말 그대로 쓴다. 영어를 옮긴 듯한 말, 억지 비유, 뜻이 흐린 문장은 안 된다. 띄어쓰기와 맞춤법을 지킨다.
- 줄마다 첫마디와 말끝을 다르게 한다. 말끝에는 {endings} 같은 것도 섞는다.{punct}
- 실제 회사, 상표, 사람 이름과 정치, 종교, 병 진단, 투자, 폭력, 성, 술, 담배 이야기는 쓰지 않는다.
- {digits}"""
DIGITS_NO = "아라비아 숫자와 로마자는 쓰지 않는다. 수는 「두 번」, 「세 시」처럼 한글로 쓴다."
DIGITS_YES = "문장마다 아라비아 숫자를 한두 개 쓴다. 「3시 20분」, 「15,000원」, 「25%」, 「7층」처럼 단위를 꼭 붙이고, 읽는 방법이 하나로 분명해야 한다. 로마자는 쓰지 않는다."
ENGLISH = "문장마다 대문자 로마자 약어(PDF, USB, QR, GPS, TV, PC, AI, URL, SNS, IT, API, LED, ATM, CCTV, KTX 가운데 주제에 맞는 것)를 하나 넣고, 한글로 적은 외래어(예: 업데이트, 클라우드, 스케줄, 콘텐츠)도 섞는다. 아라비아 숫자는 쓰지 않는다."
SYSTEM = "너는 라디오 드라마와 안내 방송 대본을 오래 써 온 한국인 작가다. 소리 내어 읽었을 때 진짜 사람이 하는 말처럼 들리는 문장만 쓴다. 다른 말 없이 대본만 출력한다."
SHAPES = {
    "뉴스": "지어낸 평범한 소식이다. 실제 기관과 사건은 쓰지 않는다.",
    "설명": "사실에 맞는 내용만 쓴다.",
    "질문": "모든 줄이 물음표로 끝나는 질문이다. 대답은 쓰지 않는다. {kind}",
    "감탄": "모든 줄에 기쁨, 놀람, 고마움, 아쉬움 같은 감정이 담기고 느낌표로 끝난다. 물결표와 느낌표 여러 개는 쓰지 않는다.",
}
QUESTIONS = ["누구, 언제, 어디, 무엇, 왜, 어떻게, 얼마, 몇, 어느, 어떤을 골고루 쓰는 의문문이다.", "네나 아니요로 답하는 의문문이다. 의문사를 쓰지 않는다.",
             "절반은 의문사가 있는 의문문, 절반은 네나 아니요로 답하는 의문문이다.", "「이쪽인가요, 저쪽인가요?」처럼 고르게 하는 의문문과 「그렇죠?」처럼 확인하는 의문문을 섞는다."]

# 드문 소리를 채울 낱말. scripts/sound_coverage.py가 모자란 소리를 알려 주면 여기에 더한다.
SOUND_WORDS = """얘기 얘기하다 얘기꽃 옛얘기 걔 쟤 걔네 쟤네 얘네 하얘지다 뽀얘지다 허예지다 예약 예절 예고 예술 예전 예쁘다 예보 예외 예방 차례 사례 실례 무례 비례 의례 옛날 옛길 예의 예상 예산
    웨딩 웨이터 웹툰 웹사이트 스웨터 스웨이드 궤도 궤짝 꿰매다 꿰다 훼손 훼방 웬일 웬만하다 웬걸 퀘스트 노르웨이 하드웨어 소프트웨어 펌웨어 웨어러블 웨이브 웨하스 뒤꿰매다
    왜냐하면 왜 돼지 돼지고기 괜찮다 괜히 꽤 쾌적하다 쾌활하다 상쾌하다 유쾌하다 불쾌하다 왠지 횃불 통쾌하다 명쾌하다 됐다 안돼요 쇄골 분쇄 인쇄 쐐기 폐쇄 왜가리 꽥꽥 꽹과리
    의사 의자 의논 의견 의미 의외 의심 의지 의무 의류 의뢰 의상 의욕 의젓하다 의아하다 의존 회의 주의 강의 거의 문의 합의 논의 정의 유의
    뷰 인터뷰 리뷰 오션뷰 뷰티 뷰어 컴퓨터 퓨전 퓨즈 튜브 튜닝 튜토리얼 유튜버 스튜 스튜디오 튤립 쇼핑 쇼 토크쇼 쇼윈도 셰프 셰어하우스 휴대폰 휴지 휴가 뮤지컬 뮤직 커뮤니티 메뉴 뉴스 매뉴얼 큐브 큐레이터 바비큐 슈퍼마켓 슈트 티슈 듀엣 스케줄 듀얼
    류머티즘 볼륨 알루미늄 규칙 균형 귤 튀김 튀다 퀴즈 퀴퀴하다 스위치 샌드위치 키위 위로 귀엽다 뒤뜰 쉬다 쥐포 취미 취소 휘파람 휘다 뛰다 뛰어넘다 바퀴 까마귀 사위 추위 더위 가위바위보 귓속말 윗집 뒷마당 쉼표 튕기다 휩쓸다 뒹굴다 윙윙 휠체어
    외투 외출 외삼촌 왼쪽 왼손 외국어 회사 회색 최고 최근 최선 되묻다 된장 괴물 뇌 뇌우 쇠고기 쇠사슬 죄송하다 꾀꼬리 꾀병 쬐다 햇볕을 쬐다 참외 교외 열쇠 뵙다 뵈다 퇴근 퇴원 획 획기적 횡단보도 푀유
    크다 크림 카메라 칼 칼날 칸막이 캄캄하다 커다랗다 컵 켜다 켤레 코끼리 코감기 콩 콧물 콧노래 쿠키 쿨쿨 쿵 키 키다리 킥보드 부엌칼 조카 식칼 스키 비키다 삼키다 시키다 지키다 일으키다 가리키다 엉키다 주머니칼 주걱 캥거루 퀼트 케이크 쿠폰
    빠르다 빨래 빨간색 빵 뺨 뻐꾸기 뻔하다 뼈 뽀얗다 뽑다 뿌듯하다 뿌리 뿔 쁘띠 삐걱거리다 삐치다 예쁘다 바쁘다 기쁘다 나쁘다 오빠 아빠 뺄셈 빼곡하다 뻗다 뾰족하다 뾰로통하다 뿜다 뿌옇다 가쁘다 이쁘장하다 뽐내다 빳빳하다 빠듯하다 빠짐없이
    짜다 짝꿍 짧다 짬뽕 째려보다 쨍쨍 쩔쩔매다 쪼개다 쪽지 쫓다 쫄깃하다 쭈글쭈글 쭉 찌개 찌다 찌푸리다 찍다 찜질방 찜닭 찡그리다 찢다 가짜 진짜 공짜 날짜 살짝 활짝 반짝이다 깜짝 왼쪽 오른쪽 이쪽 저쪽 어쩌면 어쩐지 버찌 팔찌 짭짤하다 쩌렁쩌렁 째깍째깍 쪼르르
    떡볶이 떡국 뚝배기 뚜렷하다 뛰어나다 뜨겁다 뜻 뜻밖에 띠 띄우다 띄어쓰기 때때로 땅콩 또래 똑같다 뚜껑 딱딱하다 땀띠 떼쓰다 메뚜기 뜸하다 깡충깡충 꼬리 꾸준히 끄덕이다 끼니 꽃 꽃다발 꿈 꿀벌 껌 깨 깨끗하다 꿇다 꽉 꾹 꿋꿋하다 까다롭다 껴안다 뺏기다
    쌀 쌍둥이 썰매 쏟다 쑥 쓰다 쓴맛 씨앗 씩씩하다 씹다 쌓다 쏠리다 쏙 싸늘하다 쐬다 바람을 쐬다 씻다 쓰다듬다 눈썹 솜씨 날씨 글씨 아저씨 말씀 쌩쌩 써늘하다 쓸다 쑥스럽다 무릅쓰다 쏘아보다
    꽃병 숫자 옷감 옷장 밭두렁 햇빛 햇볕 빗방울 콧등 팥빙수 낱말 낱개 곧장 맏이 받침 받치다 젓가락 숟가락 돋보기 첫차 첫출근 꽃차 맞춤법 늦추다 갖추다 셋톱박스 꽃향기 핫팩 핫케이크 첫 통화 앞치마 앞쪽 앞자리 옆집 옆자리 접촉 접착제 입춘 압축 답장 답답하다
    톱밥 톱니바퀴 랩톱 컵케이크 팝콘 앱 푸시 알림 집터 입체 밥통 밥풀 십칠 층 압박 집밥 합판 합창 습하다 급하다 곱하기 수첩 접다 겹치다 겹겹이 엽서 단팥빵 학비 국밥 떡볶이 책받침 축축하다 촉촉하다 박쥐 속삭이다 색칠 국립 독립 백 퍼센트 목표 악필 폭포 북쪽 쪽파 막차 역풍
    봄비 밤길 담쟁이 감사 잠깐 점심 참깨 함께 임시 삼촌 감초 침착하다 엄청나다 남쪽 솜털 암탉 감탄 삼키다 콤콤하다 김치 짐칸 침통 힘껏 담뿍 듬뿍 흠뻑 함빡 담백하다 심부름 컴퓨터 점퍼 샴푸 캠핑 캠프 팸플릿 점프 염색 음식 힘쓰다 몸짓 짬짬이 틈틈이 쌈짓돈
    영어 고양이 강아지 송아지 종이 땅콩 콩팥 용품 상품 장판 냉커피 공처럼 청춘 상추 빵빵하다 등뼈 창틀 방탄 동태 탱탱하다 강풍 방패 냉면 승낙 청량하다 공룡 장롱 종로 통로 대통령 병뚜껑 빙판 쫑긋 뻥튀기 땡땡 둥둥 쌩쌩 등산 황토 흥미 향수 훈훈하다 흥얼거리다
    물컵 살코기 칼칼하다 달콤하다 발톱 돌탑 울타리 물통 팔팔 끓다 물풀 술술 불빛 물뿌리개 달빛 칠판 물파스 날카롭다 갈팡질팡 볼펜 출퇴근 일터 빨대 글짓기 설날 별나라 칼날 물난리 난로 신라 권리 편리 연락 진로 물엿 풀잎 알약 서울역 열여섯 솔잎 올여름
    탄탄하다 튼튼하다 판판하다 간판 반팔 촌티 손톱 전통 연탄 안팎 산책 반칙 인천 눈치 손뼉 산뜻하다 단추 큰코다치다 핸드크림 산꼭대기 눈꺼풀 온통 분필 한파 건포도 신품종 연필 안쪽 한쪽 눈빛 신발 문틈""".split("\n")
# 여러 낱말로 된 것은 쉼표 없이 한 줄에 두지 않고 따로 적는다.
SOUND_PHRASES = ["바람을 쐬다", "햇볕을 쬐다", "첫 통화", "앱 푸시 알림", "십칠 층", "백 퍼센트", "팔팔 끓다", "안 돼요", "뵙겠습니다", "얘 좀 봐"]


# scripts/sound_coverage.py로 세어 모자랐던 소리. 이 말이 그대로 들어간 문장을 여러 번 쓰게 한다. 줄 끝의 수는 몇 배로 주문할지다.
FOCUS = """얘기, 얘, 걔, 쟤, 얘네, 걔네, 쟤네, 얘기하다, 옛날얘기, 하던 얘기, 걔한테, 얘가 | 5
웬일, 웬만하면, 웨딩드레스, 꿰매다, 궤도, 스웨터, 웹툰, 훼손되다, 웹사이트, 웨이터, 하드웨어, 꿰다 | 2
왜, 왠지, 괜히, 꽤, 상쾌하다, 유쾌하다, 돼지고기, 횃불, 인쇄, 쇄골, 폐쇄, 안 돼, 됐어요 | 2
의자, 의견, 의미, 의사 선생님, 의외로, 의심하다, 의논하다, 의상, 의지, 의류 | 3
예전, 예약, 예쁘다, 차례, 실례, 예외, 예감, 사례, 예절 | 2
인터뷰, 뷰티, 리뷰, 퓨전, 튜브, 스튜디오, 듀엣, 스케줄, 뮤지컬, 슈퍼, 티슈, 쇼핑, 쇼윈도, 셰프, 셰어하우스, 큐브, 츄러스, 튤립, 바비큐 | 2
첫 칸, 핫케이크, 못 켜다, 몇 킬로, 인터넷 카페, 옷 크기, 꽃 케이크, 첫 키, 옷 칸 | 3
첫 통화, 못 타다, 몇 통, 셋톱박스, 인터넷 통신, 첫 타석, 옷 털다, 꽃 튤립, 햇토마토 | 3
첫 페이지, 핫팩, 못 피하다, 몇 퍼센트, 옷 포장, 뜻풀이, 꽃 피다, 첫 편, 인터넷 펜션 | 3
이름 때문에, 마음 때문에, 땀띠, 처음 뜨다, 그럼 또, 지금 떠나다, 김 때문에, 아침 때 | 3
듬뿍, 흠뻑, 봄비, 담뿍, 점심 빼고, 아침 빵, 처음 빨다, 이름 빼고, 함빡 | 3
앱 켜다, 컵케이크, 웹캠, 집 컴퓨터, 십 킬로, 밥 카레, 랩 칼, 수업 카페 | 3
랩톱, 밥통, 집 텔레비전, 앱 탭, 집 택배, 톱 톱니, 입 터지다, 십 톤, 컵 통 | 3
앱 푸시 알림, 집 평수, 컵 포장, 톱풀, 수업 포스터, 십 퍼센트, 입 피부, 집 풍경 | 2
양쪽, 공짜, 동쪽, 창 쪽, 짱짱하다, 가방 쪽, 중 쪽, 왕짜증 | 3
병뚜껑, 쟁반 뚜껑, 가방 때문에, 세상 떠나가게, 통 뚜껑, 방 뜯다, 상 때문에 | 3
씽씽, 쌩쌩, 용쓰다, 항상 쓰다, 가장 쉽다, 영상 쓰다, 공 쏘다, 통 씻다 | 2
눈뜨다, 잔뜩, 손 떼다, 문 뜯다, 돈 때문에, 산 뜻, 한 뜸 | 2
이틀뿐, 달빛, 불빛, 별빛, 물뿌리개, 말뿐, 오늘 빨래, 겨울 빵 | 2
게임 캐릭터, 크림 케이크, 봄 코트, 암컷, 팀 컬러, 김 칼국수, 솜 커튼 | 3
부엌칼, 식칼, 책 커버, 떡 케이크, 육 킬로, 백 킬로, 딱 켜다, 한국 커피 | 2""".split("\n")


# 두 번째로 세었을 때 모자랐던 소리(ㅒ, ㅞ, ㅢ와 외래어 음절). 번호 1000부터 쓴다. 가운데는 어울리는 갈래, -는 반말만 쓴다는 뜻이다.
FOCUS_MORE = """얘기, 얘기 좀, 그 얘기, 무슨 얘기, 옛날얘기, 얘기하다, 얘기 나누다, 얘기 듣다 | 대화 질문 감탄 상담 | 6
얘, 얘네, 얘는, 얘가, 얘도, 걔, 걔네, 걔는, 걔가, 걔한테, 걔도 | -대화 -질문 -감탄 | 8
웬, 웬일로, 웬만큼, 웬만해서는, 웬만하면, 웨딩홀, 스웨터, 웹툰, 웹사이트, 웨이터, 소프트웨어, 꿰매다, 꿰다, 궤도, 궤짝, 훼방, 훼손되다 | 대화 질문 설명 감탄 | 6
의자, 의견, 의미, 의외로, 의심, 의논하다, 의사, 의지하다, 의욕, 의류, 의무, 의문, 의젓하다, 의상 | 대화 질문 설명 상담 뉴스 감탄 | 6
듀엣, 듀얼 모니터, 슈퍼마켓, 티슈, 이슈, 쇼핑백, 홈쇼핑, 쇼핑, 튜브, 튜닝, 스튜, 뷔페, 퀴즈, 인터뷰, 리뷰, 퓨전 음식, 큐레이터, 뮤지컬 | 대화 질문 설명 감탄 | 4
꽈배기, 횃불, 쇄골, 왜가리, 꽹과리, 쐐기, 쬐다, 쐬다, 휘파람, 뒤뜰, 윗집, 귓속말, 쥐포, 쌍꺼풀, 뺨, 뿔, 찜닭, 뾰족하다, 낚시찌 | 대화 질문 설명 감탄 | 3""".split("\n")


def focus_order(index, per=3):
    """모자란 소리가 든 말 세 개로 문장을 세 개씩 쓰게 한다."""
    groups = []
    for line in FOCUS if index < 1000 else FOCUS_MORE:
        words, *kinds, times = line.split("|")
        groups += [([w.strip() for w in words.split(",")], kinds[0].split() if kinds else ["대화", "대화", "질문", "감탄", "설명", "상담", "안내"])] * int(times)
    rng = random.Random(f"focus:{index}")
    group, kinds = groups[index % len(groups)]
    chosen = rng.sample(group, per)
    category = rng.choice(kinds)
    plain, category = category.startswith("-"), category.lstrip("-")
    speaker = rng.choice([s for s in SPEAKERS[category] if not plain or "반말" in s])
    low, high = rng.choice([(11, 25), (20, 40), (26, 45)])
    scene = (f"아래 말마다 그 말이 그대로 들어간 문장을 세 개씩 써라. 말: {', '.join(chosen)}\n말투는 「{speaker}」이다. 뜻을 풀이하지 말고, 그 말이 저절로 나올 만한 서로 다른 장면을 떠올려 쓴다. "
             "말끝은 문장에 맞게 바꿔도 된다.")
    return write_order(rng, f"f{PROMPT_VERSION}-{index}-{digest(' '.join(chosen))[:6]}", category, speaker, scene, chosen, low, high, False, per * 3,
                       SHAPES.get(category, "").format(kind=QUESTIONS[2]))


def sound_words():
    words = [w for line in SOUND_WORDS for w in line.split()]
    joined = {p for phrase in SOUND_PHRASES for p in phrase.split()}
    return list(dict.fromkeys([w for w in words if w not in joined or len(w) > 2] + SOUND_PHRASES))


def pick(rng, table):
    return rng.choices(list(table), weights=list(table.values()))[0]


def endings_for(category, speaker):
    if "-다로" in speaker or speaker in ("다큐멘터리 해설",):
        return ENDINGS["-다"]
    if "반말" in speaker or "혼잣말" in speaker:
        return ENDINGS["반말"]
    return ENDINGS.get(category, ENDINGS["존댓말"])


def length_text(low, high, multi):
    size = ASK[low]
    if low < 10:
        return f"아주 짧은 말만 쓴다. 한 줄은 {size}이다."
    if multi:
        return f"한 줄에 문장 두세 개를 이어 쓴다. 한 줄은 모두 합쳐 {size}이다. 짧은 줄은 안 된다."
    return f"한 줄은 {size}이다." + (" 까닭, 때, 곳, 조건을 붙여 길게 이어지는 문장을 쓴다. 짧은 줄은 안 된다." if low >= 26 else "")


def examples_for(category, low, rng):
    level = 0 if low < 10 else 1 if low < 20 else 2 if low < 26 else 3
    pool = EXAMPLES[category][level] or EXAMPLES[category][2]
    return rng.sample(pool, min(2, len(pool)))  # 길이가 비슷한 보기만 보여 준다


def write_order(rng, key_, category, speaker, scene, topics, low, high, multi, n, shape):
    ends = endings_for(category, speaker)
    ends = rng.sample(ends, 3)
    digits = DIGITS_YES if category == "숫자" else ENGLISH if category == "영어" else DIGITS_NO
    punct = rng.choice(PUNCT)
    if category in ("질문", "감탄") or category in ("뉴스", "설명", "안내") and punct in PUNCT[4:]:  # 머뭇거리는 말은 대화와 상담에만 시킨다
        punct = PUNCT[1]
    rules = COMMON.format(unit="항목" if multi else "문장", n=n, length=length_text(low, high, multi), endings=", ".join(ends), punct=punct, digits=digits)
    shown = "\n".join(examples_for(category, low, rng))
    prompt = f"{scene}\n{shape}\n\n말투와 길이의 보기(베끼지 않는다)\n{shown}\n\n지킬 것\n{rules}"
    return {"key": key_, "category": category, "speaker": speaker, "topics": topics, "band": [low, high], "multi": multi, "prompt": re.sub(r"\n{3,}", "\n\n", prompt), "max_tokens": 1100}


MARKS = {
    "…": ("말줄임", "- 줄마다 말줄임표(…)를 꼭 한 번 쓴다. 말끝을 흐리거나(「글쎄요, 저도 잘 모르겠는데…」), 말을 꺼내기 전에 머뭇거린다(「저기… 혹시 시간 괜찮으세요?」)."),
    ",": ("쉼표", "- 줄마다 쉼표를 한 번이나 두 번 쓴다. 이음말 뒤, 부르는 말 뒤, 늘어놓는 말 사이처럼 소리 내어 읽을 때 쉬는 자리에 찍는다."),
}


def order(index, version=PROMPT_VERSION, only=None, mark=None, least=None):
    """주문서 하나. 번호와 판이 같으면 언제나 같다. only는 갈래를, mark는 꼭 쓸 구두점을, least는 길이의 아래쪽을 정한다(모자란 것을 채울 때 쓴다)."""
    name = "-".join(filter(None, (f"w{version}", only, mark and MARKS[mark][0], least and f"L{least}", str(index))))
    rng = random.Random(f"{version}:{index}" if name == f"w{version}-{index}" else name)
    category = only or pick(rng, WEIGHTS)
    topic, angle, speaker = rng.choice(TOPICS[category]), rng.choice(ANGLES[category]), rng.choice(SPEAKERS[category])
    low, high, _ = rng.choices(LENGTHS, weights=[l[2] for l in LENGTHS])[0]
    if least:
        low, high = next(l[:2] for l in LENGTHS if l[0] == least)
    elif category in ("설명", "뉴스") and high <= 25:
        low, high = rng.choice([(26, 45), (46, 75)])
    if category in ("감탄", "질문") and low >= 46:
        low, high = 26, 45
    multi = low >= 11 and category != "질문" and rng.random() < (0.35 if low >= 46 else 0.1)
    if multi and low < 26:
        low, high = 20, 40
    n = 14 if high <= 10 else 12 if high <= 45 else 8
    if category in ("대화", "상담"):
        who = "상담원과 고객이 전화로" if category == "상담" else speaker
        scene = f"{who} 주고받는 대사를 써라. 주제는 「{topic}」, 장면은 「{angle}」이다. " + (f"「{speaker}」이 많이 나온다." if category == "상담" else "")
    else:
        scene = f"「{topic}」에 관한 {category if category not in ('숫자', '영어', '질문', '감탄') else '말'} 대본을 써라. 말투는 「{speaker}」, 자리는 「{angle}」이다."
    shape = SHAPES.get(category, "").format(kind=rng.choice(QUESTIONS))
    made = write_order(rng, name, category, speaker, scene, [topic, angle], low, high, multi, n, shape)
    if mark:
        made["prompt"] = made["prompt"].replace("- 실제 회사,", MARKS[mark][1] + "\n- 실제 회사,")
    return made


def sound_order(index, per=5):
    """드문 소리 낱말 다섯 개로 문장을 두 개씩 쓰게 한다. 낱말 목록을 여러 바퀴 돌며 섞는다."""
    words = sound_words()
    rounds = index * per // len(words)
    random.Random(f"sound:{rounds}").shuffle(words)
    start = index * per % len(words)
    chosen = (words + words)[start:start + per]
    rng = random.Random(f"sound:{index}")
    category = rng.choice(["대화", "안내", "상담", "대화", "설명", "질문"] if index < 330 else ["대화", "대화", "설명", "질문", "감탄"])  # 안내와 상담에는 낱말이 겉돈다
    speaker = rng.choice(SPEAKERS[category])
    low, high = rng.choice([(11, 25), (16, 35), (26, 45)])
    scene = (f"낱말마다 그 낱말이 들어간 문장을 두 개씩 써라. 낱말: {', '.join(chosen)}\n말투는 「{speaker}」이다. 낱말의 뜻을 풀이하지 말고, 그 낱말이 저절로 나올 만한 장면을 떠올려 쓴다. "
             "낱말은 문장에 맞게 활용해도 된다. 한 문장에 낱말 하나만 쓴다.")
    return write_order(rng, f"s{PROMPT_VERSION}-{index}-{digest(' '.join(chosen))[:6]}", category, speaker, scene, chosen, low, high, False, per * 2,
                       SHAPES.get(category, "").format(kind=QUESTIONS[2]))


EXTEND = {
    "한 문장": ("""아래 문장마다 앞이나 가운데나 뒤에 까닭, 때, 곳, 조건, 결과를 이어 붙여 더 긴 한 문장으로 고쳐 써라. 문장은 나누지 않고, 「-는데」, 「-니까」, 「-면서」, 「-고」, 「-아서」, 「-면」 같은 이음말로 잇는다.
보기
택배가 아직 안 왔어요. -> 어제 저녁에 도착한다고 문자가 왔는데 아침이 되도록 택배가 안 와서, 혹시 경비실에 맡기셨나 하고 내려가 보는 길이에요.
회의실을 옮겼습니다. -> 삼 층 회의실 냉방기가 고장 나는 바람에, 오늘 오후 회의는 바로 위층에 있는 작은 회의실로 자리를 옮겨서 하기로 했습니다.""", "한 줄에 한 문장이고, 열다섯 어절에서 스물두 어절(한글 50자에서 75자)이다. 한 문장에 새로운 내용이 두 가지쯤 더 들어가야 한다"),
    "두 문장": ("""아래 문장마다 앞이나 뒤에 자연스럽게 이어지는 문장을 하나나 둘 더 붙여, 한 사람이 이어서 하는 말로 만들어라. 원래 문장은 조금 고쳐도 된다.
보기
택배가 아직 안 왔어요. -> 택배가 아직 안 왔어요. 분명히 어제 저녁에 도착한다고 했는데, 혹시 경비실에 맡기셨을까요?
회의실을 옮겼습니다. -> 삼 층 냉방기가 고장 나서 회의실을 옮겼습니다. 한 층 위에 있는 작은 방으로 와 주세요.""", "한 줄에 두 문장이나 세 문장을 이어 쓴다. 한 줄은 모두 열두 어절에서 스무 어절(한글 40자에서 70자)이다"),
    "세 문장": ("""아래 문장마다 앞뒤에 자연스럽게 이어지는 문장을 더 붙여, 한 사람이 이어서 하는 말 세 문장으로 만들어라. 원래 문장은 조금 고쳐도 된다. 세 문장은 같은 일을 두고 하는 말이어야 한다.
보기
택배가 아직 안 왔어요. -> 어제 저녁에 도착한다는 문자를 받았거든요. 그런데 아침이 되도록 택배가 안 왔어요. 경비실에도 없다고 하는데 어디로 갔는지 좀 알아봐 주시겠어요?
회의실을 옮겼습니다. -> 삼 층 냉방기가 어제부터 고장입니다. 그래서 오늘 회의는 사 층 작은 방으로 옮겼습니다. 자료는 미리 책상 위에 올려 두었으니 몸만 오시면 됩니다.""", "한 줄에 세 문장을 이어 쓴다. 한 줄은 모두 열여덟 어절에서 스물다섯 어절(한글 60자에서 85자)이다"),
}
EXTEND_RULES = """
지킬 것
- 문장마다 한 줄씩, 고쳐 쓴 글만 차례대로 {n}줄 쓴다. 번호, 화살표, 따옴표, 괄호, 원래 문장은 쓰지 않는다.
- {length}.
- 말투와 높임은 원래 문장을 따른다. 한국 사람이 평소에 하는 말 그대로 쓰고, 뜻이 앞뒤로 맞아야 한다. 띄어쓰기와 맞춤법을 지킨다.
- 줄마다 덧붙이는 방법과 첫마디를 다르게 한다.
- 실제 회사, 상표, 사람 이름과 정치, 종교, 병 진단, 투자, 폭력, 성, 술, 담배 이야기는 쓰지 않는다.
- {digits}

문장
{items}"""


KINDS = ("한 문장", "두 문장", "한 문장", "세 문장")


def extend_orders(rows, count, per=8):
    """점수가 높은 짧은 문장을 재료로 긴 문장을 쓰게 하는 주문서. 갈래마다 재료를 돌아가며 고르고, 다 쓰면 다른 방식으로 한 번 더 쓴다."""
    pools = {}
    for row in sorted(rows, key=lambda r: digest("extend:" + r["text"])):
        pools.setdefault(row["category"], []).append(row["text"])
    chunks = {c: [texts[i:i + per] for i in range(0, len(texts) - per + 1, per)] for c, texts in sorted(pools.items())}
    orders = []
    for turn in range(max(map(len, chunks.values())) * 2):
        for category, parts in chunks.items():
            if turn >= 2 * len(parts):
                continue
            part = parts[turn % len(parts)]
            kind = KINDS[(turn % len(parts) + turn // len(parts)) % len(KINDS)]
            task, length = EXTEND[kind]
            digits = DIGITS_YES if category == "숫자" else ENGLISH.replace("문장마다", "원래 문장에 있던") if category == "영어" else DIGITS_NO
            prompt = task + "\n" + EXTEND_RULES.format(n=per, length=length, digits=digits, items="\n".join(part))
            orders.append({"key": f"e{EXTEND_VERSION}-{digest(kind + '|'.join(part))[:12]}", "category": category, "speaker": kind, "topics": part, "band": [46, 75], "multi": kind != "한 문장",
                           "prompt": prompt, "max_tokens": 1000})
    return orders[:count]


EXTEND_VERSION = 2


def shown_sentences():
    """주문서에 보기로 적은 문장. 모델이 베꼈는지 볼 때 쓴다."""
    texts = [e for levels in EXAMPLES.values() for level in levels for e in level]
    texts += [part for task, _ in EXTEND.values() for line in task.splitlines() if " -> " in line for part in line.split(" -> ")]
    return [s.strip() for t in texts for s in re.findall(r"[^.?!…]+[.?!…]", t)]


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


BULLET = re.compile(r"^\s*(?:\d+[.)]\s+|[-*•]\s+)")


def lines_of(reply):
    """모델 답에서 문장 줄만 꺼낸다."""
    reply = re.sub(r"<think>.*?</think>", "", reply, flags=re.S)
    out = []
    for line in reply.splitlines():
        line = BULLET.sub("", line).strip().strip("\"“”").strip()
        if line:
            out.append(line)
    return out


def load(path):
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:  # 중간에 끊긴 마지막 줄
            continue
    return rows


FORBIDDEN = re.compile(r"[a-z\u00a1-\u10ff\u1200-\u200f\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff\uff00-\uffef_*#<>\[\]{}|~^=/\\\\@;:]")


class Writer:
    def __init__(self, temperature, top_p, batch):
        import mlx.core as mx
        from mlx_lm import batch_generate, load as load_model
        from mlx_lm.sample_utils import make_sampler
        self.mx, self.generate, self.batch = mx, batch_generate, batch
        self.model, self.tokenizer = load_model(MODEL, revision=REVISION)
        sample, ban = make_sampler(temp=temperature, top_p=top_p), self._ban()
        self.sampler = lambda logprobs: sample(logprobs + ban[:logprobs.shape[-1]])

    def _ban(self):
        """한자, 가나, 로마자 소문자처럼 대본에 쓰지 않을 글자가 든 토큰을 막는다."""
        import numpy as np
        size = self.model.args.text_config["vocab_size"] if hasattr(self.model.args, "text_config") else self.model.args.vocab_size
        ban = np.zeros(size, dtype=np.float32)
        for i in range(size):
            if FORBIDDEN.search(self.tokenizer.decode([i])):
                ban[i] = -1e9
        ban[list(self.tokenizer.eos_token_ids)] = 0
        print(f"막은 토큰 {int((ban < 0).sum())}/{size}", flush=True)
        return self.mx.array(ban)

    def __call__(self, orders, system=SYSTEM):
        ids = [self.tokenizer.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": o["prompt"]}],
                                                  add_generation_prompt=True, enable_thinking=False) for o in orders]
        seed = int(digest(orders[0]["key"])[:8], 16)
        self.mx.random.seed(seed)
        return self.generate(self.model, self.tokenizer, ids, max_tokens=[o["max_tokens"] for o in orders],
                             completion_batch_size=self.batch, prefill_batch_size=min(self.batch, 16), sampler=self.sampler)


def run(orders, path, minutes, batch, temperature, top_p):
    done = {r["key"] for r in load(path)}
    todo = [o for o in orders if o["key"] not in done]
    print(f"{path.name}: 주문 {len(orders)}, 남은 것 {len(todo)}", flush=True)
    if not todo:
        return
    started = time.time()
    writer = Writer(temperature, top_p, batch)
    path.parent.mkdir(parents=True, exist_ok=True)
    step = batch * 2
    begin = time.time()
    for at in range(0, len(todo), step):
        if (time.time() - started) / 60 > minutes:
            print(f"{minutes}분이 지나 멈춘다. 남은 주문 {len(todo) - at}", flush=True)
            break
        part = todo[at:at + step]
        reply = writer(part)
        with path.open("a", encoding="utf-8") as stream:
            for o, text in zip(part, reply.texts):
                row = {k: o[k] for k in ("key", "category", "speaker", "topics", "band", "multi")} | {"reply": text}
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{at + len(part)}/{len(todo)} {time.time() - begin:.0f}s 생성 {reply.stats.generation_tps:.0f} tok/s 메모리 {reply.stats.peak_memory:.0f}GB", flush=True)


SCORE_SYSTEM = "너는 깐깐한 한국어 교정자다. 음성 합성 대본에 넣을 문장을 하나씩 읽고 점수를 매긴다."
# 문장마다 두 가지를 따로 묻고 낮은 쪽을 쓴다. 첫째는 말의 모양, 둘째는 뜻이다.
SCORES = {
    "말": """요즘 한국 사람이 실제로 말하거나 쓸 법한 문장인지 1점에서 5점으로 매겨라. 숫자 하나만 답한다.
5점: 흠잡을 데 없이 자연스러운 요즘 표준어이고, 앞뒤 없이 읽어도 뜻이 통한다.
4점: 조금 딱딱하지만 틀린 데가 없다.
3점: 번역투이거나, 낱말의 짝이나 말끝이 어색하거나, 있어야 할 조사가 빠졌다.
2점: 뜻이 흐리거나, 문장이 중간에 끊겼거나, 묻는 말이 아닌데 물음표를 붙였거나, 맞춤법과 띄어쓰기가 틀렸다.
1점: 말이 안 되거나, 옛 소설이나 성경의 말투, 사투리, 욕설, 성, 폭력, 종교, 정치 이야기다.

보기
어제 산 화분, 벌써 꽃이 폈더라고요. -> 5
네, 맞습니다. -> 5
비가 와서 바닥이 미끄러우니 난간을 꼭 잡아 주세요. -> 5
처리가 끝나면 문자로 알려 드리겠습니다. -> 5
주차장 진입로가 공사 중이므로 다른 길을 이용하시기 바랍니다. -> 4
지금까지의 조치로 화면이 좀 더 안정적으로 나타났나요. -> 3
지속적인 네트워크가 형성되길 바랍니다. -> 3
시스템상 다른 해결 없어요. -> 3
제가 큰 힘이 될게요 되겠습니다. -> 2
곧 연락드리겠습니다? -> 2
고객의 편의를 가장 먼저. -> 2
차량 진입이 어려운 좁은 도로인 만큼 조용히 운전을 부탁드리는 마음입니다. -> 2
그런 모습에서 배울 게 많잖아? -> 2
강물은 결국 다시 바다로 흘러들어 큰 물이 되고. -> 2
칼국수처럼 투명한 설명을 드리겠습니다. -> 1
시간이 될랑 멀었건만 아이들은 거진 다 모여들었다. -> 1
그의 옷갈피서는 가는 모래가 부슬부슬 떨어진다. -> 1
네 발을 금하여 그 길을 밟지 말라. -> 1

문장: """,
    "뜻": """아래 문장을 라디오에서 갑자기 들었다고 하자. 누가 어떤 때에 하는 말인지 바로 떠오르고, 낱말과 앞뒤 내용이 서로 맞는지 1점에서 5점으로 매겨라. 숫자 하나만 답한다.
5점: 장면이 바로 떠오르고 내용이 모두 맞는다.
4점: 흔한 말은 아니지만 뜻이 분명하고 앞뒤가 맞는다.
3점: 무엇을 말하는지 한 번 더 생각해야 한다.
2점: 낱말이 엉뚱하거나, 사실과 다르거나, 앞 문장과 뒤 문장이 이어지지 않는다.
1점: 무슨 말인지 알 수 없다.

보기
기사님이 주소를 잘못 보고 옆 동에 두고 가셨다고 하네요. -> 5
이번 역에서는 왼쪽 문이 열립니다. -> 5
아니, 벌써 다 먹었어? -> 5
소금물은 맹물보다 낮은 온도에서 언다. -> 5
퇴근길에 비가 와서 우산을 하나 새로 샀어요. -> 5
구청에서는 다음 달부터 헌 옷 수거함을 늘리기로 했다. -> 4
그런 점들이 모여서 소중한 순간이 되네요. -> 3
가격대는 이미 확인했으니 마음이 편안합니다. -> 3
장기는 지역마다 규칙이 다릅니다. 여행 가기 전에 관세 규정을 확인하세요. -> 2
귀한 손님은 발견하는 즉시 수거하여 버려 주세요. -> 1
가스가 있는 좌석은 미리 앉으시는 것이 좋습니다. -> 1
바늘 끝에서 상담이 자라나고 있습니다. -> 1

문장: """,
}
SCORE_END = "\n점수:"


class Scorer:
    """문장마다 1-5점의 확률을 보고 기대 점수를 낸다. 지시문은 한 번만 계산해 두고, 토큰 수가 같은 문장끼리 묶는다."""

    def __init__(self, batch):
        import copy
        import mlx.core as mx
        from mlx_lm import load as load_model
        from mlx_lm.models.cache import make_prompt_cache
        self.mx, self.copy, self.batch = mx, copy, batch
        self.model, self.tokenizer = load_model(MODEL, revision=REVISION)
        self.caches = {}
        for name, prompt in SCORES.items():
            whole = self.tokenizer.apply_chat_template([{"role": "system", "content": SCORE_SYSTEM}, {"role": "user", "content": prompt + "@@" + SCORE_END}],
                                                       add_generation_prompt=True, enable_thinking=False, tokenize=False)
            head, self.tail = whole.split("@@")
            self.caches[name] = make_prompt_cache(self.model)
            self.model(mx.array([self._ids(head)]), cache=self.caches[name])
            mx.eval([c.state for c in self.caches[name]])
        self.digits = [self._ids(str(i))[0] for i in range(1, 6)]

    def _ids(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def _spread(self, cache_list, n):
        """미리 계산한 지시문의 상태를 n줄로 늘린다."""
        def grow(x):
            if isinstance(x, (list, tuple)):
                return type(x)(map(grow, x))
            return self.mx.repeat(x, n, axis=0) if isinstance(x, self.mx.array) else x

        out = [self.copy.copy(cache) for cache in cache_list]
        for new, cache in zip(out, cache_list):
            new.state = grow(cache.state)
        return out

    def __call__(self, texts):
        """[글, 말 점수, 뜻 점수]를 묶음마다 내놓는다."""
        mx = self.mx
        ids = {t: self._ids(t + self.tail) for t in texts}
        groups = {}
        for t in texts:
            groups.setdefault(len(ids[t]), []).append(t)
        for length in sorted(groups):
            for at in range(0, len(groups[length]), self.batch):
                part = groups[length][at:at + self.batch]
                columns = []
                for cache in self.caches.values():
                    logits = self.model(mx.array([ids[t] for t in part]), cache=self._spread(cache, len(part)))[:, -1, :]
                    p = mx.softmax(logits[:, mx.array(self.digits)].astype(mx.float32), axis=-1)
                    columns.append((p * mx.arange(1, 6)).sum(-1))
                mx.eval(columns)
                yield [[t, *(round(float(x), 2) for x in xs)] for t, *xs in zip(part, *(c.tolist() for c in columns))]


def score(texts, path, minutes, batch):
    done = {row[0] for r in load(path) for row in r["scores"]}
    todo = [t for t in dict.fromkeys(texts) if t not in done]
    print(f"{path.name}: 문장 {len(texts)}, 남은 것 {len(todo)}", flush=True)
    if not todo:
        return
    begin, scorer, count = time.time(), Scorer(batch), 0
    with path.open("a", encoding="utf-8") as stream:
        for scores in scorer(todo):
            stream.write(json.dumps({"scores": scores}, ensure_ascii=False) + "\n")
            stream.flush()
            if count // 5000 != (count + len(scores)) // 5000:
                print(f"{count + len(scores)}/{len(todo)} {time.time() - begin:.0f}s", flush=True)
            count += len(scores)
            if (time.time() - begin) / 60 > minutes:
                print(f"{minutes}분이 지나 멈춘다. 남은 문장 {len(todo) - count}", flush=True)
                return
    print(f"{count}개를 {time.time() - begin:.0f}초에 매겼다", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["write", "extend", "sounds", "focus", "score", "show"])
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=20, help="주문 수(문장 수가 아니다)")
    parser.add_argument("--only", choices=list(WEIGHTS), help="write: 이 갈래만 주문한다")
    parser.add_argument("--least", type=int, choices=[l[0] for l in LENGTHS], help="write: 길이 묶음을 정한다(가장 짧은 음절 수로 적는다)")
    parser.add_argument("--mark", choices=["…", ","], help="write: 줄마다 이 구두점을 쓰게 한다")
    parser.add_argument("--minutes", type=float, default=22)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.92)
    parser.add_argument("--out", default=None)
    a = parser.parse_args()
    if a.mode == "show":
        for i in range(a.start, a.start + a.count):
            print(order(i)["prompt"], "\n" + "=" * 40)
    elif a.mode == "write":
        run([order(i, only=a.only, mark=a.mark, least=a.least) for i in range(a.start, a.start + a.count)], RAW / (a.out or "llm.jsonl"), a.minutes, a.batch, a.temperature, a.top_p)
    elif a.mode == "extend":
        from sentences_build import good_short_rows
        run(extend_orders(good_short_rows(), a.count), RAW / (a.out or "llm-long.jsonl"), a.minutes, a.batch, a.temperature, a.top_p)
    elif a.mode == "focus":
        run([focus_order(i) for i in range(a.start, a.start + a.count)], RAW / (a.out or "focus.jsonl"), a.minutes, a.batch, a.temperature, a.top_p)
    elif a.mode == "sounds":
        run([sound_order(i) for i in range(a.start, a.start + a.count)], RAW / (a.out or "sounds.jsonl"), a.minutes, a.batch, a.temperature, a.top_p)
    else:
        from sentences_build import candidates_to_score  # 규칙으로 먼저 거른 문장만 읽힌다
        score(candidates_to_score(), RAW / (a.out or "scores.jsonl"), a.minutes, a.batch)


if __name__ == "__main__":
    main()
