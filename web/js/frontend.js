// 한국어 글을 모델이 읽는 토큰으로 바꾼다. src/tiny_ko_tts의 normalize.py, g2p.py, text.py, onnx_infer.py(문장 나누기)를 옮긴 것이다.
//
//     import { phonemize } from "./frontend.js";
//     const { ids, stress, spoken, pronounced } = phonemize("예약은 12월 27일 오후 3시입니다.");
//
// 정규식과 사전은 파이썬 코드에서 뽑은 tables.js를 쓴다. 규칙을 고치면 두 쪽을 함께 고치고 scripts/web_parity.py로 견준다.
// 규칙과 사전의 일부는 공개된 코드(Apache-2.0)를 고쳐 쓴 것이다. 출처는 https://github.com/HC-kang/tiny-ko-tts 의 README "만든 방법"에 있다.
import T from "./tables.js";

const N = T.normalize, G = T.g2p, X = T.text;

// ── 파이썬 정규식을 자바스크립트로 ───────────────────────────

/** 파이썬 re의 문법을 u 플래그 정규식으로 바꾼다. \w는 한글을 포함하고, 필요 없는 역슬래시는 u 플래그에서 오류라서 뺀다. */
function convert(source) {
  let out = "", inside = false;
  for (let i = 0; i < source.length; i++) {
    const c = source[i];
    if (c === "\\") {
      const n = source[++i];
      if (n === "w") out += inside ? "\\p{L}\\p{N}_" : "[\\p{L}\\p{N}_]";
      else if (/[dDsSbBntu1-9^$\\.*+?()[\]{}|/]/.test(n) || (n === "-" && inside)) out += "\\" + n;
      else out += n;
    } else if (inside) {
      if (c === "]") inside = false;
      out += c;
    } else if (c === "[") {
      inside = true;
      out += c;
      if (source[i + 1] === "^") out += source[++i];
    } else if (c === "{" && !/^\{\d+(,\d*)?\}/.test(source.slice(i))) out += "\\{";
    else if (source.startsWith("(?P<", i)) { out += "(?<"; i += 3; }
    else out += c;
  }
  return out;
}

class Pattern {
  constructor(source, flags = "") {
    const js = convert(source);
    this.all = new RegExp(js, "gu" + flags);
    this.here = new RegExp(js, "yu" + flags);
    this.any = new RegExp(js, "u" + flags);
  }
  sub(s, to) {
    if (typeof to === "string") return s.replace(this.all, to);
    return s.replace(this.all, (...a) => {
      if (typeof a.at(-1) === "object") a.pop();
      a.input = a.pop();
      a.index = a.pop();
      a.end = a.index + a[0].length;
      return to(a);
    });
  }
  match(s, at = 0) { this.here.lastIndex = at; return done(this.here.exec(s)); }
  search(s) { return done(this.any.exec(s)); }
  *each(s) { for (const m of s.matchAll(this.all)) yield done(m); }
}
const done = (m) => { if (m) m.end = m.index + m[0].length; return m; };
const made = new Map();
const pattern = (source, flags = "") => {
  const key = flags + "/" + source;
  if (!made.has(key)) made.set(key, new Pattern(source, flags));
  return made.get(key);
};
const r = (strings, ...values) => pattern(String.raw(strings, ...values));
const from = (t) => pattern(t.re, t.flags);

// ── 수 읽기 ────────────────────────────────────────────

const { DIGITS, NATIVE_ONES, NATIVE_TENS, COUNTERS, UNITS, CURRENCY, NUM, LETTERS, ACRONYMS, LOANWORDS, LEADS } = N;
const COUNTER = N.COUNTER, NOT_COUNTER = N.NOT_COUNTER, UNIT_WORDS = N.UNIT, SPACED = N.SPACED;
const FIXED = N.FIXED.map(([p, v]) => [from(p), v]);
const CODE = from(N.CODE);
const SPELL = N.SPELL.map(([p, v]) => [from(p), v]);
const has = (table, key) => Object.hasOwn(table, key);

const digits = (s) => [...s].map((c) => DIGITS[+c]).join("");
const phone = (s) => [...s].map((c) => (c === "0" ? "공" : DIGITS[+c])).join("");

function sino(num) {
  const d = String(num).replaceAll(",", "").replace(/^0+/, "");
  if (!d) return "영";
  if (d.length > 16) return digits(d);
  const groups = [];
  for (let i = d.length; i > 0; i -= 4) groups.push(d.slice(Math.max(0, i - 4), i));
  const parts = [];
  for (let g = groups.length - 1; g >= 0; g--) {
    let out = "";
    [...groups[g]].forEach((c, i) => {
      const n = +c, pos = groups[g].length - 1 - i;
      if (n) out += (n > 1 || !pos ? DIGITS[n] : "") + ["", "십", "백", "천"][pos];
    });
    if (out) parts.push((g === 1 && out === "일" ? "" : out) + ["", "만", "억", "조"][g]);
  }
  return parts.join(" ");
}

const native = (n) => (n === 20 ? "스무" : NATIVE_TENS[Math.floor(n / 10)] + NATIVE_ONES[n % 10]);

function readNumber(s) {
  const clean = s.replaceAll(",", ""), dot = clean.indexOf(".");
  const whole = dot < 0 ? clean : clean.slice(0, dot), frac = dot < 0 ? "" : clean.slice(dot + 1);
  const out = whole.length > 1 && whole[0] === "0" ? phone(whole) : sino(whole);
  return frac ? `${out} 점 ${digits(frac)}` : out;
}

function count(num, unit) {
  if (num.includes(".")) return `${readNumber(num)} ${unit}`;
  const plain = num.replaceAll(",", ""), n = Number(plain);
  if (n >= 1 && n <= COUNTERS[unit] && !(unit === "대" && n % 10 === 0)) return unit === "번째" && n === 1 ? "첫 번째" : `${native(n)} ${unit}`;
  const last = +plain.slice(-2);
  if (n > 100 && last >= 1 && last <= 9 && COUNTERS[unit] === 99) return `${sino(plain.slice(0, -1) + "0")}${NATIVE_ONES[last]} ${unit}`;
  return `${sino(plain)}${unit === "대" && n < 100 ? "" : " "}${unit}`;
}

const month = (m) => ({ 6: "유", 10: "시" }[+m] || sino(m)) + "월";
const monthDay = (m, d) => `${month(m)} ${sino(d)}일`;

function slash(m) {
  const a = +m[1], b = +m[2];
  if (a >= 1 && a <= 12 && b >= 1 && b <= 31 && (b >= 13 || a > b || m[3])) return monthDay(m[1], m[2]) + (m[3] || "");
  const unit = r`(?:정|알|포|컵|개|병|잔|통|모|쪽|스푼|큰술|작은술|숟가락|인분|봉지|시간|캡슐)`.match(m.input, m.end);
  return `${sino(m[2])} 분의 ${sino(m[1])}` + (unit ? " " : "");
}

function clock(m) {
  const h = +m[1], mm = +m[2];
  if (h > 24 || mm > 59) return `${sino(m[1])} 대 ${sino(m[2])}`;
  let out = h ? count(String(h), "시") : "영 시";
  if (mm) out += ` ${sino(m[2])} 분`;
  if (m[3] && +m[3]) out += ` ${sino(m[3])} 초`;
  return out;
}

function about(m) {
  const a = +m[1], b = +m[2], unit = m[3];
  if (b !== a + 1) return m[0];
  if (has(COUNTERS, unit)) return ["", "한두", "두세", "서너", "네다섯", "대여섯", "예닐곱", "일고여덟", "여덟아홉"][a] + " " + unit;
  return ["", "일이", "이삼", "삼사", "사오", "오륙", "육칠", "칠팔", "팔구"][a] + (unit === "일" ? "" : " ") + unit;
}

function range(m) {
  const unit = m[3] || "";
  return Number(m[1].replaceAll(",", "")) >= Number(m[2].replaceAll(",", "")) ? m[0] : `${m[1]}${unit}에서 ${m[2]}${unit}`;
}

const hyphen = (m) => `${sino(m[1])} ${+m[1] <= 20 && +m[2] <= 20 ? "대" : "다시"} ${sino(m[2])}`;
const big = (m) => (m[1] === "1" && "십백천만".includes(m[2][0]) ? "" : readNumber(m[1])) + m[2];
const beforeBeon = (m) => (r`번(?!호)`.match(m.input, m.end) ? " " : "");
const phoneGroups = (m) => m.slice(1).filter(Boolean).map(phone).join(" ") + beforeBeon(m);

function code(m) {
  if (m[2].replace(/\D/g, "").length < 3) return m[0];
  const head = m[2].match(/^[A-Za-z]*/)[0], groups = m[2].match(/\d+/g);
  return m[1] + [...(head ? [head] : []), ...groups.map(phone)].join(" ") + beforeBeon(m);
}

function expandNumbers(s) {
  const sub = (p, to) => { s = p.sub(s, to); };
  for (const [p, value] of FIXED) sub(p, () => value);
  sub(r`(?<=\d)\s*[·‧ㆍ]\s*(?=\d)`, "·");
  sub(r`(?<!\d)(?:3·1|4·3|4·19|5·16|5·18|6·10|6·25|6·29|8·15|9·11)(?!\d)`, (m) => phone(m[0].replaceAll("·", "")));
  for (const [day, value] of [["12·12", "십이십이"], ["10·26", "십이육"], ["12·3", "십이삼"]]) sub(r`(?<!\d)${day}(?!\d)(?=\s?(?:사태|사건|군사|쿠데타|비상))`, value);
  sub(r`(\d\s?[십백천]?[만억조])(?=\d)`, "$1 ");
  sub(r`(\d\s?(?:박|일|인|층|학년|시간|시|분|년|월|동|호|주|회|개월))(?=\d)`, "$1 ");
  sub(r`(?<=\d시)반(?![가-힣])`, " 반");
  sub(r`(?<![A-Za-z0-9])B(\d)\s?(?:층|F)(?![A-Za-z])`, "지하 $1층");
  sub(r`(?<![가-힣])([월화수목금토일])(?:요일)?\s?[~-]\s?([월화수목금토일])(?:요일)?(?![가-힣])`, "$1요일에서 $2요일");
  sub(r`(?<![가-힣\d])([월화수목금토일](?:·[월화수목금토일])+)(?:요일)?(?![가-힣])`, (m) => m[1].split("·").map((d) => d + "요일").join(", "));
  sub(r`(?<![가-힣\d])(?<!\d )([월화수목금토일])(?=·\s?공휴일|\s\d{1,2}:\d{2})`, "$1요일");
  sub(r`(\d{1,2}:\d{2})\s?[-–]\s?(?=\d{1,2}:\d{2})`, "$1~");
  sub(r`(?<![A-Za-z0-9])B(\d)(?=\s?(?:주차장|로비|식당|매장))`, "지하 $1층");
  sub(r`(?<![A-Za-z])[Rr][Hh]\s?\(?([+-])\)?`, (m) => "알에이치 " + (m[1] === "+" ? "양성" : "음성"));
  sub(r`\(\s?[*#]\s?\)`, "");
  sub(r`원/(?=달러|엔|유로|위안)`, "원 ");
  sub(r`(?<![\d.])(3\.1(?=절|\s*운동)|4\.19(?=\s*혁명)|5\.18(?=\s*(?:민주|광주))|6\.25(?=\s*(?:전쟁|사변|때|참전))|8\.15(?=\s*(?:광복|해방)))`, (m) => digits(m[1].replaceAll(".", "")));
  sub(r`(?<![A-Za-z])(?:No\.|NO\.|№)\s*(\d+)`, (m) => "넘버 " + (m[1] === "1" ? "원" : sino(m[1])));
  sub(r`(?<![A-Za-z])pp?\.\s*(\d+)`, "$1페이지");
  sub(r`(\d)\s?p(?![A-Za-z])`, "$1 피");
  // 오전, 오후
  sub(r`(?<![A-Za-z])([AaPp])\.?[Mm]\.?\s*(?=\d)`, (m) => ("Aa".includes(m[1]) ? "오전 " : "오후 "));
  sub(r`(\d{1,2}(?::\d{2}){0,2})\s*([AaPp])\.?[Mm]\.?(?![A-Za-z])`, (m) => ("Aa".includes(m[2]) ? "오전 " : "오후 ") + m[1] + (m[1].includes(":") ? "" : "시"));
  // 날짜
  sub(r`(\d\s*일|\d[./-]\d{1,2}\.?)\s*\(\s*([월화수목금토일])(?:요일)?\s*\)`, "$1 $2요일");
  sub(r`(?<!\d)(\d{4})\s?[-./]\s?(\d{1,2})\s?[-./]\s?(\d{1,2})(?!\d)\.?(?=\D|$)`, (m) => (+m[2] >= 1 && +m[2] <= 12 && +m[3] >= 1 && +m[3] <= 31 ? `${sino(m[1])}년 ${monthDay(m[2], m[3])}` : m[0]));
  sub(r`(?<![\d.])((?:19|20)\d{2})\.(0[1-9]|1[0-2])(?![\d.])`, (m) => `${sino(m[1])}년 ${month(m[2])}`);
  sub(r`(?<![\d.])(1[0-2]|0?[1-9])\.(3[01]|[12]\d|0?[1-9])\.?(?= [월화수목금토일]요일)`, (m) => monthDay(m[1], m[2]));
  // 전화번호와 번호
  sub(r`(?<![A-Za-z0-9])\+82[- ]?\(?0?\)?(\d{1,2})[- ](\d{3,4})[- ](\d{4})(?!\d)`, (m) => "플러스 팔이 " + phoneGroups(m));
  sub(r`(?<![A-Za-z0-9-])\(?(0\d{1,3})(?:[- .]|\)[- ]?)(\d{3,4})[- .](\d{4})(?![A-Za-z0-9-])`, phoneGroups);
  sub(r`(?<![A-Za-z0-9-])(1\d{3})-(\d{4})(?![A-Za-z0-9-])`, phoneGroups);
  sub(r`(?<![A-Za-z0-9.,-])(01\d|02)(\d{3,4})(\d{4})(?![\d,.-]*\d)`, phoneGroups);
  sub(r`(?<![A-Za-z0-9.,-])(1[568]\d\d)(\d{4})(?![\d,.-]*\d)(?!\s*[가-힣]?(?:원|명|개|달러))`, phoneGroups);
  sub(CODE, code);
  sub(r`(?<![\d,.-])(11[0-9]|182|1330|1345|1339|1355|1366)(?=번|에\s|으로\s*(?:전화|신고)|\s*(?:신고|구급|상담\s*전화|콜센터))`, phoneGroups);
  sub(r`(?<![\w,.-])(112|114|119)(?=$|[.,!?\s]|[로를가은는과와나])(?!\s*(?:원|명|개|건|번|대|회|분|초|년|월|일|점|층|호|곳|세|위|만|억))`, (m) => phone(m[1]));
  sub(r`(?<![\w.-])\d{2,}(?:-\d{2,}){2,}(?![\d-])`, (m) => m[0].split("-").map(phone).join(" "));
  sub(r`(?<![A-Za-z0-9])([A-Za-z]{1,4})-(\d{4,})(?!\d)`, (m) => `${m[1]} ${phone(m[2])}`);
  // 혈압
  sub(r`(?<![\d./-])(\d{2,3})\s?/\s?(\d{2,3})(?=\s*(?:mmHg|mmhg|수은주))`, (m) => `${sino(m[1])}에 ${m[2]}`);
  sub(r`(혈압[^\d.?!]{0,16})(\d{2,3})\s?[/-]\s?(\d{2,3})(?![\d/-])`, (m) => `${m[1]}${sino(m[2])}에 ${sino(m[3])}`);
  // 버전, 시각, 비율, 분수
  sub(pattern(String.raw`(?<![A-Za-z0-9.])(?:v|ver\.?\s?|version\s)(?=\d)`, "i"), "버전 ");
  sub(r`(?<![\d.])\d+(?:\.\d+){2,}(?!\d)`, (m) => m[0].split(".").map(sino).join(" 점 "));
  sub(r`((?:비율|배율|비|스코어|경쟁률)(?:은|는|이|가|을|를)?\s*)(\d{1,4})\s*[:-]\s*(\d{1,4})(?!\d)`, (m) => `${m[1]}${sino(m[2])} 대 ${sino(m[3])}`);
  sub(r`(?<!\d)(\d{1,2}):(\d{2})(?::(\d{2}))?(?![\d:])`, clock);
  sub(r`(?<!\d)1\s?:\s?1(?!\d)`, "일대일");
  sub(r`(?<!\d)(\d{1,5})\s?:\s?(\d{1,5})(?![\d:])`, (m) => `${sino(m[1])} 대 ${sino(m[2])}`);
  sub(r`(?<!\d)([1-4])\s?/\s?4\s?분기`, (m) => `${sino(m[1])}사분기`);
  sub(r`(?<![\d/])(\d{1,3})/(\d{1,3})( [월화수목금토일]요일)?(?![\d/])`, slash);
  // 점수와 번지
  sub(r`(?<![\d-])(\d{1,4})-(\d{1,4})(?=\s?번지)`, (m) => `${sino(m[1])} 다시 ${sino(m[2])}`);
  sub(r`(?<![\d-])(\d{1,3})\s?-\s?(\d{1,3})(?=(?:으?로)?\s*(?:승|패|이[겼기긴]|졌|역전|앞[서섰]|비[겼기긴]|무승부|완승|완패))`, (m) => `${sino(m[1])} 대 ${sino(m[2])}`);
  sub(r`((?:[동리가읍면]|[가-힣]로|[가-힣\d]길|번지)\s?)(산\s?)?(\d{1,4})-(\d{1,4})(?![\d-])`, (m) => `${m[1]}${m[2] || ""}${sino(m[3])} 다시 ${sino(m[4])}`);
  // 셈
  sub(r`(?<![\d+])1\s*\+\s*1(?!\d)`, "원 플러스 원");
  sub(r`(?<![\d+])2\s*\+\s*1(?=\s*(?:행사|이벤트|상품|할인|제품|증정|구성))`, "투 플러스 원");
  sub(r`(?<=\d)\s*\+\s*(?=\d)`, " 더하기 ");
  sub(r`(?<=\d)\s*[×x✕]\s*(?=\d)`, " 곱하기 ");
  sub(r`(?<=\d)\s*÷\s*(?=\d)`, " 나누기 ");
  // 영문자에 붙은 수
  sub(r`(?<=[A-Za-z])-?(\d+(?:\.\d+)?)(?![\d,])([A-Za-z])?`, (m) => ` ${readNumber(m[1])}` + (m[2] ? ` ${m[2]}` : ""));
  // 범위
  sub(r`(월\s?)(\d{1,2})\s?[~-]\s?(\d{1,2})\s?일`, (m) => `${m[1]}${sino(m[2])}일에서 ${sino(m[3])}일`);
  sub(r`(?<![\d월.,년/-])(?<!월 )([1-8])\s?[~-]\s?([2-9])\s?(${NOT_COUNTER}(?:개|명|시간|가지|마리|잔|병|권|장|달|곳|배|사람|군데|차례|건|편|컵|통|알|정|포|캡슐|방울|스푼)|개월|일(?!\s?(?:차|까지|부터|\())|주(?!차)|년(?!차|도|생|대)|분(?!기)|초|회(?!차)|인분)`, about);
  sub(r`((?:하루|하루에|매일|최대|최소|마다|에|주|월|씩)\s)([1-8])\s?[~-]\s?([2-9])\s?번(?!\s?(?:문제|문항|출구|창구|버튼|진료))`, (m) => {
    if (+m[3] !== +m[2] + 1) return m[0];
    let said = about([m[0], m[2], m[3], "회"]);
    for (const [a, b] of [["일이", "한두"], ["이삼", "두세"], ["삼사", "서너"], ["사오", "네다섯"], ["오륙", "대여섯"], ["회", "번"]]) said = said.replaceAll(a, b);
    return m[1] + said;
  });
  sub(r`(${NUM})\s*[-~–]\s*(${NUM})\s*(${NOT_COUNTER}(?:${COUNTER}))?`, range);
  sub(r`(?<=[시분초일월년층위호%원도명개만억천세])\s?-\s?(?=\d)`, "~");
  sub(r`(?<![\d-])(\d{1,4})-(\d{1,4})(?![\d-])`, hyphen);
  sub(r`(?<![\w가-힣)])[-−]\s?(?=\d)`, "마이너스 ");
  sub(r`(?<![\w가-힣)])\+\s?(?=\d)`, "플러스 ");
  sub(r`±\s?(?=\d)`, "플러스마이너스 ");
  // 단위
  sub(r`(${NUM})\s*(?:km/h|㎞/h|kph|KM/H)`, (m) => `시속 ${readNumber(m[1])} 킬로미터`);
  sub(r`(${NUM})\s*m/s(?![A-Za-z])`, (m) => `초속 ${readNumber(m[1])} 미터`);
  sub(r`([₩$€¥£])\s*(${NUM})\s*([십백천만억조]*)`, (m) => `${readNumber(m[2])}${m[3]} ${CURRENCY[m[1]]}`);
  sub(r`(?<!\d)(\d{1,2})\s*월(?!드)`, (m) => (+m[1] ? month(m[1]) : "영월"));
  sub(r`(?<![가-힣])제\s*(${NUM})`, (m) => `제${readNumber(m[1])} `);
  sub(r`(${NUM})\s?(?=여\s?(?:명|개|년|곳|건|가지|일|원|만|차례|대|종|분|시간|권|편|마리|회|억|점|평|장|미터|킬로))`, (m) => readNumber(m[1]));
  // 셀 수 있는 번
  sub(r`((?:하루|하루에|일주일에|한 달에|일 년에|매일|최대|최소|벌써|총|[가-힣\d]마다|매주|매달|매월|매년|주|월|연|(?:일|주|주일|개월|달|년|시간|분)(?:에|간|동안)|적어도|모두|지금까지|[가-힣]씩)\s)(\d{1,2})\s*번(?!\s?(?:째|호|버스|출구|창구|버튼|진료|방|국도|환자|고객|손님|검사실))`, (m) => `${m[1]}${+m[2] ? native(+m[2]) : m[2] === "0" ? "영" : ""} 번`);
  sub(r`(?<!\d)([1-9]\d?)\s*번(?=\s(?:드[시세셔셨]|호출|규칙적|꾸준히|복용|먹[어으었는]|맞[으았는고]|바르|발라|발랐|넣[으어었]|투여|접종|재[고세시어]|측정|갈아|뿌[리려]|양치|소독하|소독해|방문하|오[셔시]|전화드|전화했|토[하했]))`, (m) => `${native(+m[1])} 번`);
  sub(r`(?<!\d)([1-9]\d?)\s*번(?=\s(?:접[어으은고]|반복|흔들|두드[리려]|저어|젓[고는]|씹[어으고]|클릭|시도|울[리려]|헹[구궈]|깜[빡박]|나[눠누]어?\s|되풀이|들이마시|꾹))`, (m) => `${native(+m[1])} 번`);
  sub(r`(?<!\d)([1-9]\d?)\s*번(?=\s?(?:이나|씩|이상|더 |연속|만에|넘게))`, (m) => `${native(+m[1])} 번`);
  sub(r`(${NUM})\s*${NOT_COUNTER}(${COUNTER})`, (m) => count(m[1], m[2]));
  sub(r`(${NUM})\s*(${UNIT_WORDS})(?![A-Za-z])`, (m) => `${readNumber(m[1])} ${UNITS[m[2]]}`);
  sub(r`(?<![\d.,])(${NUM})\s*([십백천]?[만억조]+|[십백천])\s*(?=(?:원|달러|엔|유로|위안|명|개|대|톤|건|주|회|권|부|배|평|가구|세대|달러)(?!도))`, (m) => big(m) + " ");
  sub(r`(?<![\d.,])(${NUM})\s?([십백천]?[만억조]+|[십백천])(?!천|주|장|식)`, big);
  sub(r`(${NUM})\s?(${SPACED})`, (m) => `${readNumber(m[1])} ${m[2]}`);
  sub(r`${NUM}`, (m) => readNumber(m[0]));
  return s;
}

// ── 영어 ───────────────────────────────────────────────

const isHangul = (c) => c >= "가" && c <= "힣";
const codaNumber = (c) => (isHangul(c) ? (c.charCodeAt(0) - 0xac00) % 28 : 0);
const shift = (c, by) => String.fromCharCode(c.charCodeAt(0) + by);
const letters = (word) => [...word.toUpperCase()].map((c) => LETTERS[c]).join("");

function known(word) {
  const upper = word.toUpperCase(), lower = word.toLowerCase();
  if (word.length === 1 && word === upper) return LETTERS[upper];
  if (word === upper && has(ACRONYMS, upper)) return ACRONYMS[upper];
  if (has(LOANWORDS, lower)) return LOANWORDS[lower];
  if (has(ACRONYMS, upper)) return ACRONYMS[upper];
  const loan = (w) => (has(LOANWORDS, w) ? LOANWORDS[w] : "");
  if (lower.length > 3 && lower.endsWith("s")) {
    const base = loan(lower.slice(0, -1)) || (lower.endsWith("es") ? loan(lower.slice(0, -2)) : "");
    if (base) {
      const end = base.at(-1), last = end.normalize("NFD").at(-1);
      if ("스즈츠치쉬시지트".includes(end)) return "스즈츠".includes(end) ? base : end === "트" ? base.slice(0, -1) + "츠" : base + "즈";
      return base + ("\u11a8\u11b8\u11ba".includes(last) || "크프".includes(end) ? "스" : "즈");
    }
  }
  return word === upper && word.length <= 5 ? letters(word) : null;
}

/** 사전에 없는 영어 낱말을 철자 규칙으로 한글에 옮긴다. */
function spell(word) {
  const low = word.toLowerCase(), sounds = [];
  for (let i = 0; i < low.length;) {
    let found = false;
    for (const [p, value] of SPELL) {
      const m = p.match(low, i);
      if (!m) continue;
      found = true;
      if (value === "\\1") i += 1;
      else { sounds.push(...value); i = m.end; }
      break;
    }
    if (!found) i += 1;
  }
  const out = [], last = () => out[out.length - 1], put = (c) => { out[out.length - 1] = c; };
  const vowel = (k) => (k < sounds.length && isHangul(sounds[k]) && sounds[k] !== "쉬" ? sounds[k] : null);
  const compose = (lead, body) => String.fromCharCode(0xac00 + LEADS.indexOf(lead) * 588 + ((body.charCodeAt(0) - 0xac00) % 588));
  for (let k = 0; k < sounds.length; k++) {
    const c = sounds[k], after = vowel(k + 1);
    if (vowel(k)) out.push(c);
    else if (c === "쉬") {
      const table = { 아: "샤", 애: "섀", 에: "셰", 이: "시", 오: "쇼", 우: "슈", 유: "슈", 어: "셔" };
      if (after && has(table, after)) { out.push(table[after]); k += 1; }
      else out.push(k + 1 === sounds.length ? "시" : "슈");
    } else if (after) {
      const lead = { r: "ㄹ", f: "ㅍ" }[c] || c;
      if (lead === "ㅇ") {
        if (out.length && !codaNumber(last())) put(shift(last(), 21));
        out.push(after);
      } else {
        if (c === "ㄹ" && out.length && !codaNumber(last())) put(shift(last(), 8));
        let body = after;
        if ("ㅈㅊ".includes(lead)) body = { 야: "아", 여: "어", 요: "오", 유: "우", 예: "에", 연: "언", 얼: "얼" }[after] || after;
        else if (lead !== "ㅅ" && after === "유" && lead === "ㄹ") body = "우";
        out.push(compose(lead, body));
      }
      k += 1;
    } else {
      const open = out.length > 0 && !codaNumber(last());
      const short = open && "\u1162\u1166\u1175\u1165\u1161\u1169\u116d".includes(last().normalize("NFD")[1]) && (k < 2 || sounds[k - 1] !== "이" || !"에아오".includes(sounds[k - 2]));
      const nasal = { ㅁ: 16, ㄴ: 4, ㅇ: 21, ㄹ: 8 }[c], stop = { ㅋ: 1, ㅍ: 17, ㅌ: 19 }[c], final = k + 1 === sounds.length;
      if (nasal && open) put(shift(last(), nasal));
      else if (stop && short && (final || !"ㄹrㅅ".includes(sounds[k + 1]) || (k + 2 === sounds.length && sounds[k + 1] === "ㅅ"))) put(shift(last(), stop));
      else if (c === "ㄱ" && short && !final && sounds[k + 1] === "ㅅ") put(shift(last(), 1));
      else if (c === "r") { if (!out.length || !final) out.push("르"); }
      else if (nasal || c === "f" || LEADS.includes(c)) out.push(compose({ ㅇ: "ㄴ", f: "ㅍ" }[c] || c, "ㅈㅊ".includes(c) && final ? "이" : "으"));
    }
  }
  return out.join("");
}

function englishWord(word) {
  const got = known(word);
  if (got) return got;
  const parts = word.match(/[A-Z]+(?![a-z])|[A-Z]?[a-z]+/g) || [];
  if (parts.length > 1 && parts.every(known)) return parts.map(known).join(" ");
  return (parts.length > 1 ? parts : [word]).map((part) => known(part) || (/[aeiouy]/i.test(part) ? spell(part) || letters(part) : letters(part))).join(" ");
}

function expandEnglish(s) {
  s = r`(?<![A-Za-z])(?:[A-Za-z]\.){2,}(?![A-Za-z])`.sub(s, (m) => m[0].replaceAll(".", "").toUpperCase());
  s = r`(?<![A-Za-z])(Mr|Mrs|Ms|Dr|St|vs|etc|Inc|Ltd|Co|Corp|Jr|Sr)\.`.sub(s, "$1");
  s = r`(?<=[A-Za-z가-힣])\.(com|net|org|kr|io|ai)(?![A-Za-z])`.sub(s, (m) => ({ com: " 닷컴", net: " 닷넷" }[m[1]] || ` 점 ${m[1].toUpperCase()}`));
  s = r`(?<=[A-Za-z])\.(?=[A-Za-z])`.sub(s, " 점 ");
  s = r`(?<![\w가-힣.])\.(?=[A-Za-z]{2})`.sub(s, "점 ");
  s = r`(?<![A-Za-z])([A-Z])\s?&\s?([A-Z])(?![A-Za-z])`.sub(s, (m) => `${LETTERS[m[1]]}앤${LETTERS[m[2]]}`);
  s = r`(?<![A-Za-z/])([A-Z])/([A-Z])(?![A-Za-z/])`.sub(s, (m) => LETTERS[m[1]] + LETTERS[m[2]]);
  s = r`(?<![A-Za-z])a(?= [A-Za-z])`.sub(s, "어");
  s = r`[A-Za-z]+(?:-[A-Za-z]+)+`.sub(s, (m) => { const joined = m[0].toLowerCase().replaceAll("-", ""); return has(LOANWORDS, joined) ? LOANWORDS[joined] : m[0].replaceAll("-", " "); });
  return r`[A-Za-z]+(?:'[A-Za-z]+)?`.sub(s, ({ 0: word }) => {
    if (!word.includes("'")) return englishWord(word);
    if (has(LOANWORDS, word.toLowerCase())) return LOANWORDS[word.toLowerCase()];
    const [base, tail] = word.split("'"), read = englishWord(base);
    if (tail.toLowerCase() !== "s") return read + englishWord(tail);
    return read + ([1, 17, 19].includes(codaNumber(read.at(-1))) || "크프트".includes(read.at(-1)) ? "스" : "즈");
  });
}

// ── 기호와 구두점 ─────────────────────────────────────────

const LINE = /\r\n|[\n\r\v\f\x1c-\x1e\x85\u2028\u2029]/u;
const splitLines = (text) => { const lines = text.split(LINE); if (lines.at(-1) === "") lines.pop(); return lines; };

function unify(text) {
  text = text.normalize("NFC").replaceAll("ㆍ", "·").replaceAll("㎡", "m²").replaceAll("㎥", "m³").replaceAll("㎢", "km²").replaceAll("㎠", "cm²").replaceAll("₂", "2");
  text = text.replace(/[‘’‚‛`´′＇]/gu, "'").replace(/[〜～∼˜]/gu, "~").replace(/[−－]/gu, "-").replace(/…|⋯/gu, "...");
  let out = "";
  for (const c of text) {
    if (c <= "\x7f" || isHangul(c) || (c >= "ㄱ" && c <= "ㅣ") || "²³·ℓ℃".includes(c)) out += c;
    else if (c >= "①" && c <= "⑳") out += ` ${c.charCodeAt(0) - 0x245f} `;
    else if ("½⅓¼¾⅔".includes(c)) out += { "½": " 1/2", "⅓": " 1/3", "¼": " 1/4", "¾": " 3/4", "⅔": " 2/3" }[c];
    else out += /[\p{L}\p{N}\p{P}\p{S}\p{Z}]/u.test(c) ? c.normalize("NFKC") : c === "\x85" ? c : " ";
  }
  return out.replaceAll("℃", "°C").replaceAll("\u00b5", "\u03bc").replaceAll("⁄", "/");
}

function cleanMarkup(text) {
  text = text.replace(/```[\s\S]*?(?:```|$(?![\s\S]))/gu, "\n");
  text = text.replace(/^\s*MEDIA:.*$/gmu, "");
  text = text.replace(/!?\[([^\]]*)\]\([^)]*\)/gu, "$1");
  text = text.replace(/https?:\/\/[^\s가-힣<>"']+|(?<![A-Za-z0-9.@])www\.[^\s가-힣<>"']+/gu, "링크");
  text = text.replace(/^\s*(?:#{1,6}|>|[-*+•])\s+/gmu, "");
  return text.replace(/\*\*|__|`|~~/gu, "");
}

const email = (m) => m[1].replace(/[._+-]/g, (p) => ({ ".": " 점 ", _: " 언더바 ", "+": " 플러스 ", "-": " 다시 " })[p]) + " 골뱅이 " + m[2];

function symbols(s) {
  s = r`([가-힣])\s?=\s?`.sub(s, (m) => m[1] + (codaNumber(m[1]) ? "은 " : "는 "));
  s = r`#\s?(?=(?:버튼|키|을|를))`.sub(s, "샵");
  s = r`\*\s?(?=(?:버튼|키|을|를|표))`.sub(s, (m) => (m.input[m.end] !== "표" ? "별표 " : "별"));
  s = r`(?<=[가-힣])\s*~\s*(?=[가-힣])`.sub(s, (m) => (m[0].length !== 2 || m[0][0] === " " ? "에서 " : " "));
  s = r`(?<=[가-힣])\s*/\s*(?=[가-힣])`.sub(s, ", ");
  for (const [mark, value] of [[" & ", " 앤 "], ["&", " 앤 "], ["+", " 플러스 "], ["%", " 퍼센트 "], ["@", " 골뱅이 "], ["☎", " 전화 "], ["₩", " 원 "], ["$", " 달러 "], ["€", " 유로 "]]) s = s.replaceAll(mark, () => value);
  return s;
}

function jamo(s) {
  s = r`[ㅠㅜ]{2,}|(?<![ㄱ-ㅣ])[ㅠㅜ](?=\s|$)`.sub(s, " ");
  s = r`(ㅋ|ㅎ)\1{3,}`.sub(s, "$1$1");
  s = r`(ㅋ|ㅎ)\1\1`.sub(s, "$1$1");
  for (const [short, value] of N.SLANG) s = s.replaceAll(short, ` ${value} `);
  s = r`(?<![ㄱ-ㅣ])[ㅋㅎ](?=\s|$|[.!?,])`.sub(s, (m) => ({ ㅋ: " 크 ", ㅎ: " 흐 " })[m[0]]);
  return r`[ㄱ-ㅣ]`.sub(s, (m) => N.JAMO_NAMES[m[0]] ?? " ");
}

function punctuate(line) {
  let s = line.replace(/["'“”„‟«»‹›「」『』《》〈〉]/gu, "");
  s = s.replace(/\s-+\s|-{2,}|[()[\]{}<>【】〔〕–—―:;|·•→⇒、，]/gu, ", ");
  s = s.replace(/\.(?:\s?\.)+/gu, "…").replaceAll("。", ".");
  s = s.replace(/[^가-힣\s,.?!…]/gu, " ");
  s = s.replace(/\s*[,.?!…][\s,.?!…]*/gu, (m) => [..."?!….,"].find((c) => m.includes(c)) + " ");
  s = s.replace(/\s+/gu, " ").trim().replace(/^[ ,.?!…]+/u, "");
  if (!s) return "";
  s = s.replace(/[, ]+$/u, "");
  return ".?!…".includes(s.at(-1)) ? s : s + ".";
}

function line(s) {
  s = r`([A-Za-z0-9][\w.+-]*)@([A-Za-z0-9-]+(?:\.[A-Za-z]+)+)`.sub(s, email);
  s = jamo(symbols(expandEnglish(expandNumbers(s))));
  return punctuate([...s].map((c) => N.HANJA[c] ?? c).join(""));
}

/** 글을 말하는 한글 문장으로 푼다. 읽을 것이 없으면 빈 문자열을 돌려준다. */
export const spoken = (text) => splitLines(cleanMarkup(unify(text))).map(line).filter(Boolean).join(" ");

// ── 음운 변동 ────────────────────────────────────────────

const ONSETS = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ", VOWELS = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ", CODAS = G.CODAS;
const L = (c) => ONSETS.indexOf(c), V = (c) => VOWELS.indexOf(c), C = (c) => CODAS.indexOf(c);
const { TENSE, ASPIRATE, NEUTRAL, LIAISON, PLAIN_VOWEL, START, ANYWHERE, LONGEST } = G;
const setOf = (name) => new Set(G[name]);
const UI_NOUN = setOf("UI_NOUN"), ISM = setOf("ISM"), L_NOUN = setOf("L_NOUN"), C_STEM = setOf("C_STEM"), COPULA_TIME = setOf("COPULA_TIME"), NOT_SUFFIX = setOf("NOT_SUFFIX"), OBSTRUENT = setOf("OBSTRUENT"),
  NOT_STATION = setOf("NOT_STATION"), NOT_MEDICINE = setOf("NOT_MEDICINE"), NOT_YONG = setOf("NOT_YONG"), UI_UNIT = setOf("UI_UNIT"), PREFIX_WORD = setOf("PREFIX_WORD");
const [JOSA, NM_STEM, NM_SUFFIX, WEAR, HUG, NEG, BOUND, FREE, L_VERB, SINO, SINO_WORD, NATIVE_WORD, NUMBER_TAIL, UNIT, DOSE, L_COUNTER, SINO_COUNTER, N_COMPOUND, NI_VERB, WORK, ADNOMINAL] =
  "JOSA_RE NM_STEM NM_SUFFIX WEAR HUG NEG BOUND FREE L_VERB SINO SINO_WORD NATIVE_WORD NUMBER_TAIL UNIT DOSE L_COUNTER SINO_COUNTER N_COMPOUND NI_VERB WORK ADNOMINAL".split(" ").map((n) => from(G[n]));

const split = (c) => { const n = c.charCodeAt(0) - 0xac00; return [Math.floor(n / 588), Math.floor((n % 588) / 28), n % 28]; };
const join = (s) => String.fromCharCode(0xac00 + s[0] * 588 + s[1] * 28 + s[2]);
const coda = (c) => (c ? CODAS[(c.charCodeAt(0) - 0xac00) % 28] : "");
const tense = (c) => { const s = split(c); return join([TENSE[s[0]] ?? s[0], s[1], s[2]]); };
const addN = (c) => { const s = split(c); return join([s[0] === L("ㅇ") ? L("ㄴ") : s[0], s[1], s[2]]); };
const tenseAt = (word, i) => word.slice(0, i) + tense(word[i]) + word.slice(i + 1);
const nasalAt = (word, i) => word.slice(0, i) + addN(word[i]) + word.slice(i + 1);

function isLModifier(word, nounLike = false) {
  if (!word || coda(word.at(-1)) !== "ㄹ") return false;
  if (L_NOUN.has(word) || (G.L_NOUN_LONG.some((n) => word.endsWith(n)) && !L_VERB.search(word))) return false;
  const last = word.at(-1), before = word.at(-2);
  if (last === "을")
    return word.length > 1 && (C_STEM.has(before) || coda(before) === "ㅆ") && !(nounLike && ["집을", "입을", "신을", "안을", "감을", "속을", "물을", "낮을", "나을", "이을", "부을", "달을", "실을", "막을", "품을", "담을", "숨을", "박을", "업을", "굽을", "빗을", "김을", "밭을", "삶을"].includes(word.slice(-2)));
  if ("를칠팔일".includes(last) && !L_VERB.search(word)) return last === "일" && !nounLike && word.length > 1 && !COPULA_TIME.has(word);
  if (last === "들") return ["들", "만들", "흔들", "떠들", "힘들", "잠들", "물들", "거들", "시들"].includes(word) || (word.length > 1 && "어아여져와".includes(before));
  return nounLike ? Boolean(L_VERB.search(word)) : true;
}

function lStem(head) {
  if (["날", "줄", "어떨"].includes(head)) return false;
  for (const s of G.L_STEM) {
    if (head === s || (s.length > 1 && head.endsWith(s))) return true;
    if (s.length === 1 && head.endsWith(s) && ("들물불풀끌".includes(s) || (head.length > 1 && "아어여져와려켜".includes(head.at(-2))))) return true;
  }
  return false;
}

function lookup(word) {
  let out = "";
  for (let i = 0; i < word.length;) {
    let value = null, n = Math.min(LONGEST, word.length - i);
    for (; n > 1; n--) {
      const part = word.slice(i, i + n);
      if (i === 0 && has(START, part)) {
        const [v, bounded] = START[part];
        value = v;
        if (!bounded || JOSA.match(word, n)) break;
        value = null;
      }
      if (has(ANYWHERE, part)) {
        const [v, block] = ANYWHERE[part];
        value = v;
        if (!(i && block.includes(word[i - 1]))) break;
        value = null;
      }
    }
    if (value === null) { out += word[i]; i += 1; } else { out += value; i += n; }
  }
  return out;
}

function numbers(word, out) {
  const chars = [...out];
  for (const m of SINO.each(word)) {
    if (m[0].length < 2) continue;
    for (let i = m.index + 1; i < m.end; i++) {
      const prev = word[i - 1], cur = word[i];
      if (cur === "육" && coda(prev)) chars[i] = "뉵";
      else if ("삼사십조".includes(cur) && "일칠팔".includes(prev) && prev + cur !== "일삼") chars[i] = tense(cur);
    }
  }
  const m = r`(열|스물)(다섯|세|셋|댓)`.match(word);
  if (m) chars[m[1].length] = tense(word[m[1].length]);
  if (r`(?:열|여덟)`.match(word)) {
    const n = word[0] === "열" ? 1 : 2;
    if (L_COUNTER.match(word, n) && !r`열(?:대[야류]|병합|장부|개봉|시스)`.match(word)) chars[n] = tense(word[n]);
  }
  return chars.join("");
}

function verbTense(word, prev, nxt, alone) {
  let m = NM_STEM.match(word) || NM_SUFFIX.match(word);
  if (!m) {
    m = r`(안|신|감|남|담|참|숨|심|품|넘|젊|닮|굶|옮|삶|다듬|껴안|끌어안|뛰어넘)기(?:에|가|도|만|는)?$`.match(word);
    if (m && r`(?:위|힘들|어렵|어려|쉽|쉬|때문|시작|전|싫|좋|까지|바쁘|편하|불편|마련|십상)`.match(nxt)) return m[1].length;
    return r`(?:줄넘기|뛰어넘기)`.match(word) ? r`(?:줄넘|뛰어넘)`.match(word).end : null;
  }
  const { stem, end } = m.groups, at = stem.length;
  if (["남다르", "삼고초려", "심지어", "참고인", "참고서", "신고식", "신고자", "안다미"].some((w) => word.startsWith(w))) return null;
  if (word === "안다") return alone || HUG.search(prev) ? at : null;
  if (stem === "안" && ["지", "다면", "다고", "다는", "다니", "다네", "다만", "다며", "다지", "다거", "죠", "던데"].some((w) => end.startsWith(w))) return HUG.search(prev) || (end === "지" && NEG.match(nxt)) ? at : null;
  if (stem === "신" && end.startsWith("고")) return WEAR.search(prev) || (end === "고" && r`(?:다니|다녔|나가|나갔|나왔|뛰|걸)`.match(nxt)) ? at : null;
  if (stem === "신" && end.startsWith("지")) return NEG.match(nxt) || WEAR.search(prev) ? at : null;
  if (stem === "참" && end.startsWith("고")) return r`(?:하|했|해|할|한|로|자료|문헌|도서|사항|바랍|부탁|삼아|삼)`.match(nxt) || (end.length > 1 && !r`고(?:서|는|만|있|나|싶)`.match(end)) ? null : at;
  if (["감", "검", "심", "숨", "담"].includes(stem) && end[0] === "지" && end !== "지만") return stem === "담" || NEG.match(nxt) || NEG.match(end.slice(1)) ? at : null;
  if ((stem === "삼" && !"고다지게".includes(end[0])) || (stem === "삼" && SINO_WORD.match(prev))) return null;
  return at;
}

function suffixRules(word, out, nxt) {
  let m = r`(.*?[가-힣])(수록|지언정|진대|세라)`.match(word);
  if (m && coda(m[1].at(-1)) === "ㄹ") out = tenseAt(out, m[1].length);
  m = r`(.+?)(수(?:있|없|가|는|도|밖|를|록)|줄(?:을|도|은|만|로)?$|것|거(?:야|예요|에요|다|니까|라고|라는|죠|잖|같)|겁니|듯|만하|데(?:가|도|는|를|에)?$).*`.match(word);
  if (m && coda(m[1].at(-1)) === "ㄹ" && isLModifier(m[1]) && !(m[2][0] === "거" && lStem(m[1])) && !r`들것|별것`.match(word)) out = tenseAt(out, m[1].length);
  m = r`(.*[가-힣])(지(?:도|는|를|요|만|가|라도|도요|에|의|조차|며|니|니라|어다|마는)?|게(?:요|나)?|걸(?:요|세)?|건(?:데|가|가요|데요)?|거(?:나|든|든요|니)|세)$`.match(word);
  if (m && m[2].startsWith("건") && r`(?:뻘|벌|검붉|물)$`.search(m[1])) m = null;
  if (m && ((coda(m[1].at(-1)) === "ㄹ" && (!L_NOUN.has(m[1]) || lStem(m[1])) && m[1].at(-1) !== "을") || (m[1].length > 1 && m[1].at(-1) === "을" && (C_STEM.has(m[1].at(-2)) || coda(m[1].at(-2)) === "ㅆ")))) {
    const head = m[1], end = m[2], stem = lStem(head);
    let hard;
    if (end[0] === "지") {
      const guess = r`(?:모르|모를|몰[라랐]|궁금|고민|결정|정하|정해|정했|의문|미지수)`.match(nxt);
      const plain = stem || ("일발달월할".includes(head.at(-1)) && ["출발", "관할", "배달", "발", "별", "일", "월"].includes(head)) || (head === "줄" && NEG.match(nxt));
      hard = !plain || (Boolean(guess) && !word.endsWith("발지"));
    } else if (end[0] === "게") {
      hard = !stem || end === "게요" || (end === "게" && !nxt && !["길", "달", "멀", "둥글", "가늘", "힘들", "서툴", "거칠"].includes(head));
      hard = hard && !["물", "꽃", "수월", "대"].includes(head);
    } else if (["거나", "거든", "거든요", "거니"].includes(end)) hard = false;
    else hard = !["물", "별"].includes(head) && !(stem && end.startsWith("거"));
    if ((L_NOUN.has(head) && !stem) || ["출발", "관할", "개발", "재활"].some((n) => head.endsWith(n))) hard = false;
    if (hard) out = tenseAt(out, head.length);
  }
  if (r`[가-힣]수$`.search(word) && coda(word.at(-2)) === "ㄹ" && r`(?:있|없)`.match(nxt)) out = tenseAt(out, word.length - 1);
  for (m of r`(?<=[가-힣])(?:빛|소리(?!없))`.each(word))
    if (["ㄴ", "ㅁ", "ㅇ", "ㄹ"].includes(coda(word[m.index - 1])) && !r`(?:잔|큰|군|흰|딴|볼멘|센|된|쓴|단|선|한|무슨|맨|그런|이런|[가-힣]*는)소리`.match(word)) out = tenseAt(out, m.index);
  for (m of r`(?<=[가-힣])적(?=$|인|으로|이|일|임)`.each(word)) if (coda(word[m.index - 1]) === "ㄹ") out = tenseAt(out, m.index);
  for (m of r`(?<=[가-힣])값`.each(word)) if (word[m.index - 1] !== "제") out = tenseAt(out, m.index);
  m = r`([가-힣]{2,}?)([법권증성])(?=$|이|은|을|의|에|으로|과|도|만|까지|부터|보다|상)`.match(word);
  if (m && !NOT_SUFFIX.has(m[1].at(-1) + m[2]) && !r`(?:한|두|세|네|섯|곱|덟|홉|열|스무|몇|[십백천만])$`.search(m[1]))
    if ((m[2] !== "성" || coda(m[1].at(-1)) === "ㄹ") && !(m[2] === "증" && word[m.end] === "상")) out = tenseAt(out, m[1].length);
  for (m of N_COMPOUND.each(word)) if (coda(word[m.index - 1]) && out[m.index] === word[m.index]) out = nasalAt(out, m.index);
  m = r`([가-힣]{2,})역(?=$|에|은|이|을|으로|까지|부터|과|의|도|만|입|앞|방면|방향|근처|사거리|행)`.match(word);
  if (m && coda(m[1].at(-1)) && !NOT_STATION.has(m[1].at(-1) + "역")) out = nasalAt(out, m[1].length);
  m = r`([가-힣]{2,})용(?=$|으로|품|이|은|을|의|도|기|만|과)`.match(word);
  if (m && !["", "ㅇ"].includes(coda(m[1].at(-1))) && !NOT_YONG.has(m[1].at(-1) + "용")) out = nasalAt(out, m[1].length);
  m = r`(?:[일이삼사오육칠팔구십]+일|일주일|이틀|사흘|나흘|열흘|보름|한달)분(?=$|을|이|은|만|의|입|씩|으로|까지)`.match(word);
  if (m) out = tenseAt(out, m.end - 1);
  if (r`[일이삼사오육칠팔구십]+인용`.match(word)) out = nasalAt(out, word.indexOf("인용") + 1);
  m = r`([가-힣]{2,})약(?=$|이|은|을|의|과|도|만|에|으로|까지|부터|보다|입|인|처럼)`.match(word);
  if (m && coda(m[1].at(-1)) && !NOT_MEDICINE.has(m[1].at(-1) + "약")) out = nasalAt(out, m[1].length);
  m = r`([가-힣]+[가-힣])율(?=$|이|은|을|의|로|과|도|만|에|인|입)`.match(word);
  if (m && m[1].length > 1 && coda(m[1].at(-1)) === "ㄴ" && !["환율", "운율", "선율"].includes(m[1].at(-1) + "율")) out = nasalAt(out, m[1].length);
  if (word.length > 1 && word.at(-1) === "요" && coda(word.at(-2)) && !G.NOT_YO.some((w) => word.endsWith(w))) out = nasalAt(out, word.length - 1);
  return out;
}

function ui(word, out, prev, nxt) {
  const chars = [...out];
  for (let i = 1; i < word.length; i++) {
    if (word[i] !== "의" || chars[i] !== "의") continue;
    let noun = UI_NOUN.has(word) || (word.endsWith("주의") && ISM.has(word.slice(0, -2))) || (has(G.UI_CONTEXT, word) && pattern(G.UI_CONTEXT[word]).match(nxt));
    if (UI_UNIT.has(word) && (SINO_WORD.match(prev) || NATIVE_WORD.match(prev) || r`(?:몇|여러|수십|수백|수천|이번|다음|지난|매|첫|마지막)$`.search(prev))) noun = false;
    chars[i] = i === word.length - 1 && !noun ? "에" : "이";
  }
  return chars.join("");
}

function respell(word, prev, nxt, alone) {
  let out = numbers(word, lookup(word));
  const at = verbTense(word, prev, nxt, alone);
  if (at !== null) out = word.slice(0, at) + tense(word[at]) + word.slice(at + 1);
  out = suffixRules(word, out, nxt);
  if (word.startsWith("인용") && SINO_WORD.match(prev)) out = nasalAt(out, 1);
  else if (r`안과(?!병원|의원)`.match(word) && !r`(?:밖|바깥|겉|뚝|떨어|다르|다른|달리)`.match(nxt)) out = tenseAt(out, 1);
  else if (word === "시가" && r`(?:총액|기준|대비|표시|수준)`.match(nxt)) out = "시까";
  else if (r`(?:문|이)과(?:$|를|로|는|가|계|대)`.match(word) && r`(?:문|이)과|.*(?:학생|출신|나왔|졸업|전공|계열|수학|취업)`.match(nxt + prev)) out = tenseAt(out, 1);
  else if (word.startsWith("인적") && (["이", "은", "도", "을"].includes(word[2]) || r`(?:드문|없|끊|뜸)`.match(nxt))) out = "인적" + out.slice(2);
  else if (r`(?:판매|매매|전세|월세|공시|출고|소매|도매|경매|시초|현재|소비자|거래|최고|회원)가(?:는|를|의|로|도|에|와|보다|입니다|대비)`.match(word)) out = tenseAt(out, word.indexOf("가", 1));
  else if (word === "열도" && r`일본|한반도`.search(prev)) out = "열또";
  if (prev.length > 1 && coda(prev.at(-2)) === "ㄹ" && prev.at(-1) === "지" && word.startsWith("말지")) out = tenseAt(out, 1);
  return ui(word, out, prev, nxt);
}

function link(prev, word, after) {
  const no = [false, false, false];
  if (!prev) return no;
  const bySino = Boolean(SINO_WORD.match(prev)), byNative = Boolean(NATIVE_WORD.match(prev));
  const last = prev.at(-1), nWord = "이일입잎야약여연열영예요용유육윷".includes(word[0]);
  if (bySino && "십백천만억조".includes(last) && NUMBER_TAIL.match(word)) return [true, false, word[0] === "육"];
  if (last === "점" && SINO_WORD.match(word)) return [word[0] === "육", false, word[0] === "육"];
  if (bySino && word === "점" && SINO_WORD.match(after)) return [true, true, false];
  if (last === "일" && word === "일" && bySino) return no;
  if (bySino && (UNIT.match(word) || DOSE.match(word))) return [true, "일칠팔".includes(last) && Boolean(SINO_COUNTER.match(word)), false];
  if (byNative && (UNIT.match(word) || DOSE.match(word))) return [true, Boolean(r`(?:열|여덟)$`.search(prev)) && Boolean(L_COUNTER.match(word)), false];
  if (PREFIX_WORD.has(prev) || r`몇(?:십|백|천|만)?$`.match(prev)) return [true, false, ["옛", "첫"].includes(prev) && nWord && !["인상", "인사", "이유"].includes(word.slice(0, 2))];
  if (prev === "쉴" && word.startsWith("새")) return [false, true, false];
  if (prev === "올" && r`(?:여름|연말|연초|연휴)`.match(word)) return [true, false, true];
  if (bySino && word.startsWith("인용")) return [true, false, false];
  if ((prev === "못" && !r`(?:을|이$)`.match(word)) || (["안", "잘"].includes(prev) && NI_VERB.match(word))) return [true, false, Boolean(NI_VERB.match(word))];
  if (prev === "안" && r`(?:아[프픈파팠]|와|왔|오[고는지면]|온|올|했|해|하|한|할|함|합|외|울|웃|올라|알려|어울|없|아깝|어려|얼)`.match(word)) return [true, false, false];
  if (last === "것" && r`(?:같|아니|없)`.match(word)) return [true, false, false];
  if ((prev === "적" && r`(?:있|없)`.match(word)) || (prev === "듯" && r`(?:하|한|해|했|합|싶)`.match(word))) return [true, false, false];
  if (r`(?:웃음|울음|신음|기침|종|총|발|신발|말|숨|문|물|새|바람|벨|고함|비명|천둥|방울|노래|파도)$`.search(prev) && r`소리(?!없)`.match(word)) return [false, true, false];
  if (["신발", "발"].includes(prev) && word.startsWith("자국")) return [false, true, false];
  if (OBSTRUENT.has(coda(last)) && r`하(?:[였여고는지면겠니게기며려자던]|$)|[했해](?:[서요야도다던겠지]|$)|합니`.match(word) && prev.length > 1) return [true, false, false];
  if (r`(?:밥|국)$`.match(prev) && r`먹`.match(word)) return [true, false, false];
  if (["옷", "책", "글"].includes(prev) && r`입[고어었는을지다으은혀히습거던]|읽`.match(word)) return [true, false, true];
  if (isLModifier(prev)) {
    if (BOUND.match(word) && !(word[0] === "줄" && r`(?:사람|수|것|거|게|때|돈)`.match(after))) return [false, true, false];
    if (r`수(?:$|가|는|도|밖|록|를)`.match(word)) return [false, true, false];
  } else if (coda(last) === "ㄹ" && r`수(?:$|가|는|도)`.match(word) && r`(?:있|없|밖)`.match(after)) return [false, true, false];
  if (isLModifier(prev, true)) {
    if ((WORK.match(word) && !UNIT.match(after[0] || "-")) || r`(?:이유|예정|이야기|얘기|여유|여지)`.match(word)) return [true, false, true];
    if (FREE.match(word)) return [false, true, false];
  }
  if (ADNOMINAL.search(prev) && WORK.match(word) && !["나는", "저는", "너는", "이는", "리는", "그는"].includes(prev) && !(word === "일" && UNIT.match(after[0] || "-"))) return [true, false, true];
  if (["한", "큰", "맨"].includes(prev) && r`(?:입|잎)(?:$|에|만|으로|크기|베|먹)`.match(word)) return [true, false, true];
  if (["역", "역에", "역에서", "역은", "역이", "역까지"].includes(word) && coda(last) && prev.length > 1 && !ADNOMINAL.search(prev)) return [true, false, true];
  return no;
}

function pair(cur, nxt, ch, across) {
  let t = CODAS[cur[2]];
  if (across && !["ㅎ", "ㄶ", "ㅀ"].includes(t)) { cur[2] = NEUTRAL[cur[2]]; t = CODAS[cur[2]]; }
  if (!t) return;
  let c = nxt[0];
  const front = nxt[1] === V("ㅣ") || nxt[1] === V("ㅕ");
  if (c === L("ㅇ")) {
    if (t === "ㅇ") return;
    if (["ㄷ", "ㅌ", "ㄾ"].includes(t) && front && !across) { nxt[0] = L(t === "ㄷ" ? "ㅈ" : "ㅊ"); cur[2] = C(t === "ㄾ" ? "ㄹ" : ""); }
    else if (t === "ㅎ") cur[2] = 0;
    else [cur[2], nxt[0]] = LIAISON[cur[2]];
    return;
  }
  if (c === L("ㅎ")) {
    const ch_ = front && !across ? "ㅊ" : "ㅌ";
    const table = {
      ㄱ: ["", "ㅋ"], ㄲ: ["", "ㅋ"], ㅋ: ["", "ㅋ"], ㄳ: ["", "ㅋ"], ㄺ: ["ㄹ", "ㅋ"], ㅂ: ["", "ㅍ"], ㅍ: ["", "ㅍ"], ㅄ: ["", "ㅍ"], ㄼ: ["ㄹ", "ㅍ"], ㄿ: ["ㄹ", "ㅍ"],
      ㄷ: ["", ch_], ㅌ: ["", ch_], ㅈ: ["", ch_], ㄵ: ["ㄴ", "ㅊ"], ㅊ: ["", "ㅌ"], ㅅ: ["", "ㅌ"], ㅆ: ["", "ㅌ"], ㅎ: ["", "ㅎ"], ㄶ: ["ㄴ", "ㅎ"], ㅀ: ["ㄹ", "ㅎ"], ㄾ: ["ㄹ", ch_],
    };
    if (has(table, t)) { cur[2] = C(table[t][0]); nxt[0] = L(table[t][1]); } else cur[2] = NEUTRAL[cur[2]];
    return;
  }
  const harden = (x) => TENSE[x] ?? x;
  if (["ㅎ", "ㄶ", "ㅀ"].includes(t)) {
    const rest = { ㅎ: "", ㄶ: "ㄴ", ㅀ: "ㄹ" }[t];
    if (has(ASPIRATE, c) || c === L("ㅅ")) { cur[2] = C(rest); nxt[0] = ASPIRATE[c] ?? L("ㅆ"); return; }
    cur[2] = C(rest || "ㄷ");
  } else if (t === "ㄺ" && c === L("ㄱ") && !"닭흙칡삵".includes(ch)) { cur[2] = C("ㄹ"); nxt[0] = L("ㄲ"); return; }
  else if (ch === "밟" && !across) cur[2] = C("ㅂ");
  else if (t === "ㄵ" || t === "ㄾ" || (t === "ㄼ" && ch !== "덟")) { cur[2] = NEUTRAL[cur[2]]; nxt[0] = harden(c); }
  else cur[2] = NEUTRAL[cur[2]];
  t = CODAS[cur[2]];
  c = nxt[0];
  const nasal = { ㄱ: "ㅇ", ㄷ: "ㄴ", ㅂ: "ㅁ" };
  if (has(nasal, t)) {
    if ([L("ㄴ"), L("ㅁ"), L("ㄹ")].includes(c)) { cur[2] = C(nasal[t]); if (c === L("ㄹ")) nxt[0] = L("ㄴ"); } else nxt[0] = harden(c);
  } else if ((t === "ㅁ" || t === "ㅇ") && c === L("ㄹ")) nxt[0] = L("ㄴ");
  else if (t === "ㄴ" && c === L("ㄹ")) cur[2] = C("ㄹ");
  else if (t === "ㄹ" && c === L("ㄴ")) nxt[0] = L("ㄹ");
}

function finish(s) {
  const onset = ONSETS[s[0]];
  if (s[1] === V("ㅢ") && onset !== "ㅇ") s[1] = V("ㅣ");
  else if (s[1] === V("ㅖ") && !"ㅇㄹㄴ".includes(onset)) s[1] = V("ㅔ");
  if ("ㅈㅉㅊ".includes(onset)) s[1] = PLAIN_VOWEL[s[1]] ?? s[1];
}

function phrase(text) {
  const parts = text.split(/([가-힣]+)/), words = parts.filter((_, i) => i % 2);
  if (!words.length) return text;
  const syllables = [], starts = new Set(), linked = new Set();
  let chars = "";
  words.forEach((word, i) => {
    let base = respell(word, words[i - 1] ?? "", words[i + 1] ?? "", words.length === 1);
    const [joined, hard, insert] = i ? link(words[i - 1], word, words[i + 1] ?? "") : [false, false, false];
    if (hard) base = tense(base[0]) + base.slice(1);
    if (insert) base = addN(base[0]) + base.slice(1);
    starts.add(chars.length);
    if (joined) linked.add(chars.length);
    chars += word;
    syllables.push(...[...base].map(split));
  });
  syllables.forEach((cur, i) => {
    if (i + 1 < syllables.length && (!starts.has(i + 1) || linked.has(i + 1))) pair(cur, syllables[i + 1], chars[i], linked.has(i + 1));
    else cur[2] = NEUTRAL[cur[2]];
    finish(cur);
  });
  const said = syllables.map(join).join("");
  let at = 0;
  for (let k = 1; k < parts.length; k += 2) { const n = parts[k].length; parts[k] = said.slice(at, at + n); at += n; }
  return parts.join("");
}

/** 말하는 한글 문장을 소리 나는 대로 적는다. */
export const pronounce = (said) => said.split(/([^가-힣 ]+)/).map((p, i) => (i % 2 ? p : phrase(p))).join("");

// ── 토큰 ───────────────────────────────────────────────

const ID = new Map(X.SYMBOLS.map((s, i) => [s, i])), PUNCTUATION = new Set(X.PUNCTUATION), PHONES = new Set(X.PHONES);

/** 발음 한글을 토큰으로 바꾼다. owner는 토큰마다 pronounced의 몇 번째 글자에서 왔는지다(시작, 끝, 쉼은 -1). */
export function tokenize(pronounced) {
  const symbols = ["<bos>"], owner = [-1], chars = [...pronounced], unknown = [];
  let gap = false;
  chars.forEach((c, at) => {
    if (/\s/u.test(c)) { gap = true; return; }
    if (PUNCTUATION.has(c)) {
      if (!PUNCTUATION.has(symbols.at(-1)) && symbols.at(-1) !== "<bos>") { symbols.push(c); owner.push(at); }
      gap = false;
      return;
    }
    if (gap && PHONES.has(symbols.at(-1))) { symbols.push("<sp>"); owner.push(-1); }
    gap = false;
    for (const j of c.normalize("NFD")) {
      if (j === "\u110b") continue;
      if (!PHONES.has(j)) { unknown.push(c); break; }      // 모델은 모르는 글자를 배운 적이 없으므로 뺀다
      symbols.push(j);
      owner.push(at);
    }
  });
  symbols.push("<eos>");
  owner.push(-1);
  const ids = symbols.map((s) => ID.get(s));
  return { ids, stress: ids.map(() => 0), owner, unknown, empty: !symbols.some((s) => PHONES.has(s)) };
}

/** 글 -> { ids, stress, owner, spoken, pronounced }. 읽을 글자가 없으면 empty가 참이다. */
export function phonemize(text) {
  const said = spoken(text), pronounced = pronounce(said);
  return { ...tokenize(pronounced), spoken: said, pronounced };
}

// ── 문장 나누기 ──────────────────────────────────────────

const CLOSING = "\"'”’)]」』»";
const SENTENCE_END = /(?:(?<=[.!?…])|(?<=[.!?…]["'”’)\]」』»]))\s+/u, NUMBER_END = /(?:^|\s)\p{Nd}+\.$/u;
const stripClosing = (s) => { let n = s.length; while (n && CLOSING.includes(s[n - 1])) n--; return s.slice(0, n); };
const finished = (s) => (".!?…,".includes(stripClosing(s).at(-1) || "없음") ? s : s + ".");

const readableText = (s) => /[\p{L}\p{N}]/u.test(s), wordsOf = (s) => s.trim().split(/\s+/u).filter(Boolean);

/** 한 줄을 끝난 문장들과 아직 끝나지 않은 나머지로 나눈다. */
function divide(one) {
  const pieces = one.split(SENTENCE_END), rest = pieces.pop(), ended = [];
  let current = "";
  for (const piece of pieces) {
    current = `${current} ${piece}`.trim();
    if (!NUMBER_END.test(current)) { ended.push(current); current = ""; }
  }
  return { ended, rest: `${current} ${rest}`.trim() };
}

/** 글을 문장으로 나눈다. 끝 부호가 없으면 마침표를 붙인다. */
export function sentences(text) {
  return splitLines(text.replaceAll("\ufeff", " ")).flatMap((one) => { const { ended, rest } = divide(wordsOf(one).join(" ")); return [...ended, rest]; }).filter(readableText).map(finished);
}

/** 글이 조금씩 들어올 때 미리 보는 뒤 단어 수 */
export const AHEAD = 2;

/** 조금씩 들어오는 글에서 지금 읽어도 되는 단어를 고른다. onnx_infer.py의 Incoming과 같다.
 *  feed()는 { words, ended }를 차례로 낸다. 받은 쪽은 said를 읽은 데까지 옮긴다. */
export class Incoming {
  constructor() { this.text = ""; this.start = this.said = 0; }

  *feed(piece = "", last = false) {
    this.text += piece.replaceAll("\ufeff", " ");
    const lines = this.text.split(LINE);
    this.text = last ? "" : lines.pop();
    for (const one of lines) { const { ended, rest } = divide(wordsOf(one).join(" ")); yield* this.#finish([...ended, rest]); }
    const cut = this.text.match(/^[^]*\s/u)?.[0].length ?? 0, { ended, rest } = divide(wordsOf(this.text.slice(0, cut)).join(" ") + (cut ? " " : ""));
    this.text = (rest ? rest + " " : "") + this.text.slice(cut);
    yield* this.#finish(ended);
    const words = wordsOf(rest);
    if (words.length - AHEAD > this.said) yield { words, ended: false };
  }

  *#finish(list) {
    for (const sentence of list) {
      if (readableText(sentence)) yield { words: wordsOf(finished(sentence)), ended: true };
      this.start = this.said = 0;
    }
  }
}

/** 한 번에 읽기에는 긴 문장을 쉼표 뒤나 단어 사이에서 나눈다. 한 단어면 빈 배열이다. */
export function shorter(text) {
  const pieces = text.split(/(?<=[,;:])\s+/u);
  if (pieces.length > 1) return pieces;
  const words = text.trim().split(/\s+/u), half = Math.floor((words.length + 1) / 2);
  return words.length > 1 ? [words.slice(0, half).join(" "), words.slice(half).join(" ")] : [];
}
