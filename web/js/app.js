import { sentences, spoken } from "./frontend.js";

const $ = (id) => document.getElementById(id);
const RATE = 24000;
const PEOPLE = {
  E: { name: "새벽", about: "담백하게 안내하는 목소리", color: "#6c9bff", hello: "새벽입니다. 이번 역은 시청, 시청역입니다. 내리실 문은 오른쪽입니다." },
  H: { name: "오후", about: "편안하게 상담하는 목소리", color: "#ffd21f", hello: "오후예요. 예약은 12월 27일 오후 3시로 잡아 드렸습니다." },
  C: { name: "노을", about: "낮고 믿음직한 목소리", color: "#ff6a2b", hello: "노을입니다. 걱정하지 마세요. 제가 차근차근 알려 드릴게요." },
};
const ORDER = ["E", "H", "C"];
const LINES = [
  "정형외과 진료는 3층 2번 창구에서 접수하세요.",
  "혈압약은 하루 2번, 식후 30분에 1정씩 드세요.",
  "예약해 주셔서 감사합니다. 2027년 3월 14일 오후 2시 45분 맞으시죠?",
  "결제 금액은 15,400원이고, 적립된 포인트는 1,540점입니다.",
  "문의 전화는 02-123-4567입니다. 평일 오전 9시부터 오후 6시까지 받습니다.",
  "오늘 서울의 낮 기온은 23.5°C, 미세먼지 농도는 35μg/m³입니다.",
  "경찰청 철창살은 쇠철창살이고, 검찰청 철창살은 쌍철창살이다.",
  "내일은 비가 온다니까, 산책은 오늘 저녁에 다녀올까요? 바람이 차니까 겉옷 꼭 챙기세요.",
];

let voice = "E", ready = false, serial = 0, touched = false;
let made = null;           // 마지막으로 만든 소리: { id, key, parts, done, wait }
let playing = null;        // { job, nodes, begin, end, frame }
const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
const options = () => ({ voice, speed: +$("speed").value, pitch: +$("pitch").value, range: +$("range").value });
const key = () => JSON.stringify([$("text").value, options()]);
const say = (text) => { $("status").textContent = text; };
const readable = () => sentences($("text").value).length > 0;

// ── 사람 ───────────────────────────────────────────────

const figures = Object.fromEntries(ORDER.map((v) => [v, document.querySelector(`.who[data-who="${v}"]`)]));

/** 그 사람의 그림을 받는다. 처음에는 고른 사람만 받고, 나머지는 모델을 받은 뒤에 받는다. */
function fetchArt(v) {
  const images = [...figures[v].querySelectorAll("img")];
  images.forEach((img) => { if (img.dataset.src) { img.src = img.dataset.src; delete img.dataset.src; } });
  return Promise.all(images.map((img) => img.decode().catch(() => {})));
}

const pause = (ms) => new Promise((next) => setTimeout(next, ms));
if (!matchMedia("(prefers-reduced-motion: reduce)").matches) (async function blink() {
  for (;;) {
    await pause(2600 + Math.random() * 3600);
    $("stage").classList.add("blink");
    await pause(120);
    $("stage").classList.remove("blink");
  }
})();

// ── 대사 ───────────────────────────────────────────────

let spans = [];
function write() {
  const text = $("text").value;
  spans = [...text].map((c) => { const s = document.createElement("span"); s.textContent = c; return s; });
  $("mirror").replaceChildren(...spans);
  if (text.endsWith("\n")) $("mirror").append("\u200b");
  // 짧은 글은 크게, 긴 글은 작게
  const small = innerWidth <= 700 || innerHeight <= 500, n = text.length;
  $("speech").style.setProperty("--say", `${small ? (n < 60 ? 23 : n < 120 ? 20 : 18) : n < 70 ? 32 : n < 160 ? 26 : 21}px`);
}

const syllables = (text) => (text.match(/[가-힣]/g) || []).length;

/** 쓴 글의 글자마다 소리 나는 시각을 정한다. "15,400원"은 여섯 글자지만 [마노천사배권]으로 읽히므로, 어절마다 읽는 음절 수를 센다. */
function timing(parts) {
  const text = [...$("text").value], times = new Array(text.length).fill(0);
  let cursor = 0, at = 0;
  for (const part of parts) {
    const heard = part.marks.filter((m) => /[가-힣]/.test(m.char)), words = part.text.split(/\s+/).filter(Boolean), sizes = words.map((w) => syllables(spoken(w)));
    const total = sizes.reduce((a, b) => a + b, 0) || 1;
    let done = 0;
    words.forEach((word, i) => {
      const place = (k) => (k / total) * heard.length, first = heard[Math.min(heard.length - 1, Math.floor(place(done)))], last = heard[Math.max(0, Math.min(heard.length, Math.ceil(place(done + sizes[i]))) - 1)];
      done += sizes[i];
      const chars = [...word];
      chars.forEach((c, k) => {
        let j = cursor;
        while (j < text.length && /\s/.test(text[j])) j++;
        if (text[j] !== c) return;      // 문장 끝에 덧붙인 마침표
        times[j] = at + (sizes[i] ? first.begin + ((last.end - first.begin) * k) / chars.length : last?.end ?? 0);
        for (let s = cursor; s < j; s++) times[s] = times[j];
        cursor = j + 1;
      });
    });
    at += part.seconds;
  }
  for (let j = cursor; j < text.length; j++) times[j] = Infinity;
  return times;
}

// ── 합성과 재생 ───────────────────────────────────────────

function synthesize() {
  if (made?.key === key()) return made;
  const job = { id: ++serial, key: key(), parts: [], done: false };
  job.wait = new Promise((resolve, reject) => { job.resolve = resolve; job.reject = reject; });
  job.wait.catch(() => {});
  made = job;
  worker.postMessage({ type: "speak", id: job.id, text: $("text").value, options: options() });
  return job;
}

function stop() {
  if (!playing) return;
  playing.nodes.forEach((n) => n.stop());
  cancelAnimationFrame(playing.frame);
  playing = null;
  $("stage").classList.remove("playing");
  spans.forEach((s) => s.classList.remove("said"));
  $("play").lastElementChild.textContent = "듣기";
}

let context = null;
function play() {
  stop();
  if (!ready) return;
  if (!readable()) { say("읽을 글을 써 주세요."); $("text").focus(); return; }
  if (navigator.audioSession) navigator.audioSession.type = "playback";      // 아이폰의 무음 스위치가 켜져 있어도 들리게 한다
  context ??= new AudioContext();
  context.resume();
  const job = synthesize();
  playing = { job, nodes: [], begin: 0, end: 0, frame: 0, times: [] };
  $("play").lastElementChild.textContent = "멈추기";
  $("stage").classList.add("playing");
  if (!job.done) say("소리를 만드는 중입니다.");
  job.parts.forEach(queue);
  follow();
}

function queue(part) {
  const buffer = context.createBuffer(1, part.wave.length, RATE), node = context.createBufferSource();
  buffer.copyToChannel(part.wave, 0);
  node.buffer = buffer;
  node.connect(context.destination);
  if (!playing.nodes.length) playing.begin = playing.end = context.currentTime + 0.06;
  const at = Math.max(playing.end, context.currentTime + 0.02);
  playing.begin += at - playing.end;      // 다음 문장이 늦게 나오면 그만큼 미룬다
  node.start(at);
  playing.end = at + buffer.duration;
  playing.nodes.push(node);
  playing.times = timing(playing.job.parts);
}

function follow() {
  if (!playing) return;
  const now = playing.nodes.length ? context.currentTime - playing.begin - (context.outputLatency || 0) : -1;
  let last = null;
  spans.forEach((s, i) => { const on = now >= 0 && playing.times[i] <= now; s.classList.toggle("said", on); if (on) last = s; });
  const box = $("speech");
  if (last && box.scrollHeight > box.clientHeight + 4) box.scrollTop += (Math.max(0, last.offsetTop - box.clientHeight / 2) - box.scrollTop) * 0.12;
  if (playing.job.done && context.currentTime > playing.end + (context.outputLatency || 0)) return stop();
  playing.frame = requestAnimationFrame(follow);
}

worker.onmessage = ({ data }) => {
  if (data.type === "progress") say(`모델을 받는 중입니다. ${Math.round(data.value * 100)}%`);
  if (data.type === "ready") { ready = true; $("play").disabled = $("save").disabled = false; say("준비됐습니다. 대사를 눌러 고쳐 쓸 수 있습니다."); ORDER.forEach(fetchArt); }
  if (data.type === "error" && (!data.id || data.id === made?.id)) {
    stop();
    made?.reject(new Error(data.message));
    made = null;
    say(ready ? `소리를 만들지 못했습니다: ${data.message}` : `${data.message}. 네트워크를 확인하고 페이지를 새로 고치세요.`);
  }
  if (data.id !== made?.id) return;
  if (data.type === "part") {
    made.parts.push(data);
    if (playing?.job === made) queue(data);
  }
  if (data.type === "end") {
    made.done = true;
    const seconds = made.parts.reduce((sum, p) => sum + p.seconds, 0);
    say(seconds ? `${seconds.toFixed(1)}초 소리를 이 기기에서 ${(data.spent / 1000).toFixed(2)}초에 만들었습니다.` : "읽을 수 있는 글자가 없습니다. 한글이나 숫자를 써 주세요.");
    made.resolve(made);
  }
};
worker.onerror = () => { if (!ready) say("합성에 쓰는 파일을 받지 못했습니다. 네트워크를 확인하고 페이지를 새로 고치세요."); };

async function save() {
  if (!readable()) return say("읽을 글을 써 주세요.");
  try {
    const { parts } = await synthesize().wait;
    if (!parts.length) return;
    const { toWav } = await import("./tiny-ko-tts.js"), wave = new Float32Array(parts.reduce((n, p) => n + p.wave.length, 0));
    let at = 0;
    for (const p of parts) { wave.set(p.wave, at); at += p.wave.length; }
    const link = document.createElement("a");
    link.href = URL.createObjectURL(toWav(wave));
    link.download = `${PEOPLE[voice].name}.wav`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 10000);
    say("WAV 파일로 저장했습니다.");
  } catch { /* 오류는 상태 줄에 적었다 */ }
}

// 글은 주소의 # 뒤에 넣는다. 이 부분은 서버로 가지 않는다.
async function share() {
  const o = options(), q = new URLSearchParams({ v: voice, t: $("text").value });
  for (const id of ["speed", "pitch", "range"]) if (o[id] !== (id === "pitch" ? 0 : 1)) q.set(id, o[id]);
  const link = `${location.origin}${location.pathname}#${q}`;
  try { await navigator.clipboard.writeText(link); say("이 대사와 목소리가 담긴 링크를 복사했습니다."); }
  catch { history.replaceState(null, "", link); say("주소창의 링크를 복사해 주세요. 이 대사와 목소리가 담겨 있습니다."); }
}

// ── 조작 ───────────────────────────────────────────────

const buttons = [...document.querySelectorAll(".times button")];
function choose(v) {
  stop();
  voice = v;
  const person = PEOPLE[v];
  if (!touched) $("text").value = person.hello;      // 대사를 고치기 전에는 저마다 자기 인사말을 한다
  $("name").textContent = person.name;
  $("about").textContent = person.about;
  document.querySelector('meta[name="theme-color"]').content = person.color;
  document.body.dataset.voice = v;
  buttons.forEach((b) => { const on = b.dataset.voice === v; b.setAttribute("aria-checked", on); b.tabIndex = on ? 0 : -1; });
  write();
  fetchArt(v).then(() => { if (voice === v) for (const other of ORDER) figures[other].classList.toggle("on", other === v); });
}
buttons.forEach((b, i) => {
  b.onclick = () => { choose(b.dataset.voice); play(); };
  b.onkeydown = (e) => {
    const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: 2, ArrowUp: 2 }[e.key];
    if (step) { e.preventDefault(); const next = buttons[(i + step) % 3]; choose(next.dataset.voice); next.focus(); }
  };
});

function toggle(name) {
  for (const id of ["lines", "tune"]) {
    const open = id === name && $(id).hidden;
    $(id).hidden = !open;
    $(`open-${id}`).setAttribute("aria-expanded", open);
  }
}
$("open-lines").onclick = () => toggle("lines");
$("open-tune").onclick = () => toggle("tune");

for (const text of LINES) {
  const b = document.createElement("button");
  b.type = "button";
  b.textContent = text;
  b.onclick = () => { stop(); touched = true; $("text").value = text; toggle(); write(); play(); };
  $("lines").append(b);
}

const shown = { speed: (v) => `${v.toFixed(2)}배`, pitch: (v) => `${v > 0 ? "+" : ""}${v} 반음`, range: (v) => `${v.toFixed(2)}배` };
const label = (id) => { $(id).nextElementSibling.textContent = shown[id](+$(id).value); };
for (const id of Object.keys(shown)) {
  $(id).oninput = () => { label(id); stop(); };
  $(id).onchange = play;
  $(id).ondblclick = () => { $(id).value = id === "pitch" ? 0 : 1; label(id); stop(); };
}

$("text").oninput = () => { touched = true; stop(); write(); };
$("text").onkeydown = (e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) { e.preventDefault(); play(); } };
$("play").onclick = () => (playing ? stop() : play());
$("save").onclick = save;
$("share").onclick = share;
addEventListener("resize", write);

const given = new URLSearchParams(location.hash.slice(1));
if (given.get("t")) {
  touched = true;
  $("text").value = given.get("t").slice(0, 1000);
  for (const id of Object.keys(shown)) if (given.has(id) && Number.isFinite(+given.get(id))) $(id).value = given.get(id);
}
Object.keys(shown).forEach(label);
// 처음 만나는 사람은 지금 시각이 정한다.
const hour = new Date().getHours();
choose(PEOPLE[given.get("v")] ? given.get("v") : hour >= 4 && hour < 11 ? "E" : hour >= 11 && hour < 17 ? "H" : "C");
worker.postMessage({ type: "start" });
