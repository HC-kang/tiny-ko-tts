// 브라우저에서 한국어를 읽는다. 서버가 필요 없다.
//
//     import { TinyKoTTS } from "https://hc-kang.github.io/tiny-ko-tts/js/tiny-ko-tts.js";
//     const tts = await TinyKoTTS.load();
//     await tts.play("예약은 12월 27일 오후 3시입니다.", { voice: "C" });
//
// 글이 조금씩 나올 때(언어 모델의 출력)는 글 대신 그 조각을 차례로 내는 것을 넘긴다. 문장이 끝나기 전에 읽기 시작한다.
//
//     await tts.play(answer);      // 비동기 제너레이터나 ReadableStream
//
// speak()는 소리와 함께 글자마다의 시각과 음높이를 돌려준다. 자막을 맞출 때 쓴다.
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.wasm.min.mjs";
import { AHEAD, Incoming, phonemize, sentences, shorter } from "./frontend.js";

const RUNTIME = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
const MODEL = new URL("../assets/tiny-ko-tts-int8.onnx.gz", import.meta.url).href;
const CACHE = "tiny-ko-tts-1.0.0", RATE = 24000, HOP = 256, MAX_TOKENS = 512, MAX_FRAMES = 3000, PEAK = 0.99;
const FADE = 240, SEARCH = 144;      // 조각을 10ms 겹쳐 잇고, 파형이 맞는 자리를 앞뒤 6ms에서 찾는다
const GATHER = 50;      // 밀린 글 조각을 모으는 시간의 한도(ms)
export const VOICES = ["C", "E", "H"];

async function download(url, onProgress) {
  const cache = await globalThis.caches?.open(CACHE).catch(() => null);
  const kept = await cache?.match(url);
  if (kept) return new Uint8Array(await kept.arrayBuffer());
  const answer = await fetch(url);
  if (!answer.ok) throw new Error(`모델 파일을 받지 못했습니다(HTTP ${answer.status})`);
  const size = Number(answer.headers.get("content-length")) || 7002003, parts = [];
  let got = 0;
  for (const reader = answer.body.getReader(); ;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    onProgress?.(Math.min(1, (got += value.length) / size));
  }
  const bytes = new Uint8Array(await new Blob(parts).arrayBuffer());
  await cache?.put(url, new Response(bytes)).catch(() => {});
  return bytes;
}

const row = (list) => new ort.Tensor("int64", BigInt64Array.from(list, BigInt), [1, list.length]);
const number = (value) => new ort.Tensor("float32", Float32Array.of(value), [1]);

/** 한 구간의 음높이(Hz). 울리지 않으면 null이다. 8kHz로 줄여 자기상관으로 잰다. */
function pitchOf(low, begin, end) {
  const rate = RATE / 3, size = 320, from = Math.floor((begin + (end - begin) * 0.25) * rate), to = Math.ceil((begin + (end - begin) * 0.9) * rate), found = [];
  for (let at = Math.max(0, from - size / 4); at + size + 110 < low.length && at < Math.max(from + 1, to - size / 2); at += 80) {
    const score = [];
    let best = 0;
    for (let lag = 18; lag <= 108; lag++) {
      let same = 0, a = 0, b = 0;
      for (let i = at; i < at + size; i++) { same += low[i] * low[i + lag]; a += low[i] * low[i]; b += low[i + lag] * low[i + lag]; }
      best = Math.max(best, (score[lag] = a > 1e-4 && b > 1e-4 ? same / Math.sqrt(a * b) : 0));
    }
    if (best < 0.6) continue;
    for (let lag = 19; lag < 108; lag++)      // 배음에 속지 않게 가장 높은 값에 가까운 첫 봉우리를 고른다
      if (score[lag] > best * 0.9 && score[lag] >= score[lag - 1] && score[lag] >= score[lag + 1]) {
        const bend = score[lag - 1] - 2 * score[lag] + score[lag + 1];
        found.push(rate / (lag + (bend ? (score[lag - 1] - score[lag + 1]) / (2 * bend) : 0)));
        break;
      }
  }
  return found.length ? found.sort((x, y) => x - y)[found.length >> 1] : null;
}

/** 토큰마다의 길이를 글자마다의 시각으로 모으고 음높이를 잰다. 쉼은 char가 빈 문자열이다. from과 to(초) 사이의 글자만 낸다. */
function timeline(phones, frames, wave, from = 0, to = Infinity) {
  const chars = [...phones.pronounced], marks = [], low = new Float32Array(Math.floor(wave.length / 3));
  for (let i = 0; i < low.length; i++) low[i] = (wave[3 * i] + wave[3 * i + 1] + wave[3 * i + 2]) / 3;
  let at = 0;
  phones.owner.forEach((owner, k) => {
    const end = at + (frames[k] * HOP) / RATE, last = marks.at(-1);
    if (owner >= 0 && last?.owner === owner) last.end = end;
    else if (owner >= 0) marks.push({ char: chars[owner], owner, begin: at, end });
    else if (k && k < phones.owner.length - 1) marks.push({ char: "", owner, begin: at, end });
    at = end;
  });
  return marks.filter(({ begin, end }) => begin > from - 1e-6 && end < to + 1e-6).map(({ char, begin, end }) => ({ char, begin, end, pitch: /[가-힣]/.test(char) ? pitchOf(low, begin, end) : null }));
}

function limited(wave) {
  let loudest = 0;
  for (const x of wave) loudest = Math.max(loudest, Math.abs(x));
  return loudest > PEAK ? wave.map((x) => (x * PEAK) / loudest) : wave;
}

/** 단어나 구두점 하나하나가 끝나는 토큰의 자리. 3은 단어 사이, 5-16은 구두점이다. */
const breaks = (phones) => phones.ids.flatMap((id, i) => (id === 3 || (id >= 5 && id <= 16) || i === phones.ids.length - 2 ? [i] : []));
const count = (words) => { const phones = phonemize(words.join(" ")); return phones.empty ? 0 : breaks(phones).length; };

/** 따로 합성한 조각을 이어 붙인다. 다음 조각과 겹칠 끝 10ms는 내보내지 않고 들고 있는다. */
class Joiner {
  held = new Float32Array(0);

  /** wave[begin, end)를 앞 조각 뒤에 잇는다. begin 앞의 소리는 앞 조각과 같은 말이라서 겹치는 데 쓴다. origin은 돌려주는 소리의 첫 표본이 wave의 어디인지다. */
  add(wave, begin, end, last) {
    const { held } = this, size = held.length;
    let origin = begin - size;
    if (size && begin >= size + SEARCH) {
      let best = -Infinity;
      for (let at = begin - size - SEARCH; at <= Math.min(begin - size + SEARCH, end - size); at += 4) {
        let same = 0, power = 0;
        for (let i = 0; i < size; i++) { same += held[i] * wave[at + i]; power += wave[at + i] ** 2; }
        const alike = same / (Math.sqrt(power) + 1e-3);
        if (alike > best) { best = alike; origin = at; }
      }
    }
    const piece = new Float32Array(end - origin), blend = origin >= 0 && size && begin >= size + SEARCH;
    piece.set(wave.subarray(Math.max(0, blend ? origin : begin), end), blend ? 0 : size);
    for (let i = 0; i < size; i++) piece[i] = blend ? held[i] * (1 - i / (size - 1)) + piece[i] * (i / (size - 1)) : held[i];
    const keep = last ? 0 : Math.min(FADE, piece.length);
    this.held = piece.slice(piece.length - keep);
    return { piece: piece.slice(0, piece.length - keep), origin };
  }
}

/** 글 조각을 뒤에서 미리 받아 둔다. 합성하는 사이에 들어온 조각은 한꺼번에 낸다. */
async function* gathered(source) {
  const reader = source.getReader?.(), from = reader ?? source[Symbol.asyncIterator]?.() ?? source[Symbol.iterator]();
  let waiting = "", over = false, failed = null, wake = () => {};
  (async () => {
    for (;;) {
      const { done, value } = await (reader ? reader.read() : from.next());
      if (done || over) return;
      waiting += value;
      wake();
    }
  })().catch((e) => { failed = e; }).finally(() => { over = true; wake(); });
  try {
    for (;;) {
      while (!waiting && !over) await new Promise((go) => { wake = go; });
      // 합성하느라 밀린 조각은 태스크마다 하나씩 온다. 더 오지 않을 때까지 받되, 가려진 탭에서 타이머가 늦으면 조각이 끊이지 않을 수 있어 한도를 둔다
      for (let size = -1, until = performance.now() + GATHER; size !== waiting.length && !over && performance.now() < until;) {
        size = waiting.length;
        await new Promise((next) => setTimeout(next));
      }
      const piece = waiting;
      waiting = "";
      if (piece) yield piece;
      else if (failed) throw failed;
      else return;
    }
  } finally {
    if (!over) { over = true; reader ? reader.cancel().catch(() => {}) : from.return?.(); }
  }
}

export class TinyKoTTS {
  /** 모델을 받는다. 두 번째부터는 브라우저에 저장해 둔 것을 쓴다. onProgress는 0에서 1까지의 값을 받는다. */
  static async load({ model = MODEL, onProgress } = {}) {
    ort.env.wasm.numThreads = 1;      // 스레드에는 GitHub Pages에서 붙일 수 없는 응답 헤더가 필요하다
    ort.env.wasm.wasmPaths = RUNTIME;
    let bytes = await download(model, onProgress);
    if (bytes[0] === 0x1f && bytes[1] === 0x8b)      // 서버가 이미 풀어서 주기도 한다
      bytes = new Uint8Array(await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
    return new TinyKoTTS(await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] }));
  }

  constructor(session) { this.session = session; this.sampleRate = RATE; this.voices = VOICES; }

  /** 만드는 대로 { text, wave, marks, seconds }를 차례로 낸다. wave를 이어 붙이면 글 전체의 소리다.
   *  text가 글이면 문장마다 낸다. 글 조각을 차례로 내는 것(이터레이터, 비동기 이터레이터, ReadableStream)이면 문장이 끝나기를
   *  기다리지 않고, 뒤 단어가 두 개 들어온 단어까지 읽는다. 조각은 단어 가운데에서 끊겨도 된다.
   *  voice "C" "E" "H", speed 0.25-4, pitch 반음, range 억양의 폭(1이 기본). */
  async *stream(text, { voice = "C", speed = 1, pitch = 0, range = 1 } = {}) {
    if (!VOICES.includes(voice)) throw new Error(`목소리는 ${VOICES.join(", ")} 중 하나여야 합니다`);
    if (!(speed >= 0.25 && speed <= 4 && range >= 0 && range <= 3 && Number.isFinite(pitch))) throw new Error("speed는 0.25-4, range는 0-3이어야 합니다");
    const render = (phones) => this.#render(phones, VOICES.indexOf(voice), speed, pitch, range);
    if (typeof text === "string") {
      for (const sentence of sentences(text)) yield* this.#read(sentence, render);
      return;
    }
    const incoming = new Incoming(), joiner = new Joiner();
    for await (const piece of gathered(text)) for (const { words, ended } of incoming.feed(piece)) yield* this.#advance(incoming, joiner, words, ended, render);
    for (const { words, ended } of incoming.feed("", true)) yield* this.#advance(incoming, joiner, words, ended, render);
  }

  /** 토큰 한 묶음 -> { wave, frames }. 한 번에 만들 수 있는 길이를 넘으면 null이다. */
  async #render(phones, voice, speed, pitch, range) {
    if (phones.ids.length > MAX_TOKENS) return null;
    const { audio, durations } = await this.session.run({
      tokens: row(phones.ids), stress: row(phones.stress), voice: new ort.Tensor("int64", BigInt64Array.of(BigInt(voice)), [1]),
      speed: number(speed), pitch_shift: number((pitch * Math.log(2)) / 12), pitch_range: number(range),
    });
    const frames = Array.from(durations.data, Number);
    return frames.reduce((a, b) => a + b, 0) <= MAX_FRAMES ? { wave: limited(Float32Array.from(audio.data)), frames } : null;
  }

  async *#read(text, render) {
    const phones = phonemize(text);
    if (phones.empty) return;
    const made = await render(phones);
    if (made) yield { text, wave: made.wave, seconds: made.wave.length / RATE, marks: timeline(phones, made.frames, made.wave), pronounced: phones.pronounced };
    else for (const part of shorter(text)) yield* this.#read(part, render);
  }

  /** 새로 읽어도 되는 단어까지, 앞 단어와 미리 본 단어를 함께 합성하고 새 단어의 자리만 낸다. */
  async *#advance(incoming, joiner, words, ended, render) {
    const goal = ended ? words.length : words.length - AHEAD;
    while (incoming.said < goal) {
      let found = null, see = words.length, stop = goal;
      while (!found) {
        const { start, said } = incoming;
        stop = see === words.length ? goal : Math.max(said + 1, see - AHEAD);
        found = await this.#words(words.slice(start, see), said - start, stop - start, render);
        if (found) break;
        if (see > said + 1) see = Math.max(said + 1, (said + see) >> 1);      // 너무 길다. 뒤를 줄이고, 그래도 길면 앞을 버린다
        else if (start < said) incoming.start = said;
        else throw new Error(`한 단어가 너무 깁니다: ${words[said].slice(0, 40)}`);
      }
      const text = words.slice(incoming.said, stop).join(" "), { phones, frames, wave, begin, end } = found;
      incoming.said = stop;
      if (stop - incoming.start > 24) incoming.start = stop - 8;      // 긴 문장에서 같은 앞말을 끝없이 다시 만들지 않는다
      const { piece, origin } = joiner.add(wave, begin, end, ended && stop === words.length), seconds = piece.length / RATE;
      if (!piece.length) continue;
      const marks = phones.empty ? [] : timeline(phones, frames, wave, begin / RATE, end / RATE).map((m) => ({ ...m, begin: m.begin - origin / RATE, end: m.end - origin / RATE }));
      yield { text, wave: piece, seconds, marks, pronounced: marks.map((m) => m.char || " ").join("").trim() };
    }
  }

  /** 단어들을 함께 합성하고 [said, stop)번째 단어가 소리의 어디인지 찾는다. 너무 길면 null이다. */
  async #words(words, said, stop, render) {
    const phones = phonemize(words.join(" "));
    if (phones.empty) return { phones, frames: [], wave: new Float32Array(0), begin: 0, end: 0 };
    const made = await render(phones);
    if (!made) return null;
    const ends = [0], stops = new Set(breaks(phones));
    made.frames.reduce((at, n, i) => { if (stops.has(i)) ends.push((at + n) * HOP); return at + n; }, 0);
    const place = (n) => ends[Math.min(n ? count(words.slice(0, n)) : 0, ends.length - 1)], begin = place(said);
    return { ...made, phones, begin, end: stop === words.length ? made.wave.length : Math.max(begin, place(stop)) };
  }

  /** 글 전체를 한 번에 만든다: { wave, sampleRate, seconds, marks } */
  async speak(text, options) {
    const waves = [], marks = [];
    let length = 0;
    for await (const part of this.stream(text, options)) {
      const at = length / RATE;
      marks.push(...part.marks.map((m) => ({ ...m, begin: m.begin + at, end: m.end + at })));
      waves.push(part.wave);
      length += part.wave.length;
    }
    if (!waves.length) throw new Error("읽을 글자가 없습니다");
    const wave = new Float32Array(length);
    let at = 0;
    for (const w of waves) { wave.set(w, at); at += w.length; }
    return { wave, sampleRate: RATE, seconds: length / RATE, marks };
  }

  /** 만드는 대로 바로 들려준다. text는 stream()과 같다. 끝까지 나오면 약속이 풀린다. 브라우저 규칙 때문에 누르기 같은 조작 안에서 불러야 한다. */
  async play(text, options) {
    const context = (this.context ??= new AudioContext({ sampleRate: RATE })), gain = context.createGain(), soft = 0.008;
    context.resume();
    gain.connect(context.destination);
    let at = 0, ended = null;
    for await (const { wave } of this.stream(text, options)) {
      const buffer = context.createBuffer(1, wave.length, RATE), node = context.createBufferSource(), late = at < context.currentTime + soft;
      buffer.copyToChannel(wave, 0);
      node.buffer = buffer;
      node.connect(gain);
      gain.gain.cancelScheduledValues(0);
      if (late) {      // 처음이거나, 글이 늦게 와서 소리가 끊겼다
        at = Math.ceil((context.currentTime + 0.02) * RATE) / RATE;
        gain.gain.setValueAtTime(0, at);
        gain.gain.linearRampToValueAtTime(1, at + soft);
      } else gain.gain.setValueAtTime(1, context.currentTime);
      node.start(at);
      at += wave.length / RATE;
      gain.gain.setValueAtTime(1, Math.max(at - soft, context.currentTime));      // 다음 조각이 제때 오지 않으면 부드럽게 끊는다. 제때 오면 취소한다
      gain.gain.linearRampToValueAtTime(0, at);
      ended = new Promise((resolve) => { node.onended = resolve; });
    }
    await ended;
  }
}

/** Float32 소리를 16비트 모노 WAV 파일(Blob)로 바꾼다. */
export function toWav(wave, rate = RATE) {
  const view = new DataView(new ArrayBuffer(44 + wave.length * 2));
  const put = (at, s) => [...s].forEach((c, i) => view.setUint8(at + i, c.charCodeAt(0)));
  put(0, "RIFF"); view.setUint32(4, 36 + wave.length * 2, true); put(8, "WAVEfmt "); view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, rate, true); view.setUint32(28, rate * 2, true); view.setUint16(32, 2, true); view.setUint16(34, 16, true); put(36, "data"); view.setUint32(40, wave.length * 2, true);
  wave.forEach((x, i) => view.setInt16(44 + 2 * i, Math.round(Math.max(-1, Math.min(1, x)) * 32767), true));
  return new Blob([view], { type: "audio/wav" });
}
