// 브라우저에서 한국어를 읽는다. 서버가 필요 없다.
//
//     import { TinyKoTTS } from "https://hc-kang.github.io/tiny-ko-tts/js/tiny-ko-tts.js";
//     const tts = await TinyKoTTS.load();
//     await tts.play("예약은 12월 27일 오후 3시입니다.", { voice: "C" });
//
// speak()는 소리와 함께 글자마다의 시각과 음높이를 돌려준다. 자막을 맞출 때 쓴다.
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.wasm.min.mjs";
import { phonemize, sentences, shorter } from "./frontend.js";

const RUNTIME = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
const MODEL = new URL("../assets/tiny-ko-tts-int8.onnx.gz", import.meta.url).href;
const CACHE = "tiny-ko-tts-1.0.0", RATE = 24000, HOP = 256, MAX_TOKENS = 512, MAX_FRAMES = 3000, PEAK = 0.99;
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

/** 토큰마다의 길이를 글자마다의 시각으로 모으고 음높이를 잰다. 쉼은 char가 빈 문자열이다. */
function timeline(phones, frames, wave) {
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
  return marks.map(({ char, begin, end }) => ({ char, begin, end, pitch: /[가-힣]/.test(char) ? pitchOf(low, begin, end) : null }));
}

function limited(wave) {
  let loudest = 0;
  for (const x of wave) loudest = Math.max(loudest, Math.abs(x));
  return loudest > PEAK ? wave.map((x) => (x * PEAK) / loudest) : wave;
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

  /** 문장마다 { text, wave, marks, seconds }를 차례로 낸다. 긴 글은 첫 문장부터 바로 들려줄 수 있다.
   *  voice "C" "E" "H", speed 0.25-4, pitch 반음, range 억양의 폭(1이 기본). */
  async *stream(text, { voice = "C", speed = 1, pitch = 0, range = 1 } = {}) {
    if (!VOICES.includes(voice)) throw new Error(`목소리는 ${VOICES.join(", ")} 중 하나여야 합니다`);
    if (!(speed >= 0.25 && speed <= 4 && range >= 0 && range <= 3 && Number.isFinite(pitch))) throw new Error("speed는 0.25-4, range는 0-3이어야 합니다");
    for (const sentence of sentences(text)) yield* this.#read(sentence, VOICES.indexOf(voice), speed, pitch, range);
  }

  async *#read(text, voice, speed, pitch, range) {
    const phones = phonemize(text);
    if (phones.empty) return;
    if (phones.ids.length <= MAX_TOKENS) {
      const { audio, durations } = await this.session.run({
        tokens: row(phones.ids), stress: row(phones.stress), voice: new ort.Tensor("int64", BigInt64Array.of(BigInt(voice)), [1]),
        speed: number(speed), pitch_shift: number((pitch * Math.log(2)) / 12), pitch_range: number(range),
      });
      const frames = Array.from(durations.data, Number);
      if (frames.reduce((a, b) => a + b, 0) <= MAX_FRAMES) {
        const wave = limited(Float32Array.from(audio.data));
        yield { text, wave, seconds: wave.length / RATE, marks: timeline(phones, frames, wave), pronounced: phones.pronounced };
        return;
      }
    }
    for (const part of shorter(text)) yield* this.#read(part, voice, speed, pitch, range);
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

  /** 만들어서 바로 들려준다. 끝까지 나오면 약속이 풀린다. 브라우저 규칙 때문에 누르기 같은 조작 안에서 불러야 한다. */
  async play(text, options) {
    this.context ??= new AudioContext();
    this.context.resume();
    const { wave } = await this.speak(text, options), buffer = this.context.createBuffer(1, wave.length, RATE), node = this.context.createBufferSource();
    buffer.copyToChannel(wave, 0);
    node.buffer = buffer;
    node.connect(this.context.destination);
    node.start();
    return new Promise((resolve) => { node.onended = resolve; });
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
