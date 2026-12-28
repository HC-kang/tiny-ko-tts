// 데모의 합성은 여기서 한다. 화면이 멈추지 않게 메인 스레드와 나눈다.
import { TinyKoTTS } from "./tiny-ko-tts.js";

let tts = null, latest = 0;

async function speak({ id, text, options }) {
  let spent = 0, before = performance.now();
  for await (const part of tts.stream(text, options)) {
    if (id !== latest) return;      // 새 요청이 왔다
    spent += performance.now() - before;
    postMessage({ type: "part", id, ...part }, [part.wave.buffer]);
    await new Promise((next) => setTimeout(next));
    before = performance.now();
  }
  if (id === latest) postMessage({ type: "end", id, spent });
}

onmessage = ({ data }) => {
  if (data.id) latest = data.id;
  const failed = (e) => postMessage({ type: "error", id: data.id, message: String(e?.message || e) });
  if (data.type === "start") TinyKoTTS.load({ onProgress: (value) => postMessage({ type: "progress", value }) }).then((made) => { tts = made; postMessage({ type: "ready" }); }).catch(failed);
  if (data.type === "speak") speak(data).catch(failed);
};
