# tiny-ko-tts

[![파랑, 노랑, 주황 바탕에 굵은 선으로 그린 세 사람과 tiny-ko-tts 글자](web/og.png)](https://hc-kang.github.io/tiny-ko-tts/)

브라우저와 CPU에서 도는 한국어 음성 합성 모델이다. 8.6MB 파일 하나에 목소리 셋이 들어 있고, 서버나 API 키 없이 기기 안에서 24kHz 소리를 만든다. ([English](#english))

**[데모에서 들어 보기](https://hc-kang.github.io/tiny-ko-tts/)** / [모델 내려받기](https://github.com/HC-kang/tiny-ko-tts/releases/latest) / [모델 카드](docs/model-card.md)

- 차분하게 안내하는 목소리 셋, 새벽과 오후와 노을을 고를 수 있다. 셋 다 글 설명으로 새로 만든 가상 목소리다.
- 날짜, 시각, 금액, 전화번호, 단위, 혈압과 검사 수치, 영어 약어를 스스로 풀어 읽는다. "1정"은 "한 정", "150mg/dL"는 "백오십 밀리그램 퍼 데시리터"로 읽는다.
- 속도, 음높이, 억양의 폭을 조절할 수 있다.
- 언어 모델이 글을 쓰는 동안 문장이 끝나기를 기다리지 않고 단어마다 읽을 수 있다.
- 브라우저 모듈은 글자마다의 시각과 음높이도 돌려준다. 데모의 대사가 읽는 자리를 따라가는 것도 그 값으로 한다.
- 코드, 모델, 캐릭터 그림 모두 Apache-2.0이라 상업적으로 쓸 수 있다.

![세 사람이 차례로 말하고, 대사가 읽는 자리를 따라 진해지는 데모 화면](media/demo.webp)

## 써 보기

### 웹 페이지

```js
import { TinyKoTTS } from "https://hc-kang.github.io/tiny-ko-tts/js/tiny-ko-tts.js";

const tts = await TinyKoTTS.load();      // 처음 한 번 7MB를 받고, 다음부터는 저장해 둔 것을 쓴다
button.onclick = () => tts.play("예약은 12월 27일 오후 3시입니다.", { voice: "C" });
```

소리와 글자의 시각이 함께 필요하면 `speak()`를 쓴다.

```js
const { wave, sampleRate, marks } = await tts.speak("안녕하세요.", { voice: "C" });
// marks: [{ char: "안", begin: 0.107, end: 0.245, pitch: 177.2 }, ...]
```

긴 글은 `for await (const part of tts.stream(글))`로 문장마다 받을 수 있다. 직접 호스팅하려면 `web/js/`와 모델 파일을 함께 올린다.

언어 모델의 답처럼 글이 조금씩 나오면, 글 대신 그 조각을 차례로 내는 것(비동기 이터레이터나 `ReadableStream`)을 넘긴다. 뒤 단어가 두 개 들어온 단어부터 읽으므로 문장이 끝나기를 기다리지 않는다.

```js
const answer = (await fetch("/chat")).body.pipeThrough(new TextDecoderStream());
await tts.play(answer, { voice: "E" });
```

### Python

Python 3.10부터 쓸 수 있다. numpy와 onnxruntime만 설치된다.

```sh
pip install git+https://github.com/HC-kang/tiny-ko-tts
curl -LO https://github.com/HC-kang/tiny-ko-tts/releases/latest/download/tiny-ko-tts-int8.onnx
python -m tiny_ko_tts.onnx_infer --model tiny-ko-tts-int8.onnx \
  --text "안녕하세요. 예약은 12월 27일 오후 3시입니다." --voice C --output hello.wav
```

```python
from tiny_ko_tts.onnx_infer import Synthesizer, write_wav

tts = Synthesizer("tiny-ko-tts-int8.onnx")
wave = tts.speak("혈압약은 하루 2번, 1정씩 드세요.", voice="H", speed=1.0)
write_wav("dose.wav", wave, tts.sample_rate)
```

글이 조금씩 나올 때는 `stream()`에 그 조각을 차례로 내는 이터레이터를 넘긴다. 조각은 단어 가운데에서 끊겨도 된다.

```python
for wave in tts.stream(answer_pieces, voice="E"):     # wave는 float32 배열. 차례로 이어서 재생한다
    speaker.write(wave)
```

글이 말보다 늦게 나오면 소리가 문장 가운데에서 끊긴다. 말은 1초에 두 단어 남짓 나간다.

### 목소리

| 이름 | `voice` | ONNX 번호 | 설명 |
|---|---|---|---|
| 새벽 | `"E"` | 1 | 담백한 안내 방송 여성 |
| 오후 | `"H"` | 2 | 편안한 20대 후반 남성 |
| 노을 | `"C"` | 0 | 낮고 믿음직한 40대 여성 |

## 잰 값

합성한 소리를 Whisper large-v3-turbo로 받아써서 틀린 음절의 비율(문자 오류율)을 셌다. 낮을수록 또렷하다.

| 문자 오류율 | 새벽 | 오후 | 노을 |
|---|---|---|---|
| 일반 160문장 | 0.13% | 0.08% | 0.06% |
| 의료와 상담 120문장 | 0.51% | 0.40% | 0.34% |

| 항목 | 값 |
|---|---|
| CPU 속도(Apple M5 Max, 스레드 1개) | 실시간의 135배 |
| 파일 크기 | 8.62MB |
| 파라미터 | 4,550,347 |

- 표의 값은 모두 INT8 모델로 쟀다.
- 평가 문장은 학습 문장과 겹치지 않지만 만든 방법이 같다. 그래서 다른 글에서는 오류율이 더 높을 수 있다.
- 자연스러움을 나타내는 값이 아니다. 듣고 판단하는 것이 좋다.

잰 방법, 95% 구간, 교사 모델과의 비교는 [모델 카드](docs/model-card.md)에 있다.

## 한계

- 드문 진료과와 병 이름은 다른 말로 들릴 수 있다. 약 용량과 예약 시각처럼 틀리면 안 되는 내용은 글로도 함께 보여 준다.
- 감정이나 말투를 고르는 입력은 없다. 한자는 읽지 못하고 건너뛴다.
- 데모는 Mac의 Chrome과 WebKit(Safari의 엔진)에서 확인했다. 휴대폰에서는 아직 재지 않았다.

## ONNX를 직접 부르기

| 입력 | 형 | 뜻 |
|---|---|---|
| `tokens` | int64 [1, 길이] | 자모와 구두점 번호 |
| `stress` | int64 [1, 길이] | 항상 0 |
| `voice` | int64 [1] | C=0, E=1, H=2 |
| `speed` | float32 [1] | 0.25-4. 클수록 빠르다 |
| `pitch_shift` | float32 [1] | 로그 음높이에 더하는 값. 0.058이 반음쯤이다 |
| `pitch_range` | float32 [1] | 억양의 폭. 1이 기본이다 |

출력은 `audio`(24kHz 모노)와 `durations`(토큰마다의 길이, 10.67ms 단위)다. 토큰은 이 저장소의 발음 처리(Python은 `tiny_ko_tts.text`, 브라우저는 `web/js/frontend.js`)로 만들어야 한다.

## 만든 방법

[풀잎TTS](https://github.com/heavyrain39/PulipTTS)를 보고 한번 만들어 봤다. 발음 규칙과 영어 사전의 일부는 풀잎TTS의 코드(Apache-2.0)를 고쳐 썼다.

Qwen3-TTS로 가상 목소리 셋을 만들고, 그 목소리로 읽은 74시간 분량을 작은 모델에 학습했다. 교사 음성을 만들고 학습하는 일은 모두 노트북 한 대(Apple M5 Max)에서 했다. 학습에 실제 사람의 녹음은 쓰지 않았다.

- [데이터](docs/data.md): 문장과 음성의 출처, 라이선스, 버린 수
- [재현 방법](docs/reproduce.md): 음성 생성, 정렬, 학습, 변환, 평가

## 라이선스

코드, 모델, 캐릭터 그림은 모두 [Apache-2.0](LICENSE)이다. 그 밖에 바탕이 된 코드와 모델은 [NOTICE](NOTICE)에 있다.

실제 사람을 사칭하거나 속이는 일에 쓰지 않는다. 듣는 사람에게 합성한 소리라고 알린다.

## English

tiny-ko-tts is a Korean text-to-speech model that runs in the browser and on CPU. One 8.6MB INT8 ONNX file holds three calm voices (Saebyeok, Ohu and Noeul: dawn, afternoon and sunset) and produces 24kHz mono audio. No server or API key is needed, and in the demo your text never leaves your device.

It reads dates, times, prices, phone numbers, units, lab values and common English acronyms in Korean. The browser module also returns the start time, end time and pitch of every syllable, which is how the text follows the voice in the [demo](https://hc-kang.github.io/tiny-ko-tts/). Text can also arrive in pieces, for example from a language model: pass an iterator or a `ReadableStream` and each word is spoken as soon as the two words after it are known.

On a fixed set of 160 held-out sentences the character error rate is 0.06-0.13%, measured by transcribing the audio with Whisper large-v3-turbo. This measures clarity, not naturalness. See the code samples above, and the [model card](docs/model-card.md) for methods and limits.

The voices were designed from text descriptions. No recordings of real people were used for training. Code, weights and character art are licensed under [Apache-2.0](LICENSE).
