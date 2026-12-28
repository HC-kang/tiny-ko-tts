"""고른 목소리로 문장을 읽혀 학습 음성을 만든다(Qwen3-TTS Base, 기준 음성 복제).

mlx-audio의 batch_generate는 음성 복제에서 반복 벌점을 1.5 이상으로 강제하고 묶음을 순서대로 푼다. 여기서는 같은 모델의
구성 요소로 묶음 생성을 직접 돌려, 벌점과 온도를 정할 수 있게 하고 해독도 묶음으로 한다.

    probe   설정별로 끊김 비율과 속도를 잰다.
    make    문장 목록 전체를 만든다. 끝난 문장은 건너뛰므로 중단해도 이어갈 수 있다.
"""
import argparse, hashlib, json, time
from pathlib import Path
import mlx.core as mx
import numpy as np
import soundfile as sf
from voices import BASE, OUT as VOICES_DIR, REFERENCE, load

RATE, FRAME = 24000, 1920    # 코덱 프레임 하나가 80ms다


class Teacher:
    def __init__(self, reference):
        """기준 음성 옆에 같은 이름의 .txt가 있으면 그 글을, 없으면 기준 문장을 읽은 것으로 본다."""
        beside = Path(reference).with_suffix(".txt")
        reference_text = beside.read_text(encoding="utf-8") if beside.exists() else REFERENCE
        self.model = load(BASE)
        audio, rate = sf.read(reference, dtype="float32")
        assert rate == RATE and audio.ndim == 1
        self.audio, self.text = mx.array(audio), reference_text
        embedding = self.model.extract_speaker_embedding(self.audio)
        mx.eval(embedding)
        self.model.extract_speaker_embedding = lambda *_a, **_k: embedding    # 문장마다 다시 계산하지 않는다
        self.config = self.model.config.talker_config

    def _sample(self, logits, temperature, top_k, history=None, penalty=1.0):
        logits = logits[:, -1, :].astype(mx.float32)
        if history is not None:
            logits = mx.where(self.blocked, -mx.inf, logits)
            if penalty != 1.0 and history.shape[1]:
                seen = mx.take_along_axis(logits, history, axis=-1)
                logits = mx.put_along_axis(logits, history, mx.where(seen < 0, seen * penalty, seen / penalty), axis=-1)
        logits = logits / temperature
        kth = mx.sort(logits, axis=-1)[:, -top_k][:, None]
        return mx.random.categorical(mx.where(logits < kth, -mx.inf, logits))[:, None]

    def codes(self, texts, temperature, penalty, seed, top_k=50):
        """문장마다 (코드 [프레임, 16], 스스로 끝냈는지)를 돌려준다."""
        m, c, n = self.model, self.config, len(texts)
        mx.random.seed(seed)
        inputs = m._prepare_batch_inputs(texts, language="korean", ref_audio=self.audio, ref_text=self.text, return_metadata=True)
        embeds, mask = inputs.input_embeds, inputs.attention_mask
        limits = np.array([40 + 5 * len(t) for t in texts])    # 한 글자에 0.4초를 넘으면 멈춘다
        self.blocked = mx.zeros((c.vocab_size,), dtype=mx.bool_)
        self.blocked[c.vocab_size - 1024:] = True
        self.blocked[c.codec_eos_token_id] = False
        cache, code_cache = m.talker.make_cache(), m.talker.code_predictor.make_cache()
        frames, first, ended = [], [], np.zeros(n, dtype=bool)
        length = np.zeros(n, dtype=int)
        done = np.zeros(n, dtype=bool)
        while not done.all():
            logits, hidden = m.talker(embeds, cache=cache, attention_mask=mask)
            history = mx.concatenate(first[-64:], axis=1) if first else mx.zeros((n, 0), dtype=mx.int32)
            token = self._sample(logits, temperature, top_k, history, penalty).astype(mx.int32)
            m._reset_code_cache(code_cache)
            group, state = [token], hidden[:, -1:, :]
            for i in range(c.num_code_groups - 1):
                x = mx.concatenate([state, m.talker.get_input_embeddings()(token)], axis=1) if i == 0 else m.talker.code_predictor.codec_embedding[i - 1](group[-1])
                out, code_cache, _ = m.talker.code_predictor(x, cache=code_cache, generation_step=i)
                group.append(self._sample(out, temperature, top_k).astype(mx.int32))
            embeds = inputs.tts_pad_embed + m._codec_embeds_for_tokens(group)
            mask = mx.concatenate([mask, mx.ones((n, 1))], axis=1)
            step = mx.concatenate(group, axis=1)
            mx.eval(step, embeds)
            first.append(token)
            values = np.array(step)
            stop = values[:, 0] == c.codec_eos_token_id
            ended |= stop & ~done
            done |= stop
            length[~done] += 1
            frames.append(values)
            done |= length >= limits
        stacked = np.stack(frames, axis=1)
        return [(stacked[i, :length[i]], bool(ended[i])) for i in range(n)], np.array(inputs.ref_codes)[0].T

    def decode(self, codes, reference, context=25):
        """기준 음성의 끝 25프레임을 앞에 붙여 함께 풀고 잘라 낸다. 해독기는 앞쪽만 보므로 뒤를 채워도 된다."""
        size = max(len(x) for x in codes)
        batch = np.zeros((len(codes), context + size, 16), dtype=np.int32)
        for i, x in enumerate(codes):
            batch[i, :context], batch[i, context:context + len(x)] = reference[-context:], x
        waves = []
        for start in range(0, len(codes), 8):
            wave = self.model.speech_tokenizer.decoder.chunked_decode(mx.array(batch[start:start + 8]).transpose(0, 2, 1)).squeeze(1)
            mx.eval(wave)
            waves += list(np.array(wave.astype(mx.float32)))
        mx.clear_cache()
        return [w[context * FRAME:(context + len(x)) * FRAME] for w, x in zip(waves, codes)]

    def read(self, texts, temperature=0.9, penalty=1.05, seed=0):
        codes, reference = self.codes(texts, temperature, penalty, seed)
        waves = self.decode([c for c, _ in codes], reference)
        return [(w, ended) for w, (_, ended) in zip(waves, codes)]


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def probe(args):
    teacher = Teacher(args.reference)
    texts = [r["spoken"] if "spoken" in r else r["text"] for r in rows(args.sentences)][:args.count]
    texts.sort(key=len)
    for spec in args.settings:
        temperature, penalty, batch = (float(x) for x in spec.split(","))
        folder = Path(args.output) / spec.replace(",", "_")
        folder.mkdir(parents=True, exist_ok=True)
        start, audio, ended, record = time.time(), 0.0, 0, []
        for s in range(0, len(texts), int(batch)):
            part = texts[s:s + int(batch)]
            for i, (wave, end) in enumerate(teacher.read(part, temperature, penalty, seed=s)):
                sf.write(folder / f"{s + i:04d}.wav", wave, RATE, subtype="PCM_16")
                audio += len(wave) / RATE
                ended += end
                record.append({"file": f"{s + i:04d}.wav", "text": part[i], "ended": end, "seconds": round(len(wave) / RATE, 2)})
        seconds = time.time() - start
        (folder / "index.json").write_text(json.dumps(record, ensure_ascii=False, indent=1))
        print(json.dumps({"setting": spec, "sentences": len(texts), "audio": round(audio, 1), "seconds": round(seconds, 1), "speed": round(audio / seconds, 1),
                          "ended": ended, "peak_gb": round(mx.get_peak_memory() / 1e9, 1)}), flush=True)


def make(args):
    out = Path(args.output)
    (out / "wav").mkdir(parents=True, exist_ok=True)
    journal = out / "generated.jsonl"
    done = {r["id"] for r in rows(journal)} if journal.exists() else set()
    todo = [r for r in rows(args.sentences) if r["id"] not in done and (not args.pilot or r.get("pilot"))]
    if args.ids:
        wanted = set(json.loads(Path(args.ids).read_text()))
        todo = [r for r in rows(args.sentences) if r["id"] in wanted]
    todo.sort(key=lambda r: (len(r["spoken"]), r["id"]))
    batches = [todo[s:s + args.batch] for s in range(0, len(todo), args.batch)]
    print(json.dumps({"todo": len(todo), "done": len(done), "batches": len(batches)}), flush=True)
    if not batches:
        return
    teacher = Teacher(args.reference)
    start, audio = time.time(), 0.0
    with journal.open("a", encoding="utf-8") as stream:
        for k, part in enumerate(batches, 1):
            seed = int(hashlib.sha256(f"{args.attempt}:{part[0]['id']}".encode()).hexdigest()[:8], 16)
            for r, (wave, ended) in zip(part, teacher.read([r["spoken"] for r in part], args.temperature, args.penalty, seed)):
                name = f"{r['id']}.wav"
                if len(wave):
                    sf.write(out / "wav" / (name + ".tmp"), wave, RATE, subtype="PCM_16", format="WAV")
                    (out / "wav" / (name + ".tmp")).replace(out / "wav" / name)
                audio += len(wave) / RATE
                stream.write(json.dumps({"id": r["id"], "attempt": args.attempt, "seed": seed, "ended": ended, "seconds": round(len(wave) / RATE, 2),
                                         "temperature": args.temperature, "penalty": args.penalty}, ensure_ascii=False) + "\n")
            stream.flush()
            if k % 10 == 0 or k == len(batches):
                print(json.dumps({"batch": k, "of": len(batches), "audio_hours": round(audio / 3600, 3), "speed": round(audio / (time.time() - start), 1)}), flush=True)
            if args.max_seconds and time.time() - start > args.max_seconds:
                print("시간 한도에 닿아 멈춘다. 같은 명령으로 이어간다.", flush=True)
                break


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="stage", required=True)
    for name in ("probe", "make"):
        q = sub.add_parser(name)
        q.add_argument("--reference", type=Path, required=True)
        q.add_argument("--sentences", type=Path, required=True)
        q.add_argument("--output", type=Path, required=True)
        if name == "probe":
            q.add_argument("--count", type=int, default=64)
            q.add_argument("--settings", nargs="+", default=["0.9,1.5,16", "0.9,1.05,16", "0.7,1.05,16"], help="온도,반복 벌점,묶음")
        else:
            q.add_argument("--pilot", action="store_true")
            q.add_argument("--ids", type=Path, help="다시 만들 문장 id의 JSON 목록")
            q.add_argument("--attempt", type=int, default=0)
            q.add_argument("--batch", type=int, default=32)
            q.add_argument("--temperature", type=float, default=0.7)
            q.add_argument("--penalty", type=float, default=1.05)
            q.add_argument("--max-seconds", type=float)
    a = p.parse_args()
    probe(a) if a.stage == "probe" else make(a)
