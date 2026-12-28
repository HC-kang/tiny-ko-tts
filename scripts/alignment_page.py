"""정렬 표본을 그림과 소리로 확인한다.

    page   목소리마다 몇 문장을 골라 멜 그림 위에 음소 경계를 그린다. 음소를 누르면 그 구간만 들린다.
    cuts   정렬이 정한 단어 경계에서 소리를 잘라 두세 단어씩 받아쓴다. 경계가 맞으면 잘린 글자가 없어야 한다.
           같은 자리를 일부러 밀어서 자른 것과 견주어, 이 시험이 어긋남을 잡아내는지도 함께 본다(GPU).
"""
import argparse, base64, html, io, json, random, subprocess
from pathlib import Path
import numpy as np

HOP, RATE = 256, 24000
PAUSES = {"<sp>", ",", ".", "?", "!", "…"}


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").split("\n") if line.strip()]


def sample(annotations, split, per_voice, seed):
    chosen = []
    entries = rows(annotations / f"{split}.jsonl")
    for voice in sorted({r["speaker"] for r in entries}):
        chosen += random.Random(seed).sample([r for r in entries if r["speaker"] == voice], per_voice)
    return chosen


def features(annotations, row):
    import torch
    root = Path(json.loads((annotations / "annotations.json").read_text())["acoustic_root"])
    return torch.load(root / row["path"], map_location="cpu", weights_only=True)


def picture(item, row, width=6):
    """멜 그림에 경계(흰 선), 쉼(회색 띠), 음높이(노란 점)를 그린다. 가로 한 프레임이 width 화소다."""
    from PIL import Image, ImageDraw
    from matplotlib import colormaps
    mel = item["mel"].numpy()
    scaled = np.clip((mel - np.percentile(mel, 2)) / (np.percentile(mel, 99.7) - np.percentile(mel, 2)), 0, 1)
    image = Image.fromarray((colormaps["magma"](scaled.T[::-1])[..., :3] * 255).astype(np.uint8)).resize((len(mel) * width, 240), Image.BILINEAR)
    draw, at = ImageDraw.Draw(image, "RGBA"), 0
    for symbol, d in zip(row["symbols"].split(" "), row["durations"]):
        if d and (symbol in PAUSES or symbol.startswith("<")):
            draw.rectangle((at * width, 0, (at + d) * width, 239), fill=(120, 200, 255, 45))
        at += d
        draw.line((at * width, 0, at * width, 239), fill=(255, 255, 255, 190))
    for t, (pitch, voiced, _) in enumerate(item["prosody"].numpy()):
        if voiced > 0.5:
            y = 239 - (pitch + 1.4) / 2.8 * 239
            draw.rectangle((t * width + 1, y - 1, t * width + 4, y + 2), fill=(120, 255, 140, 255))
    return image


def page(a):
    parts = []
    a.output.parent.mkdir(exist_ok=True)
    images = a.annotations / "pictures"
    images.mkdir(exist_ok=True)
    for row in sample(a.annotations, a.split, a.per_voice, a.seed):
        import soundfile as sf
        item = features(a.annotations, row)
        image, sound, png = picture(item, row), io.BytesIO(), io.BytesIO()
        image.save(images / f"{row['id']}.png")
        image.save(png, "PNG")
        sf.write(sound, item["wave"].numpy(), RATE, format="WAV", subtype="PCM_16")
        mp3 = subprocess.run(["ffmpeg", "-v", "error", "-i", "-", "-b:a", "96k", "-f", "mp3", "-"], input=sound.getvalue(), capture_output=True, check=True).stdout
        at, buttons = 0, []
        for symbol, d in zip(row["symbols"].split(" "), row["durations"]):
            if d:
                label = {"<sp>": "쉼", "<bos>": "", "<eos>": ""}.get(symbol, symbol)
                buttons.append(f'<button style="left:{at * 6}px;width:{d * 6}px" data-a="{at * HOP / RATE:.4f}" data-b="{(at + d) * HOP / RATE:.4f}" title="{d}프레임">{html.escape(label)}</button>')
            at += d
        parts.append(f'<section><p><b>{html.escape(row["speaker"])}</b> {html.escape(row["text"])}</p><audio controls src="data:audio/mpeg;base64,{base64.b64encode(mp3).decode()}"></audio>'
                     f'<div class="scroll"><div style="width:{image.width}px"><img alt="멜 그림" src="data:image/png;base64,{base64.b64encode(png.getvalue()).decode()}"><div class="phones">{"".join(buttons)}</div></div></div></section>')
    script = """let stop=0;document.addEventListener("click",e=>{const b=e.target.closest("button[data-a]");if(!b)return;const s=b.closest("section").querySelector("audio");
clearTimeout(stop);s.currentTime=+b.dataset.a;s.play();stop=setTimeout(()=>s.pause(),Math.max(60,1000*(b.dataset.b-b.dataset.a)))});"""
    style = """:root{color-scheme:light dark}body{margin:0;font:15px/1.6 -apple-system,sans-serif}main{max-width:1200px;margin:auto;padding:28px 18px}section{margin:0 0 34px}
.scroll{overflow-x:auto;padding-bottom:6px}img{display:block}.phones{position:relative;height:30px}.phones button{position:absolute;top:0;height:28px;padding:0;border:1px solid #8886;background:none;color:inherit;font-size:14px;cursor:pointer;overflow:hidden}
audio{height:32px;width:min(100%,420px)}p{margin:0 0 6px}"""
    a.output.write_text(f'<!DOCTYPE html><html lang="ko"><meta charset="utf-8"><title>정렬 확인</title><style>{style}</style><main><h1>정렬 확인</h1>'
                        f'<p>흰 선이 음소 경계, 파란 띠가 쉼, 초록 점이 음높이다. 아래 음소를 누르면 그 구간만 들린다.</p>{"".join(parts)}</main><script>{script}</script></html>', encoding="utf-8")
    print(a.output, f"{a.output.stat().st_size / 1e6:.1f} MB")


def cut_errors(said, heard):
    """자른 조각의 음절 오류. 받아쓰기는 문장 중간에서 끊긴 소리에 뒷말을 지어 붙이므로, 끝에 덧붙은 음절은 세지 않는다."""
    from speech_metrics import hangul
    from tiny_ko_tts.g2p import pronounce
    from tiny_ko_tts.normalize import spoken
    a, b = (hangul(pronounce(x)) if x.strip() else "" for x in (said, spoken(heard) if heard.strip() else ""))
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        previous, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (x != y))
    return min(row), len(a)


def cuts(a):
    import soundfile as sf
    from speech_metrics import transcribe
    from tiny_ko_tts.text import phonemize
    folder = a.annotations / "cuts"
    folder.mkdir(exist_ok=True)
    jobs = []
    for row in sample(a.annotations, a.split, a.per_voice, a.seed):
        words, symbols = phonemize(row["text"]).spoken.split(), row["symbols"].split(" ")
        ends = np.cumsum(row["durations"])
        # 단어 사이의 토큰은 하나다. 단어 k의 끝은 k번째 쉼 토큰의 앞이다.
        gaps = [i for i, s in enumerate(symbols) if s in PAUSES]
        if len(gaps) != len(words) - (symbols[-2] not in PAUSES):
            continue
        starts = [int(ends[0])] + [int(ends[i]) for i in gaps]
        stops = [int(ends[i - 1]) for i in gaps] + [int(ends[-1])]
        wave = features(a.annotations, row)["wave"].numpy()
        for k in range(0, len(words) - 2, 3):
            jobs.append((row, k, " ".join(words[k:k + 3]), starts[k], stops[k + 2], wave))
    jobs = random.Random(a.seed).sample(jobs, min(a.count, len(jobs)))
    for shift in a.shifts:
        paths, wrong, size = [], 0, 0
        for row, k, _, start, stop, wave in jobs:
            s, e = max(0, start + shift) * HOP, max(0, stop + shift) * HOP
            clip = wave[s:e].copy()
            edge = min(120, len(clip) // 4)
            clip[:edge] *= np.linspace(0, 1, edge)
            clip[-edge:] *= np.linspace(1, 0, edge)
            path = folder / f"{row['id']}-{k}-{shift}.wav"
            sf.write(path, np.pad(clip, (6000, 6000)), RATE)
            paths.append(path)
        per_voice, bad = {}, []
        for (row, _, text, *_), heard in zip(jobs, transcribe(paths)):
            e, n = cut_errors(text, heard["text"])
            v = per_voice.setdefault(row["speaker"], [0, 0])
            v[0], v[1], wrong, size = v[0] + e, v[1] + n, wrong + e, size + n
            if e:
                bad.append((text, heard["text"]))
        print(json.dumps({"shift_ms": round(shift * HOP / RATE * 1000), "clips": len(jobs), "cer": round(wrong / size, 4), "by_voice": {k: round(x / y, 4) for k, (x, y) in per_voice.items()},
                          "perfect": len(jobs) - len(bad), "examples": bad[:8] if shift == 0 else None}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("page", "cuts"))
    p.add_argument("--annotations", type=Path, required=True)
    p.add_argument("--split", default="train")
    p.add_argument("--per-voice", type=int, default=4)
    p.add_argument("--count", type=int, default=90)
    p.add_argument("--shifts", nargs="+", type=int, default=[0, -3, 3, -6, 6])
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--output", type=Path, default=Path("listen/alignment.html"))
    a = p.parse_args()
    page(a) if a.stage == "page" else cuts(a)
