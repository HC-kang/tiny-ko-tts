"""data/voices의 후보를 재고 listen/voices.html을 만든다. 소리는 파일 안에 넣어 그대로 열면 들린다."""
import argparse, base64, html, json, subprocess
from pathlib import Path
from speech_metrics import acoustics_many, edits, hangul, transcribe
from voices import LINES, OUT, REFERENCE, VOICES


def mp3(path):
    """후보끼리 음량 차이가 판단을 흐리지 않게 -20 LUFS로 맞춘다(비교용 사본만)."""
    data = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-af", "loudnorm=I=-20:TP=-2:LRA=11", "-ar", "24000", "-b:a", "96k", "-f", "mp3", "-"],
                          capture_output=True, check=True).stdout
    return "data:audio/mpeg;base64," + base64.b64encode(data).decode()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--picks", type=json.loads, required=True)
    picks = p.parse_args().picks
    paths = [OUT / f"lines/{v}{i}.wav" for v in picks for i in range(len(LINES))]
    measured = dict(zip(paths, acoustics_many(paths, 12)))
    heard = dict(zip(paths, transcribe(paths)))
    report, cards = {}, []
    for v, seed in picks.items():
        rows, errors, letters, speech, f0 = [], 0, 0, 0.0, []
        for i, (label, text) in enumerate(LINES):
            path = OUT / f"lines/{v}{i}.wav"
            m = measured[path]
            letters += len(hangul(text))
            speech += m["speech_seconds"] - m["pause_total"]
            f0.append(m["f0_median"])
            report.setdefault(v, {})[label] = {**m, "heard": heard[path]["text"]}
            rows.append(f'<div class="line"><span>{label}</span><audio controls preload="none" src="{mp3(path)}"></audio></div>')
        pitch = sorted(f0)[len(f0) // 2]
        report[v]["summary"] = {"reference_seed": seed, "f0_median": pitch, "syllables_per_second": round(letters / speech, 2)}
        cards.append(f'<section id="{v}"><h2>{v}. {html.escape(VOICES[v][0])}</h2><p class="fact">음높이 {pitch:.0f}Hz, 1초에 {letters / speech:.1f}음절</p>'
                     + "".join(rows) + f'<details><summary>설계에 쓴 글 설명</summary><p>{html.escape(VOICES[v][1])}</p></details></section>')
    (OUT / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    lines = "".join(f"<li><b>{a}</b> {html.escape(b)}</li>" for a, b in LINES)
    Path("listen").mkdir(exist_ok=True)
    Path("listen/voices.html").write_text(f"""<!DOCTYPE html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>목소리 후보</title>
<style>
:root{{color-scheme:light dark;--bg:#f6f7f5;--fg:#1d2320;--sub:#5d6862;--card:#fff;--line:#dfe4e0}}
@media(prefers-color-scheme:dark){{:root{{--bg:#151917;--fg:#e8ece9;--sub:#9aa69f;--card:#1e2421;--line:#323a36}}}}
body{{margin:0;background:var(--bg);color:var(--fg);font:16px/1.6 -apple-system,"Apple SD Gothic Neo",sans-serif}}
main{{max-width:1080px;margin:auto;padding:32px 20px}}h1{{font-size:24px;margin:0 0 8px}}ol{{padding-left:20px;color:var(--sub);font-size:14px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:16px;margin-top:24px}}
section{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px 18px}}h2{{font-size:18px;margin:0}}.fact{{margin:0 0 8px;color:var(--sub);font-size:13px}}
.line{{display:flex;align-items:center;gap:10px;margin:6px 0}}.line span{{width:56px;font-size:13px;color:var(--sub);flex:none}}audio{{width:100%;height:34px;min-width:0}}
details{{margin-top:8px;font-size:13px;color:var(--sub)}}
</style><main><h1>목소리 후보 {len(picks)}개</h1>
<p>모두 글 설명만으로 만든 가상 목소리다. 마음에 드는 글자를 하나 고르면 그 목소리로 학습 음성을 만든다. 음량은 비교하려고 같게 맞췄다.</p>
<ol>{lines}</ol><div class="grid">{"".join(cards)}</div></main>
<script>document.addEventListener("play",e=>document.querySelectorAll("audio").forEach(a=>a!==e.target&&a.pause()),true)</script></html>""", encoding="utf-8")
    for v in picks:
        total = [(edits(hangul(t), hangul(report[v][l]["heard"])), len(hangul(t))) for l, t in LINES if l != "숫자"]
        print(v, picks[v], report[v]["summary"], "CER(숫자 제외) %d/%d" % (sum(a for a, _ in total), sum(b for _, b in total)),
              "숫자:", report[v]["숫자"]["heard"], [(report[v][l]["speech_seconds"], report[v][l]["longest_gap"]) for l, _ in LINES])


if __name__ == "__main__":
    main()
