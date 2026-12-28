"""학습 구간마다 같은 검증 문장으로 들어 보는 페이지를 만든다.

    PYTHONPATH=scripts .venv/bin/python scripts/segment_page.py --steps 20000 --output listen/segments.html

한 문장마다 목소리 C, E, H를 가로로, 교사, 파일럿, 구간별 모델을 세로로 놓는다. 문장은 늘 같다: 가장 긴 검증 문장 4개, 갈래를 돌아가며 고른 검증 문장 10개, 의료 검증 문장 8개.
체크포인트를 고르는 데 쓰는 페이지이므로 평가 문장은 넣지 않는다. 의료 검증 문장은 교사에게 읽히지 않아 교사 칸이 없다.
"""
import argparse
import html
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from listen_page import mp3, pick, rows, shell

VOICES = "CEH"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--steps", nargs="+", type=int, required=True)
    p.add_argument("--name", default="full")
    p.add_argument("--long", type=int, default=4)
    p.add_argument("--general", type=int, default=10)
    p.add_argument("--clinic", type=int, default=8)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()

    general = rows("data/sentences/validation.jsonl")
    longest = sorted(general, key=lambda r: -len(r["spoken"]))[:a.long]
    taken = {r["id"] for r in longest}
    sets = [("긴 문장", "runs/validation", longest),
            ("일반 문장", "runs/validation", pick([r for r in general if r["id"] not in taken], a.general, 7)),
            ("의료와 상담 문장", "runs/validation-clinic", pick(rows("data/sentences/validation-clinic.jsonl"), a.clinic, 7))]
    models = [("파일럿", "pilot-avg-int8")] + [(f"{s:,}스텝", f"{a.name}-{s}-int8") for s in a.steps]

    jobs = {}
    for _, folder, chosen in sets:
        for r in chosen:
            for v in VOICES:
                jobs[r["id"], "교사", v] = Path("data/teacher") / v / "clips" / f"{r['id']}.wav"
                for label, name in models:
                    jobs[r["id"], label, v] = Path(folder) / f"{name}-{v}" / f"{r['id']}.wav"
    jobs = {k: path for k, path in jobs.items() if k[1] != "교사" or path.exists()}
    with ThreadPoolExecutor(8) as pool:
        sounds = dict(zip(jobs, pool.map(mp3, jobs.values())))

    head = "".join(f"<th>{v}</th>" for v in VOICES)
    parts = ["<p>같은 문장을 세 목소리로 읽은 것이다. 위에서부터 교사, 파일럿, 본 학습 구간 순서다. 문자 오류율은 검증 문장으로 쟀고, 이 정도 차이는 우연으로도 생긴다.</p>"]
    for title, folder in (("검증 160문장", "runs/validation"), ("의료 검증 60문장", "runs/validation-clinic")):
        scores = json.loads((Path(folder) / "scores.json").read_text())
        body = "".join(f"<tr><td>{label}</td>" + "".join(f"<td>{100 * scores[f'{name}-{v}']['cer_pronounced']:.2f}%</td>" for v in VOICES) + "</tr>" for label, name in models)
        parts.append(f'<div class="table"><table><tr><th>{title}</th>{head}</tr>{body}</table></div>')
    for title, _, chosen in sets:
        parts.append(f"<h2>{title}</h2>")
        for r in chosen:
            cells = "".join(f'<div class="cell"><span>{label} {v}</span><audio controls preload="none" src="{sounds[r["id"], label, v]}"></audio></div>'
                            if (r["id"], label, v) in sounds else f'<div class="cell"><span>{label} {v}: 검수에서 버림</span></div>'
                            for label in ["교사", *(m[0] for m in models)] for v in VOICES
                            if label != "교사" or any((r["id"], label, x) in sounds for x in VOICES))
            parts.append(f'<section><p class="text"><span class="kind">{html.escape(r["category"])}</span>{html.escape(r["text"])}</p>'
                         f'<div class="row" style="grid-template-columns:repeat(3,minmax(0,1fr))">{cells}</div></section>')
    a.output.parent.mkdir(exist_ok=True)
    a.output.write_text(shell("학습 구간 비교", "".join(parts)), encoding="utf-8")
    print(a.output, f"{a.output.stat().st_size / 1e6:.1f} MB", "소리", len(sounds))


if __name__ == "__main__":
    main()
