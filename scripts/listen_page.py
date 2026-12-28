"""비교 청취 페이지를 만든다. 소리는 파일 안에 넣는다.

    named  모델 이름을 보여 주는 비교표(listen/pilot.html)
    blind  순서를 섞고 이름을 가린 비교(listen/blind.html). 매긴 점수는 브라우저에 남고, 끝내면 이름과 평균을 보여 준다.
           폴더 이름을 쉼표로 여러 개 적으면 문장마다 하나씩 돌아가며 쓴다(모델은 셋인데 목소리가 여럿일 때).
"""
import argparse, base64, hashlib, html, itertools, json, math, random, subprocess
from pathlib import Path

STYLE = """
:root{color-scheme:light dark;--bg:#f6f7f5;--fg:#1d2320;--sub:#5d6862;--card:#fff;--line:#dfe4e0;--on:#1f6f54;--onfg:#fff}
@media(prefers-color-scheme:dark){:root{--bg:#151917;--fg:#e8ece9;--sub:#9aa69f;--card:#1e2421;--line:#323a36;--on:#5fc19c;--onfg:#0e1512}}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.6 -apple-system,"Apple SD Gothic Neo",sans-serif}
main{max-width:1080px;margin:auto;padding:32px 20px 80px}h1{font-size:24px;margin:0 0 8px}h2{font-size:18px;margin:32px 0 8px}
section{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 18px;margin:14px 0}
.text{margin:0 0 10px}.kind{color:var(--sub);font-size:13px;margin-right:8px}
.row{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px}.cell span{display:block;font-size:13px;color:var(--sub)}
audio{width:100%;height:34px}table{border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{border-bottom:1px solid var(--line);padding:6px 14px 6px 0;text-align:left;font-size:14px}
.table{overflow-x:auto}button{font:inherit;font-size:14px;border:1px solid var(--line);background:none;color:inherit;border-radius:7px;padding:4px 12px;cursor:pointer}
button[aria-pressed=true]{background:var(--on);color:var(--onfg);border-color:var(--on)}button:focus-visible{outline:2px solid var(--on);outline-offset:2px}
.scores{display:flex;gap:4px;margin-top:6px}.scores button{padding:2px 9px}@media(pointer:coarse){.scores button{padding:8px 14px}}#result{white-space:pre-wrap}
"""
ONE_AT_A_TIME = 'document.addEventListener("play",e=>document.querySelectorAll("audio").forEach(a=>a!==e.target&&a.pause()),true);'


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").split("\n") if line.strip()]


def mp3(path):
    """모델끼리 음량 차이가 판단을 흐리지 않게 -20 LUFS로 맞춘다."""
    data = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-af", "loudnorm=I=-20:TP=-2:LRA=11", "-ar", "24000", "-b:a", "96k", "-f", "mp3", "-"],
                          capture_output=True, check=True).stdout
    return "data:audio/mpeg;base64," + base64.b64encode(data).decode()


def pick(sentences, count, seed):
    """갈래를 돌아가며 고른다."""
    groups = {}
    for r in sorted(sentences, key=lambda r: hashlib.sha256(f"{seed}{r['id']}".encode()).hexdigest()):
        groups.setdefault(r["category"], []).append(r)
    chosen = []
    while len(chosen) < count and any(groups.values()):
        for k in sorted(groups):
            if groups[k] and len(chosen) < count:
                chosen.append(groups[k].pop(0))
    return chosen


def shell(title, body, script=""):
    return (f'<!DOCTYPE html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title>'
            f"<style>{STYLE}</style><main><h1>{title}</h1>{body}</main><script>{ONE_AT_A_TIME}{script}</script></html>")


def named(a, chosen, systems):
    parts = [f"<p>{html.escape(a.note)}</p>"] if a.note else []
    if a.scores and a.scores.exists():
        scores = json.loads(a.scores.read_text())
        body = "".join(f"<tr><td>{html.escape(label)}</td><td>{100 * scores[n]['cer_pronounced']:.2f}%</td><td>{100 * scores[n]['cer_95'][0]:.2f}-{100 * scores[n]['cer_95'][1]:.2f}%</td>"
                       f"<td>{scores[n]['perfect']}/{scores[n]['sentences']}</td></tr>" for n, label in systems if n in scores)
        parts.append(f'<div class="table"><table><tr><th>모델</th><th>문자 오류율</th><th>95% 구간</th><th>틀린 글자가 없는 문장</th></tr>{body}</table></div>')
    for r in chosen:
        cells = "".join(f'<div class="cell"><span>{html.escape(label)}</span><audio controls preload="none" src="{mp3(a.audio / n / (r["id"] + ".wav"))}"></audio></div>' for n, label in systems)
        grid = f' style="grid-template-columns:repeat({a.columns},minmax(0,1fr))"' if a.columns else ""
        parts.append(f'<section><p class="text"><span class="kind">{html.escape(r["category"])}</span>{html.escape(r["text"])}</p><div class="row"{grid}>{cells}</div></section>')
    return shell(a.title, "".join(parts))


def blind(a, chosen, systems):
    rng, key, parts = random.Random(a.seed), [], []
    kinds = len({r["category"] for r in chosen})
    orders = [list(itertools.permutations(range(len(systems))))[i % math.factorial(len(systems))] for i in range(len(chosen))]     # 모델마다 앞뒤 자리에 고르게 놓는다
    rng.shuffle(orders)
    for i, r in enumerate(chosen):
        turn = i + i // kinds     # 갈래 수가 목소리 수로 나누어떨어져도 한 갈래를 한 목소리만 읽지 않게 한 칸씩 민다
        order = [(names.split(",")[turn % len(names.split(","))], label) for names, label in (systems[k] for k in orders[i])]
        key.append(order)
        cells = "".join(f'<div class="cell"><span>소리 {j + 1}</span><audio controls preload="none" src="{mp3(a.audio / n / (r["id"] + ".wav"))}"></audio>'
                        f'<div class="scores" role="group" aria-label="소리 {j + 1} 점수">' + "".join(f'<button data-q="{i}" data-s="{j}" data-v="{v}" aria-pressed="false">{v}</button>' for v in range(1, 6)) + "</div></div>"
                        for j, (n, _) in enumerate(order))
        parts.append(f'<section><p class="text"><span class="kind">{i + 1}/{len(chosen)} {html.escape(r["category"])}</span>{html.escape(r["text"])}</p><div class="row">{cells}</div></section>')
    hidden = base64.b64encode(json.dumps({"key": key}, ensure_ascii=False).encode()).decode()
    script = """
const K=JSON.parse(new TextDecoder().decode(Uint8Array.from(atob("%s"),c=>c.charCodeAt(0)))),S="%s";let A={};try{A=JSON.parse(localStorage.getItem(S)||"{}")}catch(e){}
const draw=()=>{document.querySelectorAll("button[data-q]").forEach(b=>b.setAttribute("aria-pressed",A[b.dataset.q+"-"+b.dataset.s]==b.dataset.v));
document.getElementById("count").textContent=Object.keys(A).length+"/"+K.key.length*K.key[0].length};
document.addEventListener("click",e=>{const b=e.target.closest("button[data-q]");if(!b)return;A[b.dataset.q+"-"+b.dataset.s]=b.dataset.v;try{localStorage.setItem(S,JSON.stringify(A))}catch(e){}draw()});
document.getElementById("open").onclick=()=>{const T={},V={};for(const[k,v]of Object.entries(A)){const[q,s]=k.split("-").map(Number),[n,l]=K.key[q][s];(T[l]??=[]).push(+v);((V[l]??={})[n]??=[]).push(+v)}
const m=v=>(v.reduce((a,b)=>a+b,0)/v.length).toFixed(2)+"점("+v.length+"개)";
document.getElementById("result").textContent=Object.entries(T).sort((a,b)=>b[1].reduce((x,y)=>x+y,0)/b[1].length-a[1].reduce((x,y)=>x+y,0)/a[1].length).map(([l,v])=>l+": "+m(v)+"\\n"+Object.entries(V[l]).sort().map(([n,w])=>"    "+n+" "+m(w)).join("\\n")).join("\\n")||"아직 매긴 점수가 없다.";
document.querySelectorAll("section").forEach((e,i)=>e.querySelectorAll(".cell>span").forEach((c,j)=>c.textContent="소리 "+(j+1)+": "+K.key[i][j][1]+" ("+K.key[i][j][0]+")"))};draw();
""" % (hidden, "blind-" + hashlib.sha256(hidden.encode()).hexdigest()[:10])
    head = '<p>문장마다 소리의 순서가 다르다. 얼마나 자연스러운지 1점(어색하다)에서 5점(사람 같다)으로 매긴다. 매긴 점수: <b id="count"></b></p>'
    return shell(a.title, head + "".join(parts) + '<p><button id="open">모델 이름과 평균 점수 보기</button></p><p id="result"></p>', script)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("kind", choices=("named", "blind"))
    p.add_argument("--systems", nargs="+", required=True, help="폴더 이름=보이는 이름")
    p.add_argument("--audio", type=Path, default=Path("runs/eval"))
    p.add_argument("--sentences", type=Path, default=Path("data/sentences/test.jsonl"))
    p.add_argument("--scores", type=Path)
    p.add_argument("--count", type=int, default=18)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--columns", type=int, help="한 줄에 놓을 모델 수. 목소리마다 한 칸씩 두고 교사와 모델을 위아래로 견줄 때 쓴다")
    p.add_argument("--title", default="비교 청취")
    p.add_argument("--note", default="")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    systems = [tuple(s.split("=", 1)) for s in a.systems]
    chosen = pick(rows(a.sentences), a.count, a.seed)
    a.output.parent.mkdir(exist_ok=True)
    a.output.write_text((named if a.kind == "named" else blind)(a, chosen, systems), encoding="utf-8")
    print(a.output, f"{a.output.stat().st_size / 1e6:.1f} MB", len(chosen))
