"""파이썬과 브라우저의 발음 처리가 같은 결과를 내는지 견준다. node가 필요하다.

    PYTHONPATH=src python scripts/web_parity.py data/sentences/*.jsonl --fuzz 60000

글마다 문장 나누기, 푼 문장, 발음, 토큰, 글이 세 글자씩 들어올 때 읽는 단어의 순서를 견준다. --fuzz는 문장 조각, 숫자, 기호를 마구 섞은 글을 더한다.
"""
import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile

from tiny_ko_tts.onnx_infer import AHEAD, Incoming, readable, sentences
from tiny_ko_tts.text import NothingToPronounce

NODE = """
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
const { AHEAD, Incoming, phonemize, sentences } = await import(pathToFileURL(process.argv[2]));
let bad = 0, count = 0;
function order(text) {
  const incoming = new Incoming(), chars = [...text], found = [];
  const take = ({ words, ended }) => { const stop = words.length - (ended ? 0 : AHEAD); found.push([...words.slice(incoming.said, stop), ended]); incoming.said = stop; };
  for (let i = 0; i < chars.length; i += 3) for (const one of incoming.feed(chars.slice(i, i + 3).join(""))) take(one);
  for (const one of incoming.feed("", true)) take(one);
  return found;
}
for (const line of readFileSync(process.argv[3], "utf8").split("\\n")) {
  if (!line) continue;
  const want = JSON.parse(line);
  let got;
  try {
    const p = phonemize(want.text);
    got = { text: want.text, sentences: sentences(want.text), spoken: p.empty ? "" : p.spoken, ids: p.empty ? [] : p.ids, order: order(want.text) };
  } catch (e) { got = { text: want.text, error: String(e) }; }
  count++;
  if (JSON.stringify(got) !== JSON.stringify(want) && bad++ < 12) console.log("다름", JSON.stringify(want).slice(0, 700), "\\n  웹", JSON.stringify(got).slice(0, 700));
}
console.log(`${count}개 중 다른 것 ${bad}개`);
process.exit(bad ? 1 : 0);
"""


def order(text):
    """글이 세 글자씩 들어올 때 한 번에 읽는 단어들과 문장이 끝났는지."""
    incoming, found = Incoming(), []

    def take(words, ended):
        stop = len(words) - (0 if ended else AHEAD)
        found.append([*words[incoming.said:stop], ended])
        incoming.said = stop
    for i in range(0, len(text), 3):
        for words, ended in incoming.feed(text[i:i + 3]):
            take(words, ended)
    for words, ended in incoming.feed(last=True):
        take(words, ended)
    return found


def expected(text):
    try:
        phones = readable(text)
        said, ids = phones.spoken, list(phones.ids)
    except NothingToPronounce:
        said, ids = "", []
    return json.dumps({"text": text, "sentences": sentences(text), "spoken": said, "ids": ids, "order": order(text)}, ensure_ascii=False)


def test_examples():
    """시험 파일에 적힌 모든 문자열."""
    for path in sorted(Path("tests").glob("test_*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and re.search(r"[가-힣]|\d", node.value) and len(node.value) < 400:
                yield node.value


def fuzz(texts, count, seed=0):
    rng = random.Random(seed)
    words = [w for t in texts for w in t.split()]
    marks = list("~-/.,:;()[]%+*#=&@·…!?'\"<>^_|$₩€°²±×÷ \n\t") + ["㎡", "℃", "①", "½", "ㅋㅋ", "ㅠㅠ", "ㅇㅇ", "—", "“", "”", "漢", "美", "é", "ß", "😀", "\u200b", "\u3000", "Ａ", "１"]
    units = ["원", "명", "개", "시", "분", "번", "정", "알", "대", "층", "호", "일", "월", "년", "세", "살", "위", "회", "배", "kg", "mg/dL", "mmHg", "km/h", "GB", "%", "°C", "cm", "만", "억", "천만", "천", "m²", "조각", "인분", "시간", "주", "개월", "장"]

    def number():
        return rng.choice([str(rng.randrange(100)), str(rng.randrange(10 ** rng.randrange(1, 12))), f"{rng.randrange(10 ** 7):,}", f"{rng.randrange(200)}.{rng.randrange(100)}", f"0{rng.randrange(10 ** 3)}",
                           f"{rng.randrange(25)}:{rng.randrange(60):02}", f"{rng.randrange(1, 13)}/{rng.randrange(1, 32)}", f"{rng.randrange(1, 9)}~{rng.randrange(1, 10)}", f"010-{rng.randrange(10 ** 4):04}-{rng.randrange(10 ** 4):04}",
                           f"{rng.randrange(1990, 2030)}-{rng.randrange(1, 13)}-{rng.randrange(1, 32)}", f"{rng.randrange(300)}-{rng.randrange(300)}"])
    for _ in range(count):
        parts = []
        for _ in range(rng.randrange(1, 7)):
            kind = rng.random()
            word = rng.choice(words)
            parts.append(word if kind < .45 else number() + rng.choice(["", " "]) + rng.choice(units) if kind < .7 else number() if kind < .78
                         else word[:rng.randrange(1, len(word) + 1)] + rng.choice(marks) + rng.choice(words) if kind < .92 else "".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=rng.randrange(1, 9))).replace("q", rng.choice(["q", "Q", "'s"])))
        yield rng.choice([" ", " ", " ", ""]).join(parts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="*", type=Path)
    p.add_argument("--fuzz", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--module", type=Path, default=Path("web/js/frontend.js"))
    a = p.parse_args()
    texts = list(dict.fromkeys([*test_examples(), *(json.loads(line)[k] for f in a.files for line in f.read_text(encoding="utf-8").split("\n") if line.strip() for k in ("text", "spoken"))]))
    texts += fuzz(texts, a.fuzz, a.seed)
    with tempfile.TemporaryDirectory() as folder, ProcessPoolExecutor(6) as pool:
        Path(folder, "check.mjs").write_text(NODE, encoding="utf-8")
        Path(folder, "want.jsonl").write_text("\n".join(pool.map(expected, texts, chunksize=200)), encoding="utf-8")
        sys.exit(subprocess.run(["node", str(Path(folder, "check.mjs")), str(a.module.resolve()), str(Path(folder, "want.jsonl"))]).returncode)
