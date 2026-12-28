"""체크포인트마다 학습 문장과 검증 문장을 같은 조건으로 재서 과적합을 본다.

    PYTHONPATH=scripts .venv/bin/python scripts/overfit.py --run runs/full --annotations data/full/annotations

학습 로그의 값은 드롭아웃을 켠 채 한 스텝 가중치로 잰 것이라 검증 값과 바로 견줄 수 없다. 여기서는 둘 다 드롭아웃을 끄고 잰다.
검증 값이 나빠지기 시작하면 과적합이다. 학습 값과 벌어지기만 하고 검증 값이 계속 좋아지면 아직 더 배우는 중이다.
"""
import argparse, json
from pathlib import Path
import torch
from tiny_ko_tts.config import Config
from tiny_ko_tts.data import AnnotatedDataset
from tiny_ko_tts.train import TrainingSystem, balanced_indices, fixed_rng, validate

SHOW = {"duration": "길이 손실", "duration_length_error": "문장 길이 오차", "pitch_error_semitones": "음높이(반음)", "voicing_accuracy": "울림 정확도",
        "predicted_mel": "멜", "predicted_stft": "STFT"}

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--run", type=Path, required=True)
p.add_argument("--annotations", type=Path, required=True)
p.add_argument("--count", type=int, default=192, help="학습과 검증에서 각각 잴 문장 수")
p.add_argument("--steps", type=int, nargs="*", help="잴 스텝. 없으면 전부")
p.add_argument("--device", default="mps")
a = p.parse_args()
config = Config.from_dict(json.loads((a.run / "config.json").read_text()))
system, sets = TrainingSystem(config).to(a.device), {}
for split in ("train", "validation"):
    data = AnnotatedDataset(a.annotations / f"{split}.jsonl", config, voiced_vowels=True)
    chosen = balanced_indices(data, a.count)
    data.preload(chosen)
    sets[split] = data, chosen
out = a.run / "overfit.jsonl"
done = {(r["step"], r["count"]) for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
for path in sorted(a.run.glob("step-*.pt")):
    step = int(path.stem.split("-")[1])
    if (step, a.count) in done or a.steps and step not in a.steps:
        continue
    state = torch.load(path, map_location=a.device, weights_only=True)
    system.load_state_dict(state["system"])
    if state.get("average"):
        system.model.load_state_dict(state["average"]["model"])
    record = {"step": step, "count": a.count, "averaged": bool(state.get("average"))}
    for split, (data, chosen) in sets.items():
        with fixed_rng(a.device, 0):
            found = validate(system, data, chosen, a.device)
        record[split] = {k: round(float(found[f"validation_{k}"]), 4) for k in SHOW}
    with out.open("a") as stream:
        stream.write(json.dumps(record) + "\n")
print("값은 학습 문장 / 검증 문장")
print("스텝", *SHOW.values(), sep=" | ")
for r in sorted(map(json.loads, out.read_text().splitlines()), key=lambda r: r["step"]):
    if r["count"] == a.count:
        print(r["step"], *(f"{r['train'][k]:.3f} / {r['validation'][k]:.3f}" for k in SHOW), sep=" | ")
