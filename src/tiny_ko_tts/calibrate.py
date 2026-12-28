"""목소리마다 말 길이를 검증 음성에 맞춘다.

    python -m tiny_ko_tts.calibrate --checkpoint inference.pt --validation validation.jsonl --output calibrated.pt

길이 예측기는 log(1 + 프레임 수)의 제곱 오차로 배우므로 평균보다 짧게 읽는다. 검증 문장의 예측 길이 합이 실제 길이 합과
같아지는 배율을 목소리마다 하나씩 구해 체크포인트에 넣는다. 평가 문장은 쓰지 않는다.
"""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import torch

from .data import AnnotatedDataset, collate
from .infer import load_model


@torch.inference_mode()
def measure(model, dataset, batch_size=24):
    """목소리 번호 -> 문장별 (합성에 들어가는 토큰의 예측 프레임 수(실수), 실제 프레임 합)."""
    found = defaultdict(list)
    for start in range(0, len(dataset), batch_size):
        batch = collate([dataset[i] for i in range(start, min(start + batch_size, len(dataset)))])
        hidden, mask = model.encode(batch["tokens"], batch["stress"], batch["token_lengths"], batch["speakers"], check=False)
        output = model.duration(hidden, mask).float()
        frames = torch.expm1(output[..., 0].clamp(0, math.log1p(400)))
        present = mask & (model.phone_tokens[batch["tokens"]] | (output[..., 1] > 0))
        for row, speaker in enumerate(batch["speakers"].tolist()):
            found[speaker].append((frames[row][present[row]], int(batch["durations"][row].sum())))
    return found


def ratio(rows, scale):
    """반올림까지 합성과 똑같이 했을 때의 예측 길이 합 / 실제 길이 합."""
    return sum(float(torch.round(frames * scale).clamp_min(1).sum()) for frames, _ in rows) / sum(real for _, real in rows)


def fit(rows):
    scale = 1.0
    for _ in range(6):
        scale /= ratio(rows, scale)
    return scale


def main():
    parser = argparse.ArgumentParser(description="목소리마다 말 길이를 검증 음성에 맞춘다")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model = load_model(args.checkpoint)
    found = measure(model, AnnotatedDataset(args.validation, model.config))
    if len(found) != len(model.config.speakers):
        raise ValueError("검증 음성에 없는 목소리가 있습니다")
    scales = [fit(found[i]) for i in range(len(model.config.speakers))]
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state["duration_scale"] = scales
    torch.save(state, args.output)
    for i, voice in enumerate(model.config.speakers):
        print(json.dumps({"voice": voice, "sentences": len(found[i]), "before": round(ratio(found[i], 1.0), 4),
                          "scale": round(scales[i], 4), "after": round(ratio(found[i], scales[i]), 4)}), flush=True)


if __name__ == "__main__":
    main()
