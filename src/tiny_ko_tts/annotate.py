"""토큰과 음소 길이를 만들어 학습 manifest로 쓴다.

prepare.py가 만든 음향 특징을 읽고, 새 폴더에만 쓴다. 특징 파일은 고치지 않는다.

    <output>/annotations.json           무엇으로 만들었는지, 끝났는지
    <output>/raw/<split>.jsonl          음절 CTC 정렬. 덧붙이는 기록이라 이어갈 수 있다
    <output>/refined-<n>/<split>.jsonl  경계를 다듬은 단계별 길이
    <output>/<split>.jsonl              학습에 쓰는 줄
    <output>/<split>.rejected.jsonl     버린 줄과 이유
    <output>/summary.json               개수, 정렬 오차, 자모별 길이

tiny-voca-nl의 src/tiny_voca/annotate.py(Apache-2.0)를 바탕으로, 음절 정렬(align.py)에 맞게 줄여 썼다.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
import torch

from .align import AlignmentSettings, SyllableRecognizer, align_utterance, boundary_offsets
from .config import ANNOTATION_VERSION, Config
from .journal import append, atomic_json, file_hash, recover
from .text import PHONE_SET, UNK, frontend_fingerprint, frontend_revision, phonemize

SPLITS = ("train", "validation", "test")
REQUIRED = ("train", "validation")     # 평가 문장의 음성은 학습에 쓰지 않으므로 정렬하지 않아도 된다
LIMITS = {"max_weak_syllable_fraction": 0.5, "min_syllable_probability": 0.45, "max_phone_frames": 60, "min_vowel_voiced": 0.5,
          "min_phones_per_second": 6.0, "max_phones_per_second": 30.0}


def normalized_key(text):
    return hashlib.sha256(re.sub(r"[\W_]", "", text).encode()).hexdigest()


def gate(entry, limits):
    qc, reasons = entry["qc"], []
    if entry["unknown"]:
        reasons.append("unknown_phoneme")
    if qc["weak_syllable_fraction"] > limits["max_weak_syllable_fraction"]:
        reasons.append("weak_alignment")
    if qc["syllable_probability_mean"] < limits["min_syllable_probability"]:
        reasons.append("low_confidence")
    if max(d for s, d in zip(entry["symbols"].split(" "), entry["durations"]) if s in PHONE_SET) > limits["max_phone_frames"]:
        reasons.append("overlong_phone")
    if qc["vowel_voiced"] is not None and qc["vowel_voiced"] < limits["min_vowel_voiced"]:
        reasons.append("vowels_not_voiced")
    if not limits["min_phones_per_second"] <= qc["phones_per_second"] <= limits["max_phones_per_second"]:
        reasons.append("implausible_rate")
    return reasons


def summarize_offsets(collected):
    summary = {}
    for kind, values in collected.items():
        hits = np.array([v for v in values if v is not None], dtype=np.float64)
        summary[kind] = {"boundaries": len(values), "flip_found": round(len(hits) / max(len(values), 1), 4)}
        if len(hits):
            summary[kind].update(mean_offset_frames=round(float(hits.mean()), 3), mean_abs_frames=round(float(np.abs(hits).mean()), 3),
                                 within_1_frame=round(float((np.abs(hits) <= 1).mean()), 4), within_2_frames=round(float((np.abs(hits) <= 2).mean()), 4))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset-revision", required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--splits", nargs="+", default=list(REQUIRED), choices=SPLITS)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--refine", type=int, default=3, help="경계 다듬기 횟수")
    parser.add_argument("--refine-band", type=int, default=6, help="첫 정렬에서 움직일 수 있는 프레임 수")
    parser.add_argument("--refine-steps", type=int, default=3000)
    args = parser.parse_args()
    config = Config.from_dict(json.loads(args.config.read_text())) if args.config else Config()
    settings, started = AlignmentSettings(), time.time()

    def log(message):
        print(json.dumps({"elapsed": round(time.time() - started, 1), "message": message}, ensure_ascii=False), flush=True)

    rows = {}
    for split in args.splits:
        metadata = json.loads((args.features / (split + ".preparation.json")).read_text())
        if not metadata.get("complete"):
            raise ValueError(f"{split} 특징이 다 만들어지지 않았다")
        rows[split] = [json.loads(x) for x in (args.features / (split + ".jsonl")).read_text(encoding="utf-8").split("\n") if x.strip()]
        if any(r["acoustic"] != config.acoustic_fingerprint for r in rows[split]):
            raise ValueError("특징의 음향 설정이 다르다")
    identity = {"annotation_version": ANNOTATION_VERSION, "acoustic": config.acoustic_fingerprint, "frontend": frontend_fingerprint(), "frontend_revision": frontend_revision(),
                "alignment": settings.to_dict(), "refine": [args.refine, args.refine_band, args.refine_steps], "limits": LIMITS, "dataset_revision": args.dataset_revision,
                "sources": {split: file_hash(args.features / (split + ".jsonl")) for split in args.splits}}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    args.output.mkdir(parents=True, exist_ok=True)
    metadata_path = args.output / "annotations.json"
    if metadata_path.exists():
        if not args.resume:
            raise FileExistsError("정렬 폴더가 이미 있다. --resume을 쓰거나 새 폴더를 정한다")
        if json.loads(metadata_path.read_text())["identity"] != identity:
            raise ValueError("앞단, 정렬 설정, 원본이 바뀌었다. 새 폴더를 정한다")
    atomic_json(metadata_path, {"identity": identity, "fingerprint": fingerprint, "complete": False})
    (args.output / "raw").mkdir(exist_ok=True)

    phones = {row["id"]: phonemize(row["text"]) for split in args.splits for row in rows[split]}
    keys = {split: {normalized_key(phones[r["id"]].spoken) for r in rows[split]} for split in args.splits}
    for i, a in enumerate(args.splits):
        for b in args.splits[i + 1:]:
            if keys[a] & keys[b]:
                raise ValueError(f"{a}와 {b}에 같은 문장이 있다")

    recognizer, raw = None, {}
    for split in args.splits:
        journal = args.output / "raw" / (split + ".jsonl")
        done = {r["id"]: r for r in recover(journal)}
        pending = [r for r in rows[split] if r["id"] not in done]
        log(f"정렬 {split}: 남은 것 {len(pending)}, 끝난 것 {len(done)}")
        if pending and recognizer is None:
            recognizer = SyllableRecognizer(args.device)
        with journal.open("a", encoding="utf-8") as stream:
            for count, row in enumerate(pending, 1):
                item = torch.load(args.features / row["path"], map_location="cpu", weights_only=True)
                try:
                    durations, qc = align_utterance(recognizer, phones[row["id"]], item["wave"].numpy(), item["prosody"][:, 1].numpy(), config, settings)
                    record = {"id": row["id"], "ok": True, "durations": durations, "qc": qc}
                except (ValueError, RuntimeError) as error:
                    record = {"id": row["id"], "ok": False, "reason": f"{type(error).__name__}: {error}"}
                append(stream, record, sync=count % 200 == 0 or count == len(pending))
                done[row["id"]] = record
                if count % 1000 == 0:
                    log(f"정렬 {split} {count}/{len(pending)}")
        raw[split] = done
    del recognizer
    if args.device.startswith("mps"):
        torch.mps.empty_cache()

    names = ["ctc"] + [f"refined-{n + 1}" for n in range(args.refine)]
    stages = {"ctc": {split: {k: v["durations"] for k, v in raw[split].items() if v["ok"]} for split in args.splits}}
    items, owners, voicing = [], [], {}
    for split in args.splits:
        for row in rows[split]:
            if raw[split][row["id"]]["ok"]:
                item = torch.load(args.features / row["path"], map_location="cpu", weights_only=True)
                voicing[row["id"]] = item["prosody"][:, 1].numpy() > 0.5
                items.append({"symbols": phones[row["id"]].symbols, "durations": raw[split][row["id"]]["durations"], "mel": item["mel"],
                              "speaker": config.speakers.index(row["speaker"]), "group": row["text_hash"]})
                owners.append((split, row["id"]))
    finished = all((args.output / name / (split + ".jsonl")).exists() for name in names[1:] for split in args.splits)
    if args.refine and not finished:
        from .refine import refine
        log(f"경계 다듬기: {len(items)}개")
        for name, durations in zip(names[1:], refine(items, config, args.device, args.refine, args.refine_band, steps=args.refine_steps, log=log)):
            (args.output / name).mkdir(exist_ok=True)
            stage = {split: {} for split in args.splits}
            for (split, identifier), value in zip(owners, durations):
                stage[split][identifier] = value
            for split in args.splits:
                temporary = args.output / name / (split + ".jsonl.tmp")
                temporary.write_text("".join(json.dumps({"id": k, "durations": v}) + "\n" for k, v in stage[split].items()))
                temporary.replace(args.output / name / (split + ".jsonl"))
    for name in names[1:]:
        stages[name] = {split: {r["id"]: r["durations"] for r in recover(args.output / name / (split + ".jsonl"))} for split in args.splits}
    del items

    probe = {}
    for name, stage in stages.items():
        collected = defaultdict(list)
        for split in args.splits:
            for identifier, durations in stage[split].items():
                for kind, values in boundary_offsets(phones[identifier].symbols, durations, voicing[identifier]).items():
                    collected[kind].extend(values)
        probe[name] = summarize_offsets(collected)
        log({"경계 오차": name, **probe[name]})

    summary, chosen = {"stage": names[-1], "timing_probe": probe, "limits": LIMITS, "splits": {}}, stages[names[-1]]
    lengths, pauses = defaultdict(list), defaultdict(list)
    for split in args.splits:
        accepted, rejected = [], []
        for row in rows[split]:
            record, p = raw[split][row["id"]], phones[row["id"]]
            if not record["ok"]:
                rejected.append({"id": row["id"], "text": row["text"], "reasons": [record["reason"]]})
                continue
            durations = [int(d) for d in chosen[split][row["id"]]]
            entry = {"id": row["id"], "split": split, "speaker": row["speaker"], "text": row["text"], "text_hash": row["text_hash"],
                     "normalized_key": normalized_key(p.spoken), "path": row["path"], "frames": row["frames"], "symbols": " ".join(p.symbols),
                     "tokens": list(p.ids), "stress": list(p.stress), "durations": durations, "unknown": list(p.unknown), "qc": record["qc"],
                     "provenance": {**row.get("provenance", {}), "dataset_revision": args.dataset_revision},
                     "acoustic": config.acoustic_fingerprint, "frontend": frontend_fingerprint(), "annotation": fingerprint}
            if sum(durations) != row["frames"] or len(durations) != len(p.ids):
                raise RuntimeError(f"{row['id']}의 길이가 프레임이나 토큰 수와 다르다")
            reasons = gate(entry, LIMITS)
            if reasons:
                rejected.append({"id": row["id"], "text": row["text"], "reasons": reasons, "qc": record["qc"]})
                continue
            accepted.append(entry)
            for symbol, frames in zip(p.symbols, durations):
                (lengths if symbol in PHONE_SET or symbol == UNK else pauses)[symbol].append(frames)
        for name, payload in ((split + ".jsonl", accepted), (split + ".rejected.jsonl", rejected)):
            temporary = args.output / (name + ".tmp")
            temporary.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in payload), encoding="utf-8")
            temporary.replace(args.output / name)
        summary["splits"][split] = {"accepted": len(accepted), "rejected": len(rejected),
                                    "accepted_hours": round(sum(r["frames"] for r in accepted) * config.hop / config.sample_rate / 3600, 3),
                                    "rejection_reasons": dict(Counter(reason.split(":")[0] for r in rejected for reason in r["reasons"]))}
    summary["phone_frames"] = {s: {"count": len(v), "mean": round(float(np.mean(v)), 2), "p5": float(np.percentile(v, 5)), "p95": float(np.percentile(v, 95)),
                                   "one_frame": round(float(np.mean(np.asarray(v) == 1)), 3)} for s, v in sorted(lengths.items(), key=lambda kv: -len(kv[1]))}
    summary["pauses"] = {s: {"count": len(v), "present": round(float(np.mean(np.asarray(v) > 0)), 3),
                             "median_when_present": float(np.median([x for x in v if x > 0])) if any(v) else None} for s, v in pauses.items()}
    atomic_json(args.output / "summary.json", summary)
    atomic_json(metadata_path, {"identity": identity, "fingerprint": fingerprint, "complete": set(args.splits) >= set(REQUIRED), "stage": names[-1],
                                "acoustic_root": str(args.features.resolve()), "counts": {s: summary["splits"][s]["accepted"] for s in args.splits}})
    log(summary["splits"])


if __name__ == "__main__":
    main()
