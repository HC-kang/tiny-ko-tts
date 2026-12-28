"""학습 스텝 속도를 잰다(MPS). --manifest가 있으면 실제 자료로, 없으면 합성 자료로 잰다.
실제 자료는 묶음마다 길이가 달라 그 영향까지 들어간다. 다른 작업의 부하가 섞일 수 있으니 결과에 부하를 함께 적는다."""
import argparse, json, os, time
import torch
from tiny_ko_tts.config import Config
from tiny_ko_tts.losses import Discriminators
from tiny_ko_tts.train import WEIGHTS, TrainingSystem, optimize_step


def fake(c, frames, count, device, seed):
    g = torch.Generator().manual_seed(seed)
    tokens_n = frames // 7
    durations = torch.full((count, tokens_n), 7)
    durations[:, -1] += frames - 7 * tokens_n
    phones = torch.tensor(sorted(i for i in range(76, c.vocab_size)))
    t = torch.arange(frames * c.hop) / c.sample_rate
    wave = torch.stack([0.2 * torch.sin(6.283 * (150 + 10 * i) * t) + 0.02 * torch.randn(len(t), generator=g) for i in range(count)])
    prosody = torch.stack((torch.full((count, frames), -0.1), torch.ones(count, frames), torch.zeros(count, frames)), -1)
    batch = {"tokens": phones[torch.randint(len(phones), (count, tokens_n), generator=g)], "stress": torch.zeros(count, tokens_n, dtype=torch.long),
             "durations": durations, "mel": torch.randn(count, frames, c.n_mels, generator=g) - 5, "prosody": prosody,
             "pitch_trusted": torch.ones(count, frames), "wave": wave, "token_lengths": torch.full((count,), tokens_n),
             "frame_lengths": torch.full((count,), frames), "speakers": torch.zeros(count, dtype=torch.long)}
    return {k: v.to(device) for k, v in batch.items()}


p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--budgets", type=int, nargs="+", default=[2400, 4800, 9000])
p.add_argument("--frames", type=int, default=470, help="발화 하나의 프레임 수(470 = 5초)")
p.add_argument("--steps", type=int, default=8)
p.add_argument("--manifest", help="정렬한 train.jsonl")
p.add_argument("--max-batch", type=int, default=32)
p.add_argument("--pad-multiple", type=int, nargs="+", default=[1])
a = p.parse_args()
c = Config.from_dict(json.load(open("config.json"))) if a.manifest else Config()
data = None
if a.manifest:
    from tiny_ko_tts.data import AnnotatedDataset, BucketSampler, collate
    data = AnnotatedDataset(a.manifest, c, voiced_vowels=True)
for budget, pad in ((b, m) for b in a.budgets for m in a.pad_multiple):
    count = max(1, budget // a.frames)
    torch.manual_seed(0)
    system, critics = TrainingSystem(c).to("mps").train(), Discriminators().to("mps")
    opt = torch.optim.AdamW(system.parameters(), lr=1e-4, betas=(0.8, 0.99))
    copt = torch.optim.AdamW(critics.parameters(), lr=1e-4, betas=(0.8, 0.99))
    recipe = dict(weights=WEIGHTS, learning_rate=1e-4, warmup=10, lr_half_life=1e5, teacher_hold=0, teacher_ramp=1, teacher_final=0.5, gan_start=1000, gan_ratio=.7,
                  gan_ramp=10, feature_matching=30., gan_scale_max=2000., crop_samples=8192, crops=2, grad_clip=10., reuse_wave_gradient=True, branched_from=None)
    if data:
        sampler = BucketSampler(data.lengths, budget, a.max_batch, 1)
        batches = [collate([data[i] for i in sampler.next()], "mps", pad) for _ in range(a.steps * 2 + 6)]
        count = sum(len(b["frame_lengths"]) for b in batches) / len(batches)
    else:
        batches = [fake(c, a.frames + 13 * i, count, "mps", i) for i in range(3)]
    mean = sum(int(b["frame_lengths"].sum()) for b in batches) / len(batches)
    out = {"budget": budget, "pad": pad, "utterances": round(count, 1), "audio_seconds": round(mean * c.hop / c.sample_rate, 1), "load": round(os.getloadavg()[0], 1)}
    at = iter(range(10 ** 9))     # 실제 자료는 묶음을 되풀이하지 않는다
    for name, first in (("before_gan", 0), ("after_gan", 2000)):
        for i in range(3):
            optimize_step(system, critics, opt, copt, batches[next(at) % len(batches)], first + i, recipe)
        torch.mps.synchronize()
        start = time.perf_counter()
        for i in range(a.steps):
            optimize_step(system, critics, opt, copt, batches[next(at) % len(batches)], first + i, recipe)
        torch.mps.synchronize()
        out[name] = round((time.perf_counter() - start) / a.steps, 3)
    out["memory_gb"] = round(torch.mps.driver_allocated_memory() / 1e9, 1)
    print(json.dumps(out), flush=True)
