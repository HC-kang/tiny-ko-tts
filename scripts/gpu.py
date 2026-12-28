"""GPU 작업을 한 번에 하나만 돌린다.

    .venv/bin/python scripts/gpu.py --name voices -- .venv/bin/python scripts/x.py ...

앞선 작업이 있으면 끝날 때까지 기다린다. 잠자기를 막고(caffeinate -i), 시작과 끝의 부하와 걸린 시간을
logs/gpu.jsonl에 남긴다. 표준 출력은 logs/<이름>.log에도 쌓인다.
"""
import argparse, fcntl, json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("command", nargs=argparse.REMAINDER)
a = p.parse_args()
command = a.command[1:] if a.command[:1] == ["--"] else a.command
(ROOT / "logs").mkdir(exist_ok=True)
env = {**os.environ, "HF_HOME": str(ROOT / ".hf"), "HF_HUB_DISABLE_TELEMETRY": "1", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
       "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1"}
with (ROOT / "logs/gpu.lock").open("a") as lock:
    waited = time.time()
    fcntl.flock(lock, fcntl.LOCK_EX)
    start, load = time.time(), os.getloadavg()
    with (ROOT / f"logs/{a.name}.log").open("a") as log:
        log.write(f"\n=== {time.strftime('%F %T')} waited={start - waited:.0f}s load={load[0]:.1f} {' '.join(command)}\n")
        log.flush()
        process = subprocess.Popen(["caffeinate", "-i", *command], cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in process.stdout:
            log.write(line)
            log.flush()
            sys.stdout.write(line)
            sys.stdout.flush()
        code = process.wait()
    record = {"name": a.name, "start": time.strftime("%F %T", time.localtime(start)), "seconds": round(time.time() - start, 1),
              "load_before": round(load[0], 1), "load_after": round(os.getloadavg()[0], 1), "exit": code}
    with (ROOT / "logs/gpu.jsonl").open("a") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
sys.exit(code)
