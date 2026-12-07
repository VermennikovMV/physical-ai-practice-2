"""Запуск пяти независимых опытов и оценки их последних чекпоинтов."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = {
    "baseline": [],
    "max_iters_500": ["--max_iters", "500"],
    "box_target_strong": [],
    "qpos_strong": [],
    "box_target_zero": [],
}


def latest_checkpoint(folder):
    candidates = []
    for path in folder.glob("model_*.pt"):
        match = re.fullmatch(r"model_(\d+)\.pt", path.name)
        if match:
            candidates.append((int(match[1]), path))
    return max(candidates)[1] if candidates else None


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def run_logged(command, output):
    print(f"$ {' '.join(command)}   → {output.relative_to(ROOT)}", flush=True)
    with output.open("a", encoding="utf-8", buffering=1) as log:
        log.write(f"\n{datetime.now(timezone.utc).isoformat()}  $ {' '.join(command)}\n")
        log.flush()
        subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)


def run_experiment(name, options, episodes):
    folder = ROOT / "logs" / name
    expected_iters = int(options[options.index("--max_iters") + 1]) if "--max_iters" in options else 1001
    state = load_json(folder / "run.json")
    checkpoint = latest_checkpoint(folder)
    complete = state.get("status") == "completed" and state.get("final_iteration") == expected_iters - 1
    if not complete:
        if folder.is_dir() and checkpoint is None and any(folder.iterdir()):
            # Сохраняем оборванный старт, в котором ещё нечего загружать.
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            archive = ROOT / "logs" / "attempts" / f"{name}-{stamp}"
            archive.parent.mkdir(parents=True, exist_ok=True)
            folder.rename(archive)
            print(f"Предыдущий старт сохранён в {archive.relative_to(ROOT)}", flush=True)
        folder.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, "-u", "train.py", *options, "--exp_name", name]
        if checkpoint:
            command.extend(["--resume", str(checkpoint.relative_to(ROOT))])
        run_logged(command, folder / "train.stdout.txt")
        state = load_json(folder / "run.json")
        checkpoint = latest_checkpoint(folder)
    if state.get("status") != "completed" or state.get("final_iteration") != expected_iters - 1:
        raise RuntimeError(f"{name}: обучение не дошло до последней итерации")
    if checkpoint is None or checkpoint.name != f"model_{expected_iters - 1}.pt":
        raise RuntimeError(f"{name}: отсутствует ожидаемый финальный чекпоинт")

    json_path = folder / "inference.json"
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()

    def matches(evidence):
        settings = {"checkpoint": {"name": checkpoint.name, "sha256": digest},
                    "env": "PandaPickCube", "seed": 42, "obs_noise": 0.0,
                    "cube_x": None, "cube_y": None, "success_threshold_m": 0.05,
                    "grasp_threshold_m": 0.2}
        rows = evidence.get("episodes", [])
        return (all(key in evidence and evidence[key] == value for key, value in settings.items())
                and len(rows) == episodes
                and all(row.get("seed") == 42 + i and row.get("episode") == i + 1
                        for i, row in enumerate(rows)))

    if matches(load_json(json_path)):
        return
    command = [sys.executable, "-u", "inference.py", "--checkpoint", str(checkpoint.relative_to(ROOT)),
               "--episodes", str(episodes), "--headless", "--json", str(json_path.relative_to(ROOT))]
    run_logged(command, folder / "inference.stdout.txt")
    if not matches(load_json(json_path)):
        raise RuntimeError(f"{name}: не подтверждены чекпоинт и эпизоды оценки")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--smoke", action="store_true", help="4 итерации, 16 сред, один эпизод оценки")
    group.add_argument("--only", choices=EXPERIMENTS, help="Один из пяти зачётных опытов")
    args = parser.parse_args()
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(Path.home() / ".cache" / "panda-pick-cube" / "jax"))
    if args.smoke:
        run_experiment("smoke", ["--max_iters", "4", "--num_envs", "16"], 1)
    else:
        for name in ([args.only] if args.only else EXPERIMENTS):
            run_experiment(name, EXPERIMENTS[name], 10)


if __name__ == "__main__":
    main()
