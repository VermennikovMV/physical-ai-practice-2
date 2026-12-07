"""Обучение Panda PickCube с RSL-RL (PPO).

Запуск:
    python3 train.py
    python3 train.py --num_envs 4096 --max_iters 1001
    python3 train.py --exp_name my_run --resume logs/my_run/model_150.pt
"""

import argparse
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from device_utils import (
    apply_mjx_overrides_to_playground_cfg,
    default_num_envs,
    default_torch_device,
    rslrl_brax_wrapper_jax_device_rank,
)

import jax
import numpy as np
import torch
from mujoco_playground import registry, wrapper_torch
from rsl_rl.runners import OnPolicyRunner

from config import ENV_NAME, build_runner_cfg


jax.config.update("jax_default_matmul_precision", "highest")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Обучение PandaPickCube (RSL-RL PPO)")
    parser.add_argument("--exp_name", type=str, default=None,
                        help="Имя эксперимента (default: PandaPickCube_YYYYMMDD_HHMMSS)")
    parser.add_argument("--num_envs", type=int, default=None,
                        help="Число параллельных сред (по умолчанию: 4096 на CUDA, меньше на CPU/MPS)")
    parser.add_argument("--max_iters", type=int, default=1001,
                        help="Общее число итераций с учётом уже выполненных (default: 1001)")
    parser.add_argument("--device", type=str, default=None,
                        help="Устройство PyTorch (по умолчанию: лучший доступный cuda/mps/cpu)")
    parser.add_argument("--resume", type=str, default=None,
                        help="Путь к чекпоинту для продолжения обучения")
    parser.add_argument("--save_interval", type=int, default=50,
                        help="Интервал сохранения чекпоинтов (default: 50)")
    parser.add_argument("--seed", type=int, default=1,
                        help="Random seed (default: 1)")
    return parser.parse_args()


def resolve_log_dir(args) -> str:
    """Возвращает директорию лога и создаёт её."""
    if args.exp_name:
        exp_name = args.exp_name
    elif args.resume:
        # Продолжаем тот же эксперимент: берём имя из пути к чекпоинту
        exp_name = os.path.basename(os.path.dirname(os.path.abspath(args.resume)))
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        exp_name = f"{ENV_NAME}_{timestamp}"

    log_dir = os.path.join("logs", exp_name)
    os.makedirs(log_dir, exist_ok=True)
    return log_dir


def apply_experiment(env_cfg, exp_name):
    scales = env_cfg.reward_config.scales
    if exp_name == "box_target_strong":
        scales.box_target = 40.0
    elif exp_name == "qpos_strong":
        scales.robot_target_qpos = 30.0
    elif exp_name == "box_target_zero":
        scales.box_target = 0.0


def write_json(path, data):
    staging = path.with_suffix(".json.tmp")
    staging.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    staging.replace(path)


class CheckpointRunner(OnPolicyRunner):
    """Показывает model_N.pt в каталоге только после записи всего файла."""

    def save(self, path, infos=None):
        staging = f"{path}.partial"
        super().save(staging, infos)
        os.replace(staging, path)


def main():
    args = parse_args()
    if args.max_iters < 1:
        raise ValueError("--max_iters должен быть положительным")
    random.seed(args.seed)
    np.random.seed(args.seed % 2**32)
    torch.manual_seed(args.seed)

    device = default_torch_device(args.device)
    num_envs = default_num_envs(args.num_envs)
    device_rank = rslrl_brax_wrapper_jax_device_rank(device)

    log_dir = Path(resolve_log_dir(args))
    run_path = log_dir / "run.json"
    config_path = log_dir / "config.json"
    checkpoints = {
        int(path.stem.removeprefix("model_")): path for path in log_dir.glob("model_*.pt")
        if path.stem.removeprefix("model_").isdigit()
    }
    if not args.resume and (run_path.exists() or config_path.exists() or checkpoints
                            or any(log_dir.glob("events.out.tfevents.*"))):
        raise FileExistsError(f"В {log_dir} уже есть результаты. Для свежего запуска освободите каталог.")
    if args.resume and checkpoints and Path(args.resume).resolve() != checkpoints[max(checkpoints)].resolve():
        raise ValueError(f"В каталоге {log_dir} продолжайте с последнего чекпоинта {checkpoints[max(checkpoints)]}")

    print(f"Среда:            {ENV_NAME}")
    print(f"Устройство:       {device}")
    print(f"Параллельных сред: {num_envs}")
    print(f"Итерации:         {args.max_iters}")
    print(f"Лог/чекпоинты:    {log_dir}")
    print()

    env_cfg = registry.get_default_config(ENV_NAME)
    apply_mjx_overrides_to_playground_cfg(env_cfg)
    apply_experiment(env_cfg, log_dir.name)
    raw_env = registry.load(ENV_NAME, config=env_cfg)

    brax_env = wrapper_torch.RSLRLBraxWrapper(
        raw_env,
        num_actors=num_envs,
        seed=args.seed,
        episode_length=env_cfg.episode_length,
        action_repeat=1,
        device_rank=device_rank,
    )
    brax_env.device = torch.device(device)
    # RSL-RL 3.x Logger обращается к env.cfg, которого нет в RSLRLBraxWrapper
    brax_env.cfg = {}

    cfg_dict = build_runner_cfg(raw_env.observation_size)
    cfg_dict["seed"] = args.seed
    cfg_dict["max_iterations"] = args.max_iters
    cfg_dict["save_interval"] = args.save_interval

    # Сохраняем конфиг до создания runner'а (construct_algorithm делает pop на actor/critic)
    settings = {
        "exp_name": log_dir.name,
        "num_envs": num_envs,
        "seed": args.seed,
        "device": device,
        "learning_rate": cfg_dict["algorithm"]["learning_rate"],
        "reward_scales": env_cfg.reward_config.scales.to_dict(),
    }
    if run_path.exists():
        run = json.loads(run_path.read_text(encoding="utf-8"))
        for field in ("num_envs", "seed", "reward_scales", "learning_rate"):
            if run[field] != settings[field]:
                raise ValueError(f"При продолжении изменился параметр {field}")
        previous = run["sessions"][-1]
        if previous["status"] == "running":
            # При жёстком прерывании время до последнего чекпоинта — нижняя граница.
            saved_at = checkpoints[max(checkpoints)].stat().st_mtime if checkpoints else 0
            previous["elapsed_seconds"] = max(0.0, saved_at - previous["started_at_unix"])
            previous["status"] = "interrupted"
            run["timing_complete"] = False
    else:
        run = {**settings, "argv": sys.argv, "sessions": [], "timing_complete": not args.resume}

    write_json(config_path, cfg_dict)
    print(f"Конфиг сохранён: {config_path}")
    runner = CheckpointRunner(brax_env, cfg_dict, str(log_dir), device=device)

    first_iteration = 0
    if args.resume:
        print(f"Загрузка чекпоинта: {args.resume}")
        runner.load(args.resume, map_location=device)
        first_iteration = runner.current_learning_iteration + 1
        if first_iteration > args.max_iters:
            raise ValueError("--max_iters меньше числа уже выполненных итераций")

    print("=" * 60)
    print("  Начинаю обучение...")
    print("=" * 60)
    print()

    session = {
        "argv": sys.argv,
        "first_iteration": first_iteration,
        "started_at_unix": time.time(),
        "status": "running",
    }
    run["sessions"].append(session)
    run.update(status="running", max_iters=args.max_iters, final_iteration=None)
    write_json(run_path, run)
    t_start = time.perf_counter()
    try:
        if first_iteration < args.max_iters:
            runner.current_learning_iteration = first_iteration
            runner.learn(num_learning_iterations=args.max_iters - first_iteration,
                         init_at_random_ep_len=False)
        last_iteration = runner.current_learning_iteration
        if last_iteration != args.max_iters - 1 or not (log_dir / f"model_{last_iteration}.pt").is_file():
            raise RuntimeError(f"Финальный чекпоинт итерации {args.max_iters - 1} не подтверждён")
        run["final_iteration"] = last_iteration
        session["status"] = "completed"
    except BaseException:
        session["status"] = "interrupted"
        raise
    finally:
        session["elapsed_seconds"] = time.perf_counter() - t_start
        session["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        run["status"] = session["status"]
        run["elapsed_seconds"] = sum(s["elapsed_seconds"] for s in run["sessions"])
        write_json(run_path, run)

    print()
    print("=" * 60)
    elapsed = run["elapsed_seconds"]
    print(f"  Обучение завершено за {elapsed:.0f} с ({elapsed / 60:.1f} мин)")
    print(f"  Логи и чекпоинты: {log_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
