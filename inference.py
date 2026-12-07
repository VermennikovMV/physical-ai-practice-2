"""Инференс обученной политики PandaPickCube.

Запуск:
    python3 inference.py --checkpoint logs/PandaPickCube_20240322_143025/model_300.pt
    python3 inference.py --checkpoint logs/.../model_300.pt --record video.mp4
    python3 inference.py --checkpoint logs/.../model_300.pt --episodes 10 --headless
"""

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import sys

from device_utils import (
    apply_mjx_overrides_to_playground_cfg,
    default_torch_device,
    rslrl_brax_wrapper_jax_device_rank,
)

import jax
import mujoco
import numpy as np
import torch
from mujoco_playground import registry, wrapper_torch
from rsl_rl.runners import OnPolicyRunner

from config import ENV_NAME, build_runner_cfg


jax.config.update("jax_default_matmul_precision", "highest")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Инференс обученной политики PandaPickCube"
    )
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Путь к чекпоинту model_N.pt")
    parser.add_argument("--device", type=str, default=None,
                        help="Устройство PyTorch (по умолчанию: лучший доступный cuda/mps/cpu)")
    parser.add_argument("--record", type=str, default=None,
                        help="Путь для сохранения видео (mp4)")
    parser.add_argument("--headless", action="store_true",
                        help="Оценка без интерактивного окна")
    parser.add_argument("--json", type=Path,
                        help="Путь к результатам оценки без окна "
                             "(по умолчанию inference.json рядом с чекпоинтом)")
    parser.add_argument("--episodes", type=int, default=5,
                        help="Количество эпизодов (default: 5)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42)")
    parser.add_argument("--cube_x", type=float, default=None,
                        help="Начальная позиция куба по оси X (по умолчанию — случайная)")
    parser.add_argument("--cube_y", type=float, default=None,
                        help="Начальная позиция куба по оси Y (по умолчанию — случайная)")
    parser.add_argument("--obs_noise", type=float, default=0.0,
                        help="Стандартное отклонение гауссовского шума, "
                             "добавляемого к наблюдениям на каждом шаге "
                             "(имитация шума сенсоров; по умолчанию 0.0 — без шума)")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes должно быть положительным")
    return args


# Порог по z-координате куба: если в течение эпизода куб поднялся выше,
# считаем, что робот его успешно схватил (оторвал от стола).
GRASP_Z_THRESHOLD = 0.2

# Порог по евклидову расстоянию между кубом и целью: если в конце эпизода
# расстояние меньше порога, эпизод засчитывается как успешный (success rate).
SUCCESS_THRESHOLD = 0.05


def _maybe_add_obs_noise(obs_torch: torch.Tensor, obs_noise: float) -> torch.Tensor:
    if obs_noise > 0.0:
        obs_torch = obs_torch + torch.randn_like(obs_torch) * obs_noise
    return obs_torch


def _cube_z(state) -> float:
    return float(state.data.qpos[..., 11])


def _box_pos(state) -> np.ndarray:
    # Куб — freejoint после 9 DOF руки (7 arm + 2 gripper);
    # qpos[9:12] — это его x, y, z.
    return np.asarray(state.data.qpos[..., 9:12], dtype=float)


def _target_pos(state) -> np.ndarray:
    return np.array(state.info["target_pos"]).flatten()


def _pos_err(state) -> float:
    return float(np.linalg.norm(_target_pos(state) - _box_pos(state)))


def build_runner(checkpoint_path: str, device: str) -> OnPolicyRunner:
    """Создаёт OnPolicyRunner и загружает чекпоинт."""
    device_rank = rslrl_brax_wrapper_jax_device_rank(device)

    env_cfg = registry.get_default_config(ENV_NAME)
    apply_mjx_overrides_to_playground_cfg(env_cfg)
    raw_env = registry.load(ENV_NAME, config=env_cfg)

    brax_env = wrapper_torch.RSLRLBraxWrapper(
        raw_env,
        num_actors=1,
        seed=1,
        episode_length=env_cfg.episode_length,
        action_repeat=1,
        device_rank=device_rank,
    )
    brax_env.device = torch.device(device)
    # RSL-RL 3.x Logger обращается к env.cfg, которого нет в RSLRLBraxWrapper
    brax_env.cfg = {}

    cfg_dict = build_runner_cfg(raw_env.observation_size)

    checkpoint_dir = os.path.dirname(os.path.abspath(checkpoint_path))
    runner = OnPolicyRunner(brax_env, cfg_dict, checkpoint_dir, device=device)
    # Чекпоинт с Colab/GPU хранит тензоры на CUDA; без map_location torch.load падает на CPU/MPS.
    runner.load(checkpoint_path, map_location=device)
    return runner


def _override_cube_pos(state, cube_x, cube_y):
    """Переопределяет начальную позицию куба в состоянии среды.

    Куб — freejoint после 9 DOF руки (7 arm + 2 gripper).
    qpos индексы: 9 = x, 10 = y.
    """
    qpos = state.data.qpos
    if cube_x is not None:
        qpos = qpos.at[..., 9].set(cube_x)
    if cube_y is not None:
        qpos = qpos.at[..., 10].set(cube_y)
    data = state.data.replace(qpos=qpos)
    return state.replace(data=data)


def rollout_single_episode(policy, rng, episode_length, is_dict_obs, jit_reset, jit_step,
                           cube_x=None, cube_y=None, obs_noise=0.0, render_every=None):
    """Возвращает измерения эпизода и состояния для кадров при записи видео."""
    state = jit_reset(rng)
    if cube_x is not None or cube_y is not None:
        state = _override_cube_pos(state, cube_x, cube_y)

    frames = [state] if render_every else []
    initial_box = _box_pos(state)
    target = _target_pos(state)
    total_reward = 0.0
    max_cube_z = float(initial_box[2])
    initial_dist = float(np.linalg.norm(target - initial_box))
    min_dist = initial_dist

    for step in range(1, episode_length + 1):
        obs = state.obs["state"] if is_dict_obs else state.obs
        obs_torch = wrapper_torch._jax_to_torch(obs)
        obs_torch = _maybe_add_obs_noise(obs_torch, obs_noise)

        with torch.no_grad():
            actions = policy({"state": obs_torch})
            actions = torch.clip(actions, -1.0, 1.0)

        state = jit_step(state, wrapper_torch._torch_to_jax(actions.flatten()))
        if render_every and step % render_every == 0:
            frames.append(state)
        total_reward += float(state.reward)
        box = _box_pos(state)
        max_cube_z = max(max_cube_z, float(box[2]))
        final_dist = float(np.linalg.norm(target - box))
        min_dist = min(min_dist, final_dist)

        if state.done:
            break

    return {
        "steps": step,
        "reached_box": bool(state.info["reached_box"]),
        "grasped": max_cube_z > GRASP_Z_THRESHOLD,
        "success": final_dist < SUCCESS_THRESHOLD,
        "initial_distance_m": initial_dist,
        "min_distance_m": min_dist,
        "final_distance_m": final_dist,
        "max_cube_z_m": max_cube_z,
        "final_cube_z_m": float(box[2]),
        "initial_cube_xyz_m": initial_box.tolist(),
        "final_cube_xyz_m": box.tolist(),
        "target_xyz_m": target.tolist(),
        "total_reward": total_reward,
    }, frames


def run_interactive(env, policy, args, env_cfg, is_dict_obs):
    """Интерактивный режим — рендер через mujoco.viewer (видно через VNC)."""
    import time
    from mujoco import viewer as mj_viewer

    mj_model = env.mj_model

    print("Запуск интерактивного просмотра через mujoco.viewer...")
    print("(видно через VNC: http://localhost:6080/vnc.html)")
    print()

    jit_reset = jax.jit(env.reset)
    jit_step = jax.jit(env.step)

    mj_data = mujoco.MjData(mj_model)
    grasps = 0
    successes = 0
    total_rewards = []
    with mj_viewer.launch_passive(mj_model, mj_data) as viewer:
        for ep in range(args.episodes):
            rng = jax.random.PRNGKey(args.seed + ep)
            state = jit_reset(rng)
            if args.cube_x is not None or args.cube_y is not None:
                state = _override_cube_pos(state, args.cube_x, args.cube_y)
            total_reward = 0.0
            max_cube_z = _cube_z(state)
            final_pos_err = _pos_err(state)

            obs = state.obs["state"] if is_dict_obs else state.obs
            obs_torch = wrapper_torch._jax_to_torch(obs)
            obs_torch = _maybe_add_obs_noise(obs_torch, args.obs_noise)

            for _ in range(env_cfg.episode_length):
                if not viewer.is_running():
                    print("Viewer закрыт.")
                    return

                with torch.no_grad():
                    actions = policy({"state": obs_torch})
                    actions = torch.clip(actions, -1.0, 1.0)

                state = jit_step(
                    state, wrapper_torch._torch_to_jax(actions.flatten())
                )
                total_reward += float(state.reward)
                max_cube_z = max(max_cube_z, _cube_z(state))
                final_pos_err = _pos_err(state)

                mj_data.qpos[:] = np.array(state.data.qpos).flatten()
                mj_data.qvel[:] = np.array(state.data.qvel).flatten()
                mj_data.mocap_pos[:] = np.asarray(state.data.mocap_pos)
                mj_data.mocap_quat[:] = np.asarray(state.data.mocap_quat)
                mujoco.mj_forward(mj_model, mj_data)
                viewer.sync()

                time.sleep(env.dt)

                obs = state.obs["state"] if is_dict_obs else state.obs
                obs_torch = wrapper_torch._jax_to_torch(obs)
                obs_torch = _maybe_add_obs_noise(obs_torch, args.obs_noise)

                if state.done:
                    break

            grasped = max_cube_z > GRASP_Z_THRESHOLD
            success = final_pos_err < SUCCESS_THRESHOLD
            grasps += int(grasped)
            successes += int(success)
            total_rewards.append(total_reward)
            grasp_mark = "✔" if grasped else "✘"
            success_mark = "✔" if success else "✘"
            print(f"  Эпизод {ep + 1}/{args.episodes}: "
                  f"reward = {total_reward:.2f}, захват: {grasp_mark}, "
                  f"успех: {success_mark} (расстояние до цели = {final_pos_err:.3f} м, threshold = {SUCCESS_THRESHOLD:.2f} м)")

    if total_rewards:
        n = len(total_rewards)
        mean_reward = sum(total_rewards) / n
        print(f"\nИтого: захватов {grasps}/{n}, "
              f"success rate = {successes}/{n}, "
              f"средняя награда {mean_reward:.2f}")


def run_evaluation(env, policy, args, env_cfg, is_dict_obs):
    """Оценивает политику на фиксированных seed и сохраняет измерения по эпизодам."""
    jit_reset = jax.jit(env.reset)
    jit_step = jax.jit(env.step)
    render_every = 2
    episodes = []
    with ExitStack() as stack:
        writer = None
        if args.record:
            import imageio.v2 as iio

            Path(args.record).parent.mkdir(parents=True, exist_ok=True)
            writer = stack.enter_context(iio.get_writer(args.record, fps=1 / env.dt / render_every))

        for ep in range(args.episodes):
            seed = args.seed + ep
            row, states = rollout_single_episode(
                policy, jax.random.PRNGKey(seed), env_cfg.episode_length,
                is_dict_obs, jit_reset, jit_step, args.cube_x, args.cube_y,
                args.obs_noise, render_every if writer is not None else None,
            )
            episodes.append({"episode": ep + 1, "seed": seed, **row})
            grasp_mark = "✔" if row["grasped"] else "✘"
            success_mark = "✔" if row["success"] else "✘"
            print(f"  Эпизод {ep + 1}/{args.episodes}: "
                  f"reward = {row['total_reward']:.2f}, захват: {grasp_mark}, "
                  f"успех: {success_mark} (расстояние до цели = {row['final_distance_m']:.6f} м)",
                  flush=True)
            if writer is not None:
                for frame in env.render(states, height=480, width=640):
                    writer.append_data(frame)

    n = len(episodes)
    grasps = sum(row["grasped"] for row in episodes)
    successes = sum(row["success"] for row in episodes)
    mean_reward = sum(row["total_reward"] for row in episodes) / n
    print(f"\nИтого: захватов {grasps}/{n}, "
          f"success rate = {successes}/{n}, "
          f"средняя награда {mean_reward:.2f}")
    checkpoint = Path(args.checkpoint)
    digest = hashlib.sha256()
    with checkpoint.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    results = {
        "checkpoint": {"name": checkpoint.name, "sha256": digest.hexdigest()},
        "env": ENV_NAME,
        "seed": args.seed,
        "cube_x": args.cube_x,
        "cube_y": args.cube_y,
        "obs_noise": args.obs_noise,
        "success_threshold_m": SUCCESS_THRESHOLD,
        "grasp_threshold_m": GRASP_Z_THRESHOLD,
        "episodes": episodes,
        "successes": successes,
        "grasps": grasps,
    }
    output = args.json or checkpoint.with_name("inference.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    draft = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    try:
        draft.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        draft.replace(output)
    finally:
        draft.unlink(missing_ok=True)
    print(f"Результаты эпизодов: {output}")


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = default_torch_device(args.device)

    print(f"Загрузка чекпоинта: {args.checkpoint}")
    runner = build_runner(args.checkpoint, device)
    policy = runner.get_inference_policy(device=device)

    env_cfg = registry.get_default_config(ENV_NAME)
    apply_mjx_overrides_to_playground_cfg(env_cfg)
    env = registry.load(ENV_NAME, config=env_cfg)
    is_dict_obs = isinstance(env.observation_size, dict)

    print(f"Среда:    {ENV_NAME}")
    print(f"Эпизодов: {args.episodes}")
    print()

    if args.headless or args.record or args.json or (sys.platform == "linux" and not os.getenv("DISPLAY")):
        run_evaluation(env, policy, args, env_cfg, is_dict_obs)
    else:
        run_interactive(env, policy, args, env_cfg, is_dict_obs)


if __name__ == "__main__":
    main()
