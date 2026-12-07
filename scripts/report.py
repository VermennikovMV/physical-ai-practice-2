"""Проверить результаты пяти опытов и обновить таблицу и график в README."""

import argparse
import hashlib
import json
import math
import re
import shlex
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from urllib.parse import quote

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


RUNS = ("baseline", "max_iters_500", "box_target_strong", "qpos_strong", "box_target_zero")
CHANGES = {
    "baseline": "Заводская конфигурация",
    "max_iters_500": "`max_iters = 500`",
    "box_target_strong": "`env_cfg.reward_config.scales.box_target = 40.0`",
    "qpos_strong": "`env_cfg.reward_config.scales.robot_target_qpos = 30.0`",
    "box_target_zero": "`env_cfg.reward_config.scales.box_target = 0.0`",
}
SCALE_CHANGES = {
    "box_target_strong": {"box_target": 40.0},
    "qpos_strong": {"robot_target_qpos": 30.0},
    "box_target_zero": {"box_target": 0.0},
}
START, END = "<!-- results:start -->", "<!-- results:end -->"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def reward_curve(directory, final_step, sessions):
    events = EventAccumulator(str(directory), size_guidance={"scalars": 0}, purge_orphaned_data=False)
    events.Reload()
    tags = events.Tags()["scalars"]
    tag = next((name for name in ("Train/mean_reward", "Training/mean_reward") if name in tags), None)
    require(tag, "В TensorBoard отсутствует скаляр mean_reward по итерациям")
    points = []
    records = events.Scalars(tag)
    for i, session in enumerate(sessions):
        start = session["started_at_unix"]
        end = sessions[i + 1]["started_at_unix"] if i + 1 < len(sessions) else math.inf
        # Возобновление со старого чекпоинта отменяет шаги, выполненные после его сохранения.
        points = [(step, value) for step, value in points if step < session["first_iteration"]]
        points.extend((event.step, event.value) for event in records if start <= event.wall_time < end)
    require(points and points[-1][0] == final_step, f"Нет финального значения на шаге {final_step}")
    steps = [step for step, _ in points]
    require(min(steps) >= 0 and steps == sorted(set(steps)), "Повтор или нарушение порядка шагов в TensorBoard")
    require(all(math.isfinite(value) for _, value in points), "Нечисловое значение mean_reward")
    return points


def read_run(root, name):
    directory = root / "logs" / name
    meta = read_json(directory / "run.json")
    final_step = (500 if name == "max_iters_500" else 1001) - 1
    require(meta["status"] == "completed", "Обучение не завершилось")
    require(meta["sessions"] and meta["sessions"][0]["first_iteration"] == 0 and meta["exp_name"] == name,
            "Отсутствует начало независимого запуска")
    require(meta["max_iters"] == final_step + 1 and meta["final_iteration"] == final_step,
            f"Ожидалось {final_step + 1} итераций и последний шаг {final_step}")
    require(meta["timing_complete"] and math.isfinite(meta["elapsed_seconds"]) and meta["elapsed_seconds"] > 0,
            "Отсутствует полное измерение длительности обучения")
    curve = reward_curve(directory, final_step, meta["sessions"])

    numbered = [(int(m.group(1)), path) for path in directory.glob("model_*.pt")
                if (m := re.fullmatch(r"model_(\d+)\.pt", path.name)) and path.is_file()]
    require(numbered, "Чекпоинты отсутствуют")
    number, checkpoint = max(numbered)
    require(number == final_step, f"Наибольший номер чекпоинта {number}, ожидался {final_step}")
    evidence = read_json(directory / "inference.json")
    require(evidence["checkpoint"]["name"] == checkpoint.name, "Инференс выполнен на другом чекпоинте")
    require(hashlib.sha256(checkpoint.read_bytes()).hexdigest() == evidence["checkpoint"]["sha256"],
            "Контрольная сумма чекпоинта отличается от указанной при инференсе")

    episodes = evidence["episodes"]
    require(len(episodes) == 10, "Нужны результаты ровно десяти эпизодов")
    require(evidence["env"] == "PandaPickCube" and evidence["seed"] == 42 and
            evidence["obs_noise"] == 0 and evidence["cube_x"] is None and evidence["cube_y"] is None,
            "Условия оценки отличаются от заданных")
    require(evidence["success_threshold_m"] == 0.05 and evidence["grasp_threshold_m"] == 0.2,
            "Пороги успеха или захвата отличаются от условий оценки")
    for i, episode in enumerate(episodes):
        require(episode["episode"] == i + 1 and episode["seed"] == evidence["seed"] + i,
                "Неверная последовательность эпизодов или seed")
        require(all(len(episode[key]) == 3 for key in ("initial_cube_xyz_m", "final_cube_xyz_m", "target_xyz_m")),
                f"Неполные координаты в эпизоде {i + 1}")
        distance = math.dist(episode["final_cube_xyz_m"], episode["target_xyz_m"])
        final = episode["final_distance_m"]
        require(math.isfinite(final) and math.isclose(distance, final, rel_tol=1e-5, abs_tol=1e-7),
                f"Расстояние в эпизоде {i + 1} противоречит конечным координатам")
        require(episode["success"] is (final < 0.05), f"Неверный флаг успеха в эпизоде {i + 1}")
        require(episode["grasped"] is (episode["max_cube_z_m"] > 0.2), f"Неверный флаг захвата в эпизоде {i + 1}")
    require(sum(ep["success"] for ep in episodes) == evidence["successes"] and
            sum(ep["grasped"] for ep in episodes) == evidence["grasps"], "Итоги инференса расходятся с эпизодами")
    return meta, curve, episodes, checkpoint


def validate_comparability(results):
    baseline, _, original_episodes, _ = results["baseline"]
    scales = baseline["reward_scales"]
    require(scales["box_target"] == 8.0 and scales["robot_target_qpos"] == 0.3,
            "Веса награды baseline отличаются от заводских")
    for name, (meta, _, episodes, _) in results.items():
        require(meta["reward_scales"] == {**scales, **SCALE_CHANGES.get(name, {})},
                f"Веса награды расходятся с условиями {name}")
        for key in ("seed", "num_envs", "learning_rate", "device"):
            require(meta[key] == baseline[key], f"{name} отличается от baseline по {key}")
        for ep, original in zip(episodes, original_episodes):
            for key in ("seed", "initial_cube_xyz_m", "target_xyz_m"):
                require(ep[key] == original[key], f"{name}, эпизод {ep['episode']}: различается {key}")


def make_table(results):
    rows = [
        "| Эксперимент | Точная правка в коде | Команда | Финальный mean_reward | SR, k/10 | "
        "Δ mean_reward | Δ SR, п. п. | Время обучения, с | Поведение на инференсе |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    base_reward = results["baseline"][1][-1][1]
    base_successes = sum(ep["success"] for ep in results["baseline"][2])
    for name, (meta, curve, episodes, checkpoint) in results.items():
        reward = curve[-1][1]
        successes = sum(ep["success"] for ep in episodes)
        reached = sum(ep["reached_box"] for ep in episodes)
        grasps = sum(ep["grasped"] for ep in episodes)
        distance = median(ep["final_distance_m"] for ep in episodes)
        command = shlex.join(["python3", "train.py", *meta["argv"][1:]])
        directory = f"logs/{quote(name)}"
        events = sorted(checkpoint.parent.glob("events.out.tfevents.*"))
        event_links = ", ".join(f"[{i}]({directory}/{quote(path.name)})" for i, path in enumerate(events, 1))
        rows.append(
            f"| [{name}]({directory}/run.json) · события {event_links} | {CHANGES[name]} | `{command}` | "
            f"{reward:.3f} | {successes}/10 | "
            f"{reward-base_reward:+.3f} | {10*(successes-base_successes):+d} | {meta['elapsed_seconds']:.1f} | "
            f"Подвод {reached}/10, захват {grasps}/10. Медианное расстояние до цели {distance*100:.1f} см. "
            f"[Эпизоды]({directory}/inference.json) · [Чекпоинт]({directory}/{checkpoint.name}) |"
        )
    return "\n".join(rows)


def plot_curves(results, path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator

    groups = (("baseline", "max_iters_500"), ("box_target_strong",), ("qpos_strong",), ("box_target_zero",))
    colors = ("#124c73", "#b7471c", "#166752", "#82438e", "#8a591e")
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex=True, constrained_layout=True)
    for axis, group in zip(axes.flat, groups):
        for name in group:
            steps, values = zip(*results[name][1])
            axis.plot(steps, values, linewidth=1.2, color=colors[RUNS.index(name)], label=name,
                      linestyle="--" if name == "max_iters_500" else "-")
        axis.set(xlim=(0, 1000), ylabel="mean_reward")
        axis.yaxis.set_major_locator(MaxNLocator(5))
        axis.grid(axis="y", alpha=0.25)
        axis.legend(frameon=False, loc="best")
    for axis in axes[-1]:
        axis.set_xlabel("Итерация PPO (нумерация RSL-RL)")
    fig.suptitle("Награда по итерациям обучения", fontsize=15)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Корень репозитория с README.md и каталогом logs")
    root = parser.parse_args().root
    results = {}
    for name in RUNS:
        try:
            results[name] = read_run(root, name)
        except (OSError, ValueError, KeyError) as error:
            parser.exit(1, f"{name}: {error}\n")
    try:
        validate_comparability(results)
        readme = root / "README.md"
        old = readme.read_text(encoding="utf-8")
        require(old.count(START) == old.count(END) == 1 and old.index(START) < old.index(END),
                f"В README.md нужна одна пара маркеров {START} и {END}")
        before, _, tail = old.partition(START)
        _, _, after = tail.partition(END)
        section = make_table(results) + "\n\n![Кривые mean_reward](results/reward_curves.png)"
        with TemporaryDirectory(dir=root) as temporary:
            temp = Path(temporary)
            plot_curves(results, temp / "curves.png")
            (temp / "README.md").write_text(f"{before}{START}\n\n{section}\n\n{END}{after}", encoding="utf-8")
            (root / "results").mkdir(exist_ok=True)
            (temp / "curves.png").replace(root / "results" / "reward_curves.png")
            (temp / "README.md").replace(readme)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    print("Проверены пять финальных чекпоинтов и 50 эпизодов. Обновлены README.md и results/reward_curves.png.")


if __name__ == "__main__":
    main()
