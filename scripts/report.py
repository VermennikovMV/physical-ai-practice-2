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
        initial = math.dist(episode["initial_cube_xyz_m"], episode["target_xyz_m"])
        require(math.isclose(initial, episode["initial_distance_m"], rel_tol=1e-5, abs_tol=1e-7),
                f"Начальное расстояние в эпизоде {i + 1} противоречит координатам")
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
    baseline, _, original_episodes, base_checkpoint = results["baseline"]
    ppo = read_json(base_checkpoint.parent / "config.json")
    require(re.fullmatch(r"cuda(?::\d+)?", baseline["device"]) and baseline["num_envs"] == 4096,
            "Базовая линия требует 4096 сред на CUDA")
    require(baseline["seed"] == ppo["seed"] == 1 and
            baseline["learning_rate"] == ppo["algorithm"]["learning_rate"] == 0.001,
            "В базовой конфигурации PPO требуются seed=1 и learning_rate=0.001")
    scales = baseline["reward_scales"]
    require(scales["box_target"] == 8.0 and scales["robot_target_qpos"] == 0.3 and scales["gripper_box"] == 4.0,
            "Веса награды baseline отличаются от заводских")
    for name, (meta, _, episodes, checkpoint) in results.items():
        config = read_json(checkpoint.parent / "config.json")
        require(config == {**ppo, "max_iterations": meta["max_iters"]},
                f"{name}: config.json отличается от ожидаемой конфигурации PPO")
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


def make_conclusions(results):
    base = results["baseline"]
    names = RUNS[:4]
    # Сравниваем одинаковые окна в базовом и сокращённом опытах.
    width = max(1, min(25, *(len(results[name][1]) // 2 for name in names[:2])))
    success = {name: sum(ep["success"] for ep in run[2]) for name, run in results.items()}
    trend = {}
    cost = {}
    for name in names[:2]:
        meta, curve, _, _ = results[name]
        start = median(value for _, value in curve[:width])
        end = median(value for _, value in curve[-width:])
        trend[name] = f"{start:.2f} → {end:.2f}"
        cost[name] = meta["elapsed_seconds"] / meta["max_iters"]

    differences = {name: 10 * (success[name] - success["baseline"]) for name in names[1:]}
    largest = max(abs(delta) for delta in differences.values())
    leaders = ", ".join(f"`{name}` ({delta:+d} п. п.)" for name, delta in differences.items() if abs(delta) == largest)
    comparison = f"Наибольшее по модулю отклонение SR от baseline наблюдалось у {leaders}." if largest else (
        f"У всех четырёх политик SR совпал и составил {success['baseline']}/10."
    )
    box_step, box_value = min(results["box_target_strong"][1], key=lambda point: abs(point[0] - 800))
    qpos_step, qpos_value = min(results["qpos_strong"][1], key=lambda point: abs(point[0] - 200))
    qpos_approaches = sum(ep["reached_box"] for ep in results["qpos_strong"][2])
    paragraphs = [
        "### Четыре заданных опыта",
        f"Медианы mean_reward в начале и конце обучения (размер окна — {width}) у baseline составили {trend['baseline']}, "
        f"а при сокращении обучения с 1001 до 500 итераций — {trend['max_iters_500']}. "
        f"Эти политики тратили в среднем {cost['baseline']:.2f} и {cost['max_iters_500']:.2f} с на итерацию "
        f"и доставили куб в {success['baseline']}/10 и {success['max_iters_500']}/10 эпизодов соответственно. "
        f"При росте `box_target` с 8 до 40 награда изменилась с {box_value:.2f} на итерации "
        f"{box_step} до {results['box_target_strong'][1][-1][1]:.2f} к концу обучения, "
        f"а политика доставила куб в {success['box_target_strong']}/10 эпизодов. "
        f"При весе `robot_target_qpos=30` награда составила {qpos_value:.2f} на итерации {qpos_step} "
        f"и {results['qpos_strong'][1][-1][1]:.2f} в конце, при этом захват приблизился к кубу "
        f"в {qpos_approaches}/10 эпизодов, а доставок было {success['qpos_strong']}/10. " + comparison,
        "### Проверка гипотезы о нулевом весе доставки",
    ]
    name = "box_target_zero"
    _, curve, episodes, _ = results[name]
    reached = sum(ep["reached_box"] for ep in episodes)
    missed = sum(ep["reached_box"] and not ep["success"] for ep in episodes)
    example = next((ep for ep in episodes if ep["reached_box"] and not ep["success"]), episodes[0])

    def verdict(value, original):
        if value < original:
            return "прогноз снижения подтвердился"
        if value == original:
            return "значения совпали, прогноз снижения не подтвердился"
        return "получен рост, противоположный прогнозу"

    r0, r1 = base[1][-1][1], curve[-1][1]
    k0, k1 = success["baseline"], success[name]
    paragraphs.extend([
        "До запуска ожидалось, что при `box_target = 0` вместо 8 куб будут реже доставлять до цели "
        "и финальный mean_reward снизится. Приближение захвата к кубу по-прежнему поощряется с весом 4. "
        "[Исходная гипотеза](HYPOTHESIS.md)",
        f"Финальный mean_reward у baseline и при нулевом весе составил {r0:.3f} и {r1:.3f} соответственно — "
        f"{verdict(r1, r0)}. SR составил {k0}/10 и {k1}/10 — {verdict(k1, k0)}.",
        f"Рука приблизилась к кубу в {reached}/10 эпизодов, в {missed} из них перенос до цели остался "
        f"незавершённым. В эпизоде {example['episode']} (seed {example['seed']}) "
        f"куб {'поднялся выше' if example['grasped'] else 'остался на высоте не более'} 20 см, "
        f"расстояние до цели изменилось с {example['initial_distance_m']*100:.1f} до "
        f"{example['final_distance_m']*100:.1f} см. " + (
            "Подвод без доставки согласуется с сохранённой наградой за близость захвата."
            if missed else "При нулевом весе доставки приближение куба к цели больше не даёт прямого бонуса."
        ) + " [Десять эпизодов](logs/box_target_zero/inference.json)",
    ])
    return "\n\n".join(paragraphs)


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
        section = "\n\n".join((make_table(results), "![Кривые mean_reward](results/reward_curves.png)",
                               make_conclusions(results)))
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
