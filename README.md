# PandaPickCube · Практика № 2 по Physical AI

Franka Panda учится переносить куб к случайной цели. Сравниваем заводскую конфигурацию PPO с четырьмя одиночными изменениями. Критерий доставки одинаков для всех политик — в конце эпизода куб должен оказаться строго ближе 5 см к цели.

Основа — [учебный проект Яндекс Практикума](https://git.sourcecraft.dev/practicum/ap-physicalai-1), коммит `70ea0fe0e039846126bd0f87f38738b710a0d515`. Среда и базовый PPO взяты из него. Выбор эксперимента сосредоточен в [train.py](train.py). Оценка использует [inference.py](inference.py). До обучения сохранена [гипотеза для пятого опыта](HYPOTHESIS.md), коммит `320f4d1`.

## Результаты

<!-- results:start -->

| Эксперимент | Точная правка в коде | Команда | Финальный mean_reward | SR, k/10 | Δ mean_reward | Δ SR, п. п. | Время обучения, с | Поведение на инференсе |
|---|---|---|---:|---:|---:|---:|---:|---|
| [baseline](logs/baseline/run.json) · события [1](logs/baseline/events.out.tfevents.1796627972.DESKTOP-SJT9D4M.26.0) | Заводская конфигурация | `python3 train.py --exp_name baseline` | 1403.513 | 10/10 | +0.000 | +0 | 1634.3 | Подвод 10/10, захват 10/10. Медианное расстояние до цели 1.0 см. [Эпизоды](logs/baseline/inference.json) · [Чекпоинт](logs/baseline/model_1000.pt) |
| [max_iters_500](logs/max_iters_500/run.json) · события [1](logs/max_iters_500/events.out.tfevents.1796629559.DESKTOP-SJT9D4M.1055.0) | `max_iters = 500` | `python3 train.py --max_iters 500 --exp_name max_iters_500` | 1303.157 | 8/10 | -100.355 | -20 | 932.5 | Подвод 10/10, захват 10/10. Медианное расстояние до цели 1.8 см. [Эпизоды](logs/max_iters_500/inference.json) · [Чекпоинт](logs/max_iters_500/model_499.pt) |
| [box_target_strong](logs/box_target_strong/run.json) · события [1](logs/box_target_strong/events.out.tfevents.1796630501.DESKTOP-SJT9D4M.1864.0) | `env_cfg.reward_config.scales.box_target = 40.0` | `python3 train.py --exp_name box_target_strong` | 3832.135 | 9/10 | +2428.622 | -10 | 1822.9 | Подвод 9/10, захват 10/10. Медианное расстояние до цели 1.6 см. [Эпизоды](logs/box_target_strong/inference.json) · [Чекпоинт](logs/box_target_strong/model_1000.pt) |
| [qpos_strong](logs/qpos_strong/run.json) · события [1](logs/qpos_strong/events.out.tfevents.1796632239.DESKTOP-SJT9D4M.2921.0) | `env_cfg.reward_config.scales.robot_target_qpos = 30.0` | `python3 train.py --exp_name qpos_strong` | 4536.765 | 0/10 | +3133.252 | -100 | 1543.6 | Подвод 0/10, захват 0/10. Медианное расстояние до цели 38.5 см. [Эпизоды](logs/qpos_strong/inference.json) · [Чекпоинт](logs/qpos_strong/model_1000.pt) |
| [box_target_zero](logs/box_target_zero/run.json) · события [1](logs/box_target_zero/events.out.tfevents.1796633704.DESKTOP-SJT9D4M.3937.0) | `env_cfg.reward_config.scales.box_target = 0.0` | `python3 train.py --exp_name box_target_zero` | 615.228 | 0/10 | -788.285 | -100 | 1667.7 | Подвод 10/10, захват 0/10. Медианное расстояние до цели 38.5 см. [Эпизоды](logs/box_target_zero/inference.json) · [Чекпоинт](logs/box_target_zero/model_1000.pt) |

![Кривые mean_reward](results/reward_curves.png)

### Четыре заданных опыта

Медианы mean_reward в начале и конце обучения (размер окна — 25) у baseline составили 284.20 → 1419.62, а при сокращении обучения с 1001 до 500 итераций — 284.20 → 1251.33. Эти политики тратили в среднем 1.63 и 1.86 с на итерацию и доставили куб в 10/10 и 8/10 эпизодов соответственно. При росте `box_target` с 8 до 40 награда изменилась с 1084.23 на итерации 800 до 3832.13 к концу обучения, а политика доставила куб в 9/10 эпизодов. При весе `robot_target_qpos=30` награда составила 4502.16 на итерации 200 и 4536.76 в конце, при этом захват приблизился к кубу в 0/10 эпизодов, а доставок было 0/10. Наибольшее по модулю отклонение SR от baseline наблюдалось у `qpos_strong` (-100 п. п.).

### Проверка гипотезы о нулевом весе доставки

До запуска ожидалось, что при `box_target = 0` вместо 8 куб будут реже доставлять до цели и финальный mean_reward снизится. Приближение захвата к кубу по-прежнему поощряется с весом 4. [Исходная гипотеза](HYPOTHESIS.md)

Финальный mean_reward у baseline и при нулевом весе составил 1403.513 и 615.228 соответственно — прогноз снижения подтвердился. SR составил 10/10 и 0/10 — прогноз снижения подтвердился.

Рука приблизилась к кубу в 10/10 эпизодов, в 10 из них перенос до цели остался незавершённым. В эпизоде 1 (seed 42) куб остался на высоте не более 20 см, расстояние до цели изменилось с 22.8 до 34.7 см. Подвод без доставки согласуется с сохранённой наградой за близость захвата. [Десять эпизодов](logs/box_target_zero/inference.json)

<!-- results:end -->

Абсолютная тренировочная награда после изменения весов относится к другой целевой функции. Сравнивать доставку между опытами позволяет общий SR. При десяти эпизодах одна дополнительная доставка меняет SR на 10 процентных пунктов.

В видеоповторе показаны первые два эпизода оценки (seed 42 и 43). Слева baseline поднимает зелёный куб к полупрозрачной красной цели. Справа при `box_target=0` захват наклоняется к кубу и сдвигает его по поверхности. Конечные расстояния и флаги обоих повторов сверены с журналами оценки. [Посмотреть сравнение, MP4](results/baseline-vs-zero.mp4)

## Условия эксперимента

| Параметр | Откуда берётся при запуске | Базовое значение | Что меняет |
|---|---|---:|---|
| `num_envs` | `train.py --num_envs` → `device_utils.default_num_envs` → `RSLRLBraxWrapper(num_actors=…)` | 4096 на CUDA, 64 на CPU/MPS | Сколько независимых траекторий собирается параллельно. При 40 шагах на среду определяет размер выборки одного обновления. |
| `learning_rate` | `train.py` → `config.build_runner_cfg` → `manipulation_params.rsl_rl_config("PandaPickCube").algorithm.learning_rate` | 0,001 | Начальный шаг оптимизатора. В ходе обучения PPO корректирует его по расхождению политик при `schedule="adaptive"`. |
| `max_iters` | `train.py --max_iters` → `runner.learn` | 1001 | Число итераций сбора данных и обновления PPO. Нумерация с нуля, поэтому последняя базовая итерация — 1000. |
| `gripper_box` | `train.py` → `registry.get_default_config("PandaPickCube").reward_config.scales.gripper_box` → `registry.load` | 4,0 | Вес поощрения за близость захвата к кубу. Он одинаков во всех пяти опытах. |

У всех политик одинаковая начальная инициализация при seed 1. Длина эпизода — до 150 управляющих шагов. Базовые веса `box_target=8.0` и `robot_target_qpos=0.3`. Компонента `box_target` учитывает положение и ориентацию куба и включается после приближения захвата к нему на расстояние менее 1,2 см. Компонента `robot_target_qpos` поощряет близость суставов к исходной позе.

Финальный `mean_reward` — значение `Train/mean_reward` на последней итерации. RSL-RL усредняет полные награды последних 100 завершённых тренировочных эпизодов. Длительность измеряется монотонным таймером `time.perf_counter()` вокруг `runner.learn`, включая компиляцию, выполненную внутри него. Кэш JAX общий между запусками. Оценка проводится отдельно на seed 42–51, со случайным начальным положением куба из среды и нулевым добавочным шумом наблюдений. Подъём куба выше 0,2 м в любой момент даёт флаг «захват». Для SR учитывается только флаг «успех» в конце эпизода.

## Как повторить

Команды выполняются из корня этого репозитория в Linux. На рабочей машине установлены NVIDIA GeForce RTX 5070 (12 ГиБ), AMD Ryzen 9 9950X и 32 ГБ оперативной памяти. Для работы используется Ubuntu 22.04.5 в WSL 2. [Скрипт подготовки](scripts/setup_wsl_gpu.sh) создаёт изолированное окружение с поддержкой CUDA для RTX 5070 и загружает модель Panda по фиксированному коммиту MuJoCo Menagerie.

```bash
bash scripts/setup_wsl_gpu.sh
source "$HOME/.local/share/physical-ai-practice-2/venv/bin/activate"
export MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="$HOME/.cache/panda-pick-cube/jax"
```

Исходный проект также содержит [скрипт запуска Docker](scripts/run_container.sh) и [ноутбук Colab](train.ipynb). В ноутбуке своя копия тренировочного кода. Для воспроизведения опытов с изменённой наградой используйте файлы этого репозитория.

```bash
python3 scripts/run_suite.py --smoke
python3 scripts/run_suite.py
python3 scripts/report.py
```

Первая команда проверяет создание среды, четыре итерации PPO, запись чекпоинта и один эпизод оценки. Вторая последовательно обучает пять свежих политик и оценивает каждую. Если результаты уже входят в ваш клон, для их проверки достаточно `python3 scripts/report.py`. Для нового независимого повторения создайте рабочую копию, сохраните в ней старые логи под другим именем и запустите серию:

```bash
git worktree add --detach ../panda-repeat HEAD
cd ../panda-repeat
if [ -d logs ]; then mv -- logs reference-logs; fi
python3 scripts/run_suite.py
python3 scripts/report.py
```

Для отдельного опыта, например с усиленным весом доставки, используйте `python3 scripts/run_suite.py --only box_target_strong`.

Точные команды обучения в активированной среде:

```bash
python3 train.py --exp_name baseline
python3 train.py --max_iters 500 --exp_name max_iters_500
python3 train.py --exp_name box_target_strong
python3 train.py --exp_name qpos_strong
python3 train.py --exp_name box_target_zero
```

Для трёх опытов с наградой имя запуска выбирает одно присваивание в `env_cfg.reward_config.scales` перед созданием среды. Конфигурация загружается заново для каждого процесса. При обрыве повторный запуск `scripts/run_suite.py` подбирает чекпоинт с наибольшим **числовым** номером. Оценку готового baseline можно выполнить командой:

```bash
python3 inference.py --checkpoint logs/baseline/model_1000.pt --episodes 10 --headless
```

Для видеоповтора одной политики задайте отдельные имена видео и протокола:

```bash
python3 inference.py --checkpoint logs/box_target_zero/model_1000.pt --seed 42 --episodes 2 \
  --record logs/replay/zero.mp4 --json logs/replay/zero.json
```

### Прерванная попытка baseline

7 декабря 2026 года компьютер выключился во время первого запуска. Последняя запись — итерация 169 из диапазона 0–1000, `mean_reward=575,64`. Последний сохранённый чекпоинт содержит политику после итерации 150. При выключении поле `status` в журнале запуска осталось равным `running`. Для итогового сравнения baseline запустили заново со свежей политикой.

Архив первой попытки содержит [вывод обучения](logs/attempts/20261207-poweroff/baseline/train.stdout.txt), [события TensorBoard](logs/attempts/20261207-poweroff/baseline/events.out.tfevents.1796602123.DESKTOP-SJT9D4M.3712.0), [настройки PPO](logs/attempts/20261207-poweroff/baseline/config.json), [журнал запуска](logs/attempts/20261207-poweroff/baseline/run.json) и [чекпоинт 150](logs/attempts/20261207-poweroff/baseline/model_150.pt).

Чтобы продолжить эту попытку отдельно, выполните из корня проекта в активированном окружении команду ниже. Она запишет итерации 151–1000 в `logs/baseline_recovery/`.

```bash
python3 train.py --exp_name baseline_recovery --max_iters 1001 \
  --resume logs/attempts/20261207-poweroff/baseline/model_150.pt
```
