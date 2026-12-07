# Практика № 2. Перенос куба в PandaPickCube

**Базовая политика доставила куб к цели в 10 эпизодах из 10.** Самую высокую награду получила модель, у которой вес награды за удержание исходной позы увеличили с 0,3 до 30. При проверке её захват ни разу не подошёл к кубу.

В этой практике курса Physical AI манипулятор Franka Panda учится переносить куб к случайной цели. Пять политик PPO обучены с нуля с одним seed обучения (1). Для проверки взяты одни и те же десять пар начальных положений куба и цели (seed 42–51). Доставка засчитывалась, если в конце эпизода расстояние от центра куба до цели было строго меньше 5 см.

## Результаты

Награда — `Train/mean_reward` последней итерации обучения, SR — доля успешных доставок (k/10). Разницы рассчитаны относительно baseline до округления. В последнем столбце указано, в скольких эпизодах захват подошёл к центру куба ближе чем на 1,2 см и в скольких центр куба хотя бы раз поднялся выше 20 см.

<!-- results:start -->

| Опыт | Правка | Команда | Награда | SR | Δ награды | Δ SR, п. п. | Мин:с | Подвод / подъём |
|---|---|---|---:|---:|---:|---:|---:|---|
| [baseline](logs/baseline)<br>[веса](logs/baseline/model_1000.pt) | По умолчанию | <details><summary>Запуск</summary><code>python3 train.py --exp_name baseline</code></details> | [1403,51](logs/baseline/train.stdout.txt) | [10/10](logs/baseline/inference.json) | 0 | 0 | [27:14](logs/baseline/run.json) | 10 / 10 |
| [max_iters_500](logs/max_iters_500)<br>[веса](logs/max_iters_500/model_499.pt) | `--max_iters 500` | <details><summary>Запуск</summary><code>python3 train.py --max_iters 500 --exp_name max_iters_500</code></details> | [1303,16](logs/max_iters_500/train.stdout.txt) | [8/10](logs/max_iters_500/inference.json) | -100,36 | -20 | [15:32](logs/max_iters_500/run.json) | 10 / 10 |
| [box_target_strong](logs/box_target_strong)<br>[веса](logs/box_target_strong/model_1000.pt) | `scales.box_target = 40.0` | <details><summary>Запуск</summary><code>python3 train.py --exp_name box_target_strong</code></details> | [3832,13](logs/box_target_strong/train.stdout.txt) | [9/10](logs/box_target_strong/inference.json) | +2428,62 | -10 | [30:23](logs/box_target_strong/run.json) | 9 / 10 |
| [qpos_strong](logs/qpos_strong)<br>[веса](logs/qpos_strong/model_1000.pt) | `scales.robot_target_qpos = 30.0` | <details><summary>Запуск</summary><code>python3 train.py --exp_name qpos_strong</code></details> | [4536,76](logs/qpos_strong/train.stdout.txt) | [0/10](logs/qpos_strong/inference.json) | +3133,25 | -100 | [25:44](logs/qpos_strong/run.json) | 0 / 0 |
| [box_target_zero](logs/box_target_zero)<br>[веса](logs/box_target_zero/model_1000.pt) | `scales.box_target = 0.0` | <details><summary>Запуск</summary><code>python3 train.py --exp_name box_target_zero</code></details> | [615,23](logs/box_target_zero/train.stdout.txt) | [0/10](logs/box_target_zero/inference.json) | -788,28 | -100 | [27:48](logs/box_target_zero/run.json) | 10 / 0 |

<!-- results:end -->

В каждой строке можно раскрыть команду обучения. Название опыта ведёт к его файлам, награда — к логу обучения, SR — к десяти эпизодам с координатами, время — к замеру в `run.json`. Для оценки взят чекпоинт с наибольшим номером итерации. В коде `scales` обозначает `env_cfg.reward_config.scales`. [Выбор весов в train.py](train.py#L72-L79)

### Длина обучения и веса награды

У baseline и короткого запуска совпали все 497 значений награды на общих итерациях 3–499. Остановка после 500 итераций сэкономила 11 минут 42 секунды. Рука по-прежнему поднимала куб во всех эпизодах, но при seed 45 и 49 оставила его в 10,9 и 8,2 см от цели. [Эпизоды короткого запуска](logs/max_iters_500/inference.json)

При увеличении веса близости куба к цели с 8 до 40 награда выросла с 1084 на итерации 800 до 3832 на итерации 1000. Единственный промах пришёлся на seed 45 — куб остановился в 6,95 см от цели. Сильнее всего на доставку повлиял вес исходной позы (`robot_target_qpos`, с 0,3 до 30). Награда превысила 4500 уже на итерации 200, а при оценке куб во всех десяти эпизодах остался на высоте 3 см. [Эпизоды с усиленной наградой за доставку](logs/box_target_strong/inference.json) · [Эпизоды с усиленной наградой за позу](logs/qpos_strong/inference.json)

![Кривые награды по итерациям PPO. Базовый и короткий запуски показаны на одних осях.](results/reward_curves.png)

При смене весов меняется сама формула награды. Так, за удержание исходной позы политика могла получать больше баллов, даже когда куб оставался на месте. Порог доставки во всех опытах одинаков, поэтому SR можно сравнивать напрямую. На этой выборке разница между 9/10 и 10/10 — один эпизод.

### Что произойдёт без награды за доставку?

В пятом опыте вес `box_target` уменьшили с 8 до 0, сохранив вес приближения захвата к кубу (`gripper_box = 4`). До обучения ожидалось, что финальная награда и SR снизятся, а рука по-прежнему будет подходить к кубу. [Гипотеза, зафиксированная до запуска](https://github.com/VermennikovMV/physical-ai-practice-2/commit/320f4d1511abc22a8b06b93e10abf7a28c218680)

Оба количественных прогноза подтвердились. Финальная награда упала с **1403,51 до 615,23**, SR — с **10/10 до 0/10**. Рука подошла к кубу во всех десяти эпизодах. Максимальная высота его центра составила всего 3,6–4,6 см. На видео для seed 42 и 43 базовая политика поднимает куб к красной цели, а при нулевом весе рука сдвигает его у поверхности. Такое поведение согласуется с оставшейся наградой за близость захвата к кубу. [Видео двух политик при одинаковых стартах](results/baseline-vs-zero.mp4) · [Протокол пятого опыта](logs/box_target_zero/inference.json)

## Среда и базовая конфигурация

За основу взят учебный проект Яндекс Практикума, коммит `70ea0fe0e039846126bd0f87f38738b710a0d515`. Обучение и оценка проходили в Ubuntu 22.04.5 (WSL 2) на GeForce RTX 5070 с 12 ГиБ видеопамяти, Ryzen 9 9950X и 32 ГБ ОЗУ. Версия PyTorch — 2.8.0 с CUDA 12.8. [Учебный проект](https://git.sourcecraft.dev/practicum/ap-physicalai-1) · [Версии зависимостей](environment/requirements-wsl.txt)

| Параметр | Значение в baseline | Где задаётся | На что влияет |
|---|---:|---|---|
| `num_envs` | 4096 | Аргумент `--num_envs` в `train.py`. По умолчанию `default_num_envs` выбирает 4096 на CUDA и 64 на CPU/MPS. [device_utils.py](device_utils.py) | Число параллельных сред. По 40 шагов на среду дают 163 840 переходов за итерацию. |
| `learning_rate` | 0,001 | `train.py` вызывает `build_runner_cfg`, который читает `algorithm.learning_rate` из `manipulation_params.rsl_rl_config("PandaPickCube")`. [config.py](config.py) | Начальный шаг оптимизатора PPO. С настройкой `adaptive` шаг меняется в ходе обучения. |
| `max_iters` | 1001 | Аргумент `--max_iters` в `train.py` задаёт число итераций для `runner.learn`. [train.py](train.py#L203-L206) | Сколько раз PPO собирает данные и обновляет политику. Нумерация начинается с нуля. |
| `gripper_box` | 4,0 | `train.py` получает веса через `registry.get_default_config` и передаёт их в `registry.load`. Поле — `reward_config.scales.gripper_box`. [train.py](train.py#L129-L132) | Вес награды за близость захвата к кубу. |

RSL-RL усредняет суммарную награду последних 100 завершённых тренировочных эпизодов. Длительность обучения измерялась монотонным таймером вокруг `runner.learn`, включая компиляцию. В текстовых логах встречаются отрицательные времена отдельных итераций из-за сдвига системных часов WSL. Во время оценки для всех политик использованы исходные веса среды, максимум 150 шагов и наблюдения без добавочного шума. [Конфигурация PPO](logs/baseline/config.json) · [Код оценки](inference.py)

## Как повторить

На машине с GPU NVIDIA выполните команды в терминале Ubuntu под WSL 2.

```bash
git clone https://github.com/VermennikovMV/physical-ai-practice-2.git
cd physical-ai-practice-2
bash scripts/setup_wsl_gpu.sh
source "$HOME/.local/share/physical-ai-practice-2/venv/bin/activate"
export MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="$HOME/.cache/panda-pick-cube/jax"
```

### Проверка опубликованных результатов

Первая команда сверяет пять чекпоинтов и 50 эпизодов и пересчитывает таблицу и график по сохранённым данным. Вторая заново оценивает baseline и выводит результат каждого эпизода на экран. Для сохранения нового протокола можно добавить `--json baseline-repeat.json`.

```bash
python3 scripts/report.py
python3 inference.py --checkpoint logs/baseline/model_1000.pt --episodes 10 --headless
```

### Обучение с нуля

Скрипт пропускает готовые опыты, поэтому в отдельной рабочей копии переместите пять опубликованных запусков в `logs/published`. Сначала короткая проверка (`--smoke`) пройдёт четыре итерации на 16 средах и один эпизод оценки. Затем `run_suite.py` обучит все пять политик, сохранит вывод и оценит финальные чекпоинты.

```bash
git worktree add --detach ../panda-repeat HEAD
cd ../panda-repeat
mkdir logs/published
mv -- logs/{baseline,max_iters_500,box_target_strong,qpos_strong,box_target_zero} logs/published/
python3 scripts/run_suite.py --smoke
python3 scripts/run_suite.py
python3 scripts/report.py
```

### Прерванная попытка baseline

При выключении компьютера первая попытка остановилась на итерации 169 с наградой 575,64. Для таблицы baseline обучен заново за один непрерывный запуск. Архив сохранил веса итерации 150. Следующая команда продолжит эту попытку с итерации 151 в каталоге `logs/baseline_recovery`. [Лог, конфигурация и чекпоинт прерванной попытки](logs/attempts/20261207-poweroff/baseline)

```bash
python3 train.py --exp_name baseline_recovery --max_iters 1001 \
  --resume logs/attempts/20261207-poweroff/baseline/model_150.pt
```
