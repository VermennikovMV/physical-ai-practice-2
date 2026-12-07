# PandaPickCube · Практика № 2 по Physical AI

Franka Panda учится переносить куб к случайной цели. Сравниваем заводскую конфигурацию PPO с четырьмя одиночными изменениями. Критерий доставки одинаков для всех политик — в конце эпизода куб должен оказаться строго ближе 5 см к цели.

Основа — [учебный проект Яндекс Практикума](https://git.sourcecraft.dev/practicum/ap-physicalai-1), коммит `70ea0fe0e039846126bd0f87f38738b710a0d515`. Среда и базовый PPO взяты из него. Выбор эксперимента сосредоточен в [train.py](train.py). Оценка использует [inference.py](inference.py). До обучения сохранена [гипотеза для пятого опыта](HYPOTHESIS.md), коммит `320f4d1`.

## Условия эксперимента

| Параметр | Откуда берётся при запуске | Базовое значение | Что меняет |
|---|---|---:|---|
| `num_envs` | `train.py --num_envs` → `device_utils.default_num_envs` → `RSLRLBraxWrapper(num_actors=…)` | 4096 на CUDA, 64 на CPU/MPS | Сколько независимых траекторий собирается параллельно. При 40 шагах на среду определяет размер выборки одного обновления. |
| `learning_rate` | `train.py` → `config.build_runner_cfg` → `manipulation_params.rsl_rl_config("PandaPickCube").algorithm.learning_rate` | 0,001 | Начальный шаг оптимизатора. В ходе обучения PPO корректирует его по расхождению политик при `schedule="adaptive"`. |
| `max_iters` | `train.py --max_iters` → `runner.learn` | 1001 | Число итераций сбора данных и обновления PPO. Нумерация с нуля, поэтому последняя базовая итерация — 1000. |
| `gripper_box` | `train.py` → `registry.get_default_config("PandaPickCube").reward_config.scales.gripper_box` → `registry.load` | 4,0 | Вес поощрения за близость захвата к кубу. Он одинаков во всех пяти опытах. |

У всех политик одинаковая начальная инициализация при seed 1. Длина эпизода — до 150 управляющих шагов. Базовые веса `box_target=8.0` и `robot_target_qpos=0.3`. Оценка использует seed 42–51, случайное начальное положение куба из среды и нулевой добавочный шум наблюдений. Подъём куба выше 0,2 м в любой момент даёт флаг «захват». Для SR учитывается только флаг «успех» в конце эпизода.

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

Первая команда проверяет создание среды, четыре итерации PPO, запись чекпоинта и один эпизод оценки. Вторая последовательно обучает пять свежих политик и оценивает каждую. Чтобы повторить отдельный опыт, например с усиленным весом доставки, используйте `python3 scripts/run_suite.py --only box_target_strong`. Для нового независимого повторения используйте отдельный рабочий каталог без прежних логов.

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

## Результаты

<!-- results:start -->
Полные измерения ещё не получены.
<!-- results:end -->

Абсолютная тренировочная награда после изменения весов относится к другой целевой функции. Сравнивать доставку между опытами позволяет общий SR. При десяти эпизодах одна дополнительная доставка меняет SR на 10 процентных пунктов.
