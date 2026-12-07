# PandaPickCube · Практика № 2 по Physical AI

Манипулятор Franka Panda учится переносить куб к случайной цели. Каждую из пяти независимо обученных политик PPO проверили на одном и том же наборе из десяти стартовых положений куба и цели. Доставка засчитывается, если в конце эпизода расстояние от центра куба до цели строго меньше 5 см.

## Результаты

В таблице приведён `Train/mean_reward` последней итерации. Имя опыта открывает каталог логов, значение награды — вывод обучения, а SR — протокол десяти эпизодов. Изменения рассчитаны относительно baseline до округления.

<!-- results:start -->

| Эксперимент | Точная правка в коде | Команда | Финальный mean_reward | SR, k/10 | Δ mean_reward | Δ SR, п. п. | Время, мин:с | Поведение на инференсе |
|---|---|---|---:|---:|---:|---:|---:|---|
| [baseline](logs/baseline) · [веса](logs/baseline/model_1000.pt) | Заводская конфигурация | `python3 train.py --exp_name baseline` | [1403,51](logs/baseline/train.stdout.txt) | [10/10](logs/baseline/inference.json) | 0 | 0 | 27:14 | Подвод 10/10, подъём 10/10 |
| [max_iters_500](logs/max_iters_500) · [веса](logs/max_iters_500/model_499.pt) | `max_iters = 500` | `python3 train.py --max_iters 500 --exp_name max_iters_500` | [1303,16](logs/max_iters_500/train.stdout.txt) | [8/10](logs/max_iters_500/inference.json) | -100,36 | -20 | 15:32 | Подвод 10/10, подъём 10/10 |
| [box_target_strong](logs/box_target_strong) · [веса](logs/box_target_strong/model_1000.pt) | `env_cfg.reward_config.scales.box_target = 40.0` | `python3 train.py --exp_name box_target_strong` | [3832,13](logs/box_target_strong/train.stdout.txt) | [9/10](logs/box_target_strong/inference.json) | +2428,62 | -10 | 30:23 | Подвод 9/10, подъём 10/10 |
| [qpos_strong](logs/qpos_strong) · [веса](logs/qpos_strong/model_1000.pt) | `env_cfg.reward_config.scales.robot_target_qpos = 30.0` | `python3 train.py --exp_name qpos_strong` | [4536,76](logs/qpos_strong/train.stdout.txt) | [0/10](logs/qpos_strong/inference.json) | +3133,25 | -100 | 25:44 | Подвод 0/10, подъём 0/10 |
| [box_target_zero](logs/box_target_zero) · [веса](logs/box_target_zero/model_1000.pt) | `env_cfg.reward_config.scales.box_target = 0.0` | `python3 train.py --exp_name box_target_zero` | [615,23](logs/box_target_zero/train.stdout.txt) | [0/10](logs/box_target_zero/inference.json) | -788,28 | -100 | 27:48 | Подвод 10/10, подъём 0/10 |

<!-- results:end -->

«Подвод» означает, что захват приблизился к центру куба ближе чем на 1,2 см. «Подъём» означает, что центр куба хотя бы раз оказался выше 20 см. Это два отдельных признака.

![Кривые тренировочной награды для пяти запусков](results/reward_curves.png)

### Что изменилось в четырёх заданных опытах

У baseline и короткого запуска совпали все 497 значений награды на общих итерациях 3–499. Сокращение обучения до 500 итераций сэкономило почти 12 минут, но в двух из десяти эпизодов политика подняла куб и остановилась в 10,9 и 8,2 см от цели. При пятикратном увеличении веса `box_target` награда особенно быстро росла после 800-й итерации, а в единственном неудачном эпизоде куб оказался в 6,95 см от цели. Сильнее всего на доставку повлиял вес `robot_target_qpos=30` — за счёт поощрения исходной позы награда превысила 4500 уже к 200-й итерации, хотя при оценке куб во всех эпизодах остался на высоте 3 см. После смены весов абсолютные награды относятся к разным целевым функциям. SR остаётся сопоставимым, но разница между 9/10 и 10/10 здесь — один эпизод при одном seed обучения.

### Пятый опыт · Без награды за доставку

До запуска ожидали снижения финальной награды и SR при `box_target=0`. Награда действительно снизилась с 1403,51 до 615,23. Прогноз по SR тоже подтвердился — число доставок упало с 10/10 до 0/10. Захват подошёл к кубу во всех десяти эпизодах, но даже на пике подъёма центр куба находился всего на высоте 3,6–4,6 см. На видео при seed 42 и 43 видно, как рука сдвигает куб у поверхности, тогда как baseline поднимает его к красной цели. Приближение захвата по-прежнему поощрялось с весом 4, а вознаграждение за перенос исчезло. [Предварительная гипотеза, коммит `320f4d1`](HYPOTHESIS.md) · [Видеосравнение](results/baseline-vs-zero.mp4)

## Условия эксперимента

Основа — [учебный проект Яндекс Практикума](https://git.sourcecraft.dev/practicum/ap-physicalai-1), коммит `70ea0fe0e039846126bd0f87f38738b710a0d515`. В [train.py](train.py) имя запуска выбирает один из трёх вариантов награды до создания среды. Длительность короткого опыта задаёт аргумент `--max_iters 500`. Начальный seed обучения — 1. В [inference.py](inference.py) все политики оцениваются на seed 42–51 с заводскими весами среды, без добавочного шума, до 150 шагов на эпизод.

| Параметр | Где задаётся | Базовое значение | На что влияет |
|---|---|---:|---|
| `num_envs` | `train.py --num_envs` → `device_utils.default_num_envs` → `RSLRLBraxWrapper(num_actors=…)` | 4096 на CUDA, 64 на CPU/MPS | Число одновременных траекторий. При 40 шагах на среду GPU собирает 163 840 переходов за итерацию. |
| `learning_rate` | `train.py` → `config.build_runner_cfg` → `manipulation_params.rsl_rl_config("PandaPickCube").algorithm.learning_rate` | 0,001 | Начальный шаг оптимизатора. При `schedule="adaptive"` PPO меняет его с учётом расхождения политик. |
| `max_iters` | `train.py --max_iters` → `runner.learn` | 1001 | Число итераций сбора данных и оптимизации PPO. Последняя базовая итерация имеет номер 1000. |
| `gripper_box` | `train.py` → `registry.get_default_config("PandaPickCube").reward_config.scales.gripper_box` → `registry.load` | 4,0 | Вес поощрения за близость захвата к кубу. |

RSL-RL усредняет полные награды последних 100 завершённых тренировочных эпизодов. Время в таблице измерено монотонным таймером `time.perf_counter()` вокруг `runner.learn`, включая компиляцию внутри него. В этих запусках системные часы WSL сдвигались назад, поэтому в исходном выводе RSL-RL встречаются отрицательные времена отдельных итераций.

## Как повторить

Опыты выполнены в Ubuntu 22.04.5 (WSL 2) на RTX 5070 с 12 ГиБ видеопамяти, Ryzen 9 9950X и 32 ГБ ОЗУ. Для RTX 5070 использовали PyTorch 2.8.0 с CUDA 12.8 в отдельном окружении. [Версии зависимостей](environment/requirements-wsl.txt)

```bash
git clone https://github.com/VermennikovMV/physical-ai-practice-2.git
cd physical-ai-practice-2
bash scripts/setup_wsl_gpu.sh
source "$HOME/.local/share/physical-ai-practice-2/venv/bin/activate"
export MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="$HOME/.cache/panda-pick-cube/jax"
```

**Проверить опубликованную работу.** Первая команда пересчитывает таблицу и график из сохранённых измерений. Вторая повторяет десять эпизодов для baseline и выводит результат на экран. Для отдельного JSON укажите `--json путь/к/файлу.json`.

```bash
python3 scripts/report.py
python3 inference.py --checkpoint logs/baseline/model_1000.pt --episodes 10 --headless
```

**Обучить заново.** В новой рабочей копии отложите опубликованные результаты, иначе `run_suite.py` пропустит готовые запуски. Короткая проверка занимает четыре итерации и один эпизод оценки. Затем скрипт запускает пять опытов командами из таблицы и оценивает последние чекпоинты. Текст выводов выше относится к опубликованным весам. Если жёсткое прерывание оборвёт замер времени, в этой ячейке появится «н/д (обрыв)».

```bash
git worktree add --detach ../panda-repeat HEAD
cd ../panda-repeat
mkdir logs/published
mv -- logs/{baseline,max_iters_500,box_target_strong,qpos_strong,box_target_zero} logs/published/
python3 scripts/run_suite.py --smoke
python3 scripts/run_suite.py
python3 scripts/report.py
```

**Прерванный запуск.** При выключении компьютера первая попытка baseline остановилась на итерации 169 с наградой 575,64. Последний целый чекпоинт — `model_150.pt`. В таблицу вошёл отдельный непрерывный запуск с нуля. Архивную попытку можно продолжить с итерации 151 в отдельном каталоге. [Архив с логом, конфигурацией и весами](logs/attempts/20261207-poweroff/baseline)

```bash
python3 train.py --exp_name baseline_recovery --max_iters 1001 \
  --resume logs/attempts/20261207-poweroff/baseline/model_150.pt
```
