# LSTM transfer: CAMELS → UBA-KZ, зависимость от числа бассейнов N

Прогноз стока на 7 суток вперёд моделью LSTM. Модель предобучается на N бассейнах Caravan CAMELS
(регионы camels, camelsgb, camelsaus, camelsbr, camelscl) и дообучается на одном бассейне UBA-KZ (собственные данные).

Исследовательский вопрос: как зависят от N = 100 / 300 / 500 / 1000 (и больше)
* качество на тестовых годах pretraining-бассейнов;
* качество на тестовом периоде UBA после fine-tuning (и без него, zero-shot).

Эталон — Colab-ноутбуки в `notebooks/reference/`. С ними совпадают:
* модель `LSTMStreamflow` (имена параметров, загрузка `strict=True`);
* loss NSE\*;
* сплиты, исключённые годы;
* признаки, статики, скейлеры;
* метрики, гиперпараметры и формат артефактов.

Все эталонные значения собраны в
[constants.py](src/lstm_transfer_cluster_test/constants.py). Код без изменений работает локально (WSL, RTX 4050)
и на GPU-кластере через JupyterHub.

## Содержание
1. [Структура](#структура)
2. [Установка](#установка)
3. [Данные и подготовка](#данные-и-подготовка)
4. [Локальное использование](#локальное-использование)
5. [JupyterHub на кластере](#jupyterhub-на-кластере)
6. [Телеметрия](#телеметрия)
7. [Тесты и smoke-проверка](#тесты-и-smoke-проверка)
8. [Отличия от эталона](#отличия-от-эталона)

## Структура

> **Самый простой путь на сервер:** [standalone/lstm_transfer_all_in_one.ipynb](standalone/lstm_transfer_all_in_one.ipynb)
> весь код в одном ноутбуке. Загрузите его и `cluster_data.tar` в JupyterLab и выполните «Run All»
> (см. [standalone/README.md](standalone/README.md)). На кластере DGX Spark ноутбук по умолчанию учит каждое N
> на отдельном GPU-воркере через Ray (`EXECUTION = "ray"`, модуль `ray_runner.py`); на обычном сервере с GPU —
> `EXECUTION = "local"`.


```
config/settings.example.yaml   шаблон настроек (копия settings.yaml — не в git)
src/lstm_transfer_cluster_test/ общий пакет: settings, constants, prepare, data, uba, dataset, scaling,
                               model, losses, metrics, training, runs, pipelines, compare, plotting, resources,
                               ray_runner (обучение на Ray-кластере DGX Spark)
src/lab_telemetry/             телеметрия обучения для всей лаборатории (только stdlib, от проекта не зависит)
notebooks/01_prepare_data      подготовка данных (один раз)
notebooks/02_pretrain          pretraining на N бассейнах
notebooks/03_finetune          fine-tuning на UBA-KZ
notebooks/04_compare           сравнение по N (и seed)
notebooks/reference/           эталонные Colab-ноутбуки (не менять)
scripts/                       CLI: prepare.py, pretrain.py, finetune.py; pack_for_cluster.sh, fetch_data_release.sh,
                               sync_to_cluster.sh;
                               smoke_all.sh;
                               slurm_pretrain.sbatch (пример)
monitoring/                    Prometheus + Pushgateway + Grafana (docker-compose) и дашборд
tests/                         pytest (синтетические данные — только в tests/fixtures)
```

Ноутбуки «тонкие»: в них параметры, вызовы функций пакета, вывод и графики. CLI вызывает те же функции,
поэтому ноутбук и скрипт дают одинаковые результаты.

## Установка

Нужны [uv](https://docs.astral.sh/uv/), Python 3.12 и драйвер NVIDIA с поддержкой CUDA 12.8 (версия ≥ 570).
Колёса torch собраны под cu128, это подходит и для RTX 40xx (sm_89), и для RTX 50xx (sm_120).

```bash
uv sync                                    # .venv с torch 2.11+cu128 и всем остальным (первый раз ~10 мин)
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
uv run python -m ipykernel install --user --name lstm-transfer --display-name "Python (lstm-transfer)"
cp config/settings.example.yaml config/settings.yaml   # и поправить пути
```

### Настройки
Все пути и режимы задаются в `config/settings.yaml`. Каждый параметр можно переопределить переменной окружения,
её имя указано в шаблоне:
* `DATA_ROOT`, `RUNS_ROOT`, `UBA_DIR`;
* `LSTM_DEVICE`, `LSTM_NUM_WORKERS`, `LSTM_AMP`;
* `LAB_TELEMETRY_*`.

Файл читает сам Python, поэтому ядро JupyterHub не зависит от `~/.bashrc`. Другой файл настроек подключается так:
`LSTM_SETTINGS=/path/settings.yaml`.

| ключ | по умолчанию | что это |
|---|---|---|
| `paths.data_root` | `~/data` | корень данных |
| `paths.caravan_dir` | `{data_root}/Caravan-Jan25-csv` | сырые CSV Caravan (нужны только для prepare) |
| `paths.prepared_root` | `{data_root}/prepared` | Parquet + JSON после prepare |
| `paths.uba_dir` | `{data_root}/input_data_uba` | `dynamic_forcings.csv` + `attributes.csv` |
| `paths.runs_root` | `runs` | папки запусков |
| `uba.column_map` | `{}` | переименование столбцов UBA, если они отличаются от эталонных (сейчас совпадают) |
| `compute.device` | `auto` | `auto` / `cuda` / `cpu` |
| `compute.num_workers` | `auto` | процессы DataLoader; `auto` учитывает лимит CPU (cgroup) и размер `/dev/shm` |
| `compute.amp` | `none` | `none` (как в Colab) или `bf16` |
| `telemetry.*` | `backends: [file]` | см. [Телеметрия](#телеметрия) |

## Данные и подготовка

### Pretraining: Caravan
`prepare` один раз читает сырые CSV и записывает компактный набор. Дальше всё работает только с ним:

```bash
uv run python scripts/prepare.py          # или notebooks/01_prepare_data.ipynb
```

* **Фильтр покрытия** — правила эталона: покрытие стока ≥ 0.5 в каждом сплите и минимум 400/50/150 валидных окон
  в train/val/test. Окно фильтра — 180+7 дней, именно так в Colab строился список бассейнов. С этим окном выборка
  N=300 / seed 42 совпадает с логом Colab: 2 298 098 / 219 264 / 842 103 строк и 2 149 107 / 202 590 окон.
  Обучение при этом использует `SEQ_LEN=30`. CSV читаются параллельно (`usecols`), результаты фильтра кэшируются.
* **`dynamic.parquet`** — все прошедшие бассейны: date, basin_id, 5 признаков, streamflow (мм/сут), float32, zstd.
  Хранятся только даты внутри сплитов региона.
* **`static.parquet`** — 8 статиков.
* **`coverage_filter.csv`** — все кандидаты с причинами отказа. **`prepare_meta.json`** — хэш конфигурации, время,
  память, размеры.
* **`samples/basins_n{N}_seed{S}.json`** — вложенные выборки 100 ⊂ 300 ⊂ 500 ⊂ 1000. Правило как в эталоне:
  перемешать отсортированный пул кандидатов `random.Random(seed)` и взять первые N прошедших фильтр.
  Выборка для любого другого N (например, 1500) строится автоматически при первом обращении,
  без чтения сырых CSV.

Повторный запуск с той же конфигурацией пропускает работу; пересборка — `--force`. Результат лежит в
`$DATA_ROOT/prepared/caravan5_filterseq180_h7/`.

Замер на 12 CPU:

| показатель | значение |
|---|---|
| кандидатов | 2939 |
| прошли фильтр | 2570 |
| строк в Parquet | 28,3 млн |
| `dynamic.parquet` | 210 МБ |
| время | 28 с |
| пик RAM | 1,7 ГБ |

### Fine-tuning: UBA-KZ
Используются **только** собственные файлы `$DATA_ROOT/input_data_uba/{dynamic_forcings.csv,attributes.csv}`.
Регион `ubakz` из Caravan не используется. Перед обучением выполняется проверка (`uba_validation.json` в папке запуска).

**Ошибки** — обучение не запускается:
* нет столбцов;
* в attributes не одна строка;
* пустые статики;
* дубликаты или нераспознанные даты;
* пустой сплит или нет окон.

**Предупреждения** — данные не меняются:
* пропуски дат по годам;
* диапазоны признаков и стока UBA рядом с диапазонами pretraining-бассейнов (`data_ranges.json` из pretrain-run);
* статики вне диапазона pretraining;
* согласованность `p_mean` с осадками в dynamic;
* коэффициент стока.

### Перенос на кластер
Нужны только подготовленный набор и CSV UBA (≈ 215 МБ); сырые CSV Caravan не нужны.

**Из GitHub-релиза** — основной вариант. Данные лежат в релизе
[`data-v1`](https://github.com/Almas-Alz/lstm-transfer-cluster-test/releases/tag/data-v1) (`cluster_data.tar`,
212 МБ). Репозиторий приватный, поэтому нужен токен: github.com → Settings → Developer settings → Fine-grained tokens,
только этот репозиторий, Contents: Read-only. В терминале JupyterHub:
```bash
export GITHUB_TOKEN=<токен>
bash scripts/fetch_data_release.sh            # скачивает, проверяет SHA256, распаковывает в ~/data (или DATA_ROOT)
```
Если данные изменятся: `bash scripts/pack_for_cluster.sh` и новый релиз (`data-v2`),
на кластере — `bash scripts/fetch_data_release.sh data-v2`.

**Загрузка вручную через JupyterHub**:
```bash
bash scripts/pack_for_cluster.sh          # локально: ./cluster_data.tar (+ контрольные суммы)
```
1. В JupyterLab откройте браузер файлов, нажмите **Upload** (стрелка вверх) и выберите `cluster_data.tar`.
   Файл попадёт в домашний каталог.
2. В терминале JupyterHub выполните:
   ```bash
   mkdir -p ~/data && tar -xf ~/cluster_data.tar -C ~/data && (cd ~/data && sha256sum -c SHA256SUMS) && rm ~/cluster_data.tar
   ```
3. В `config/settings.yaml` на кластере укажите `paths.data_root: ~/data`.

**Если есть SSH-доступ**: `bash scripts/sync_to_cluster.sh user@cluster:/path/to/data` (rsync с докачкой, `--dry-run`).

## Локальное использование

```bash
uv run python scripts/pretrain.py --smoke          # N=10, 2 эпохи по 20 батчей, batch 64 (~20 с)
uv run python scripts/finetune.py --smoke          # 2 эпохи на настоящих данных UBA от последнего smoke-pretrain
bash scripts/smoke_all.sh                          # вся цепочка + ноутбуки + pytest (~1,5 мин)
```

В локальных ноутбуках из `notebooks/` по умолчанию `SMOKE_TEST = True`. В `standalone/lstm_transfer_all_in_one.ipynb` команда «Run All» запускает полное обучение на DGX.
Полные запуски выполняются на кластере.

### Pretraining (02_pretrain / `scripts/pretrain.py`)
Параметры:

| параметр | значения |
|---|---|
| `SMOKE_TEST` / `--smoke` | — |
| `N_BASINS` / `--n` | число бассейнов |
| `SEED` | 42 |
| `SAMPLE_SEED` | 42 |
| `RESUME` | `False` / `True` / `"auto"` / путь |
| `EPOCHS`, `BATCH`, `MAX_STEPS_PER_EPOCH`, `AMP`, `NUM_WORKERS` | необязательные переопределения |

Папка запуска: `runs/pretrain/camels_multiregion_streamflow_horizon7/stl_v1/n{N}/seed{SEED}/seq30_hid64_<время>/`.

* Артефакты эталона: `model_state.pt`, `scalers.pkl`, `config.json`, `feature_static_config.json`, `basin_std.json`,
  `basin_payload.json`, `results_pretrain_basins_testyears.json`.
* Дополнительные файлы:
  * `data_ranges.json`;
  * `test_metrics_per_basin.csv`;
  * `summary.json` — NSE/KGE/logNSE/FHV/FLV по лидам: среднее и медиана по бассейнам;
  * `history.csv` / `history.json`;
  * `train.log`;
  * `telemetry.jsonl`;
  * `resources.json`;
  * `status.json`.

**Checkpoint и RESUME.** После каждой эпохи атомарно пишется `checkpoint_last.pt`. В нём модель, оптимизатор,
эпоха, лучший val и его веса, счётчик early stopping, история и состояния RNG.

Если сессия JupyterHub оборвалась, поставьте `RESUME = True` и выполните «Run All». Будет продолжен последний
незавершённый запуск с теми же N/seed. Можно указать и путь к папке запуска. `RESUME = "auto"` продолжает
незавершённый запуск или начинает новый, если продолжать нечего — это удобно для пакетных задач.

Продолжение побитово совпадает с непрерывным обучением, проверено `kill -9` на GPU и CPU. Если параметры, влияющие
на результат (N, seed, batch, lr…), отличаются от сохранённых, продолжение будет отклонено.

### Fine-tuning (03_finetune / `scripts/finetune.py`)
`PRETRAINED_RUN = "latest"` берёт последний завершённый pretrain-run для заданного N/seed. Можно указать путь.
`scripts/finetune.py --all` дообучает все завершённые pretrain-run, у которых ещё нет FT.

Порядок:
1. Веса загружаются со `strict=True`.
2. Скейлеры берутся **из pretrain-run** и на UBA не переобучаются.
3. Признаки и статики берутся из `feature_static_config.json`.
4. Используются `UBA_SPLIT`, `EXCLUDE_YEARS` и гиперпараметры эталона.

Результаты:
* артефакты эталона и `ft_history.json`;
* `results_uba_test.json` — метрики по лидам после FT и zero-shot;
* `predictions_test.csv`.

### Сравнение (04_compare)
Ноутбук собирает завершённые запуски в таблицу «N × seed» с метриками pretrain-test (по лидам и регионам)
и UBA-test (FT и zero-shot) и строит графики метрик от N. Таблица сохраняется в `runs/compare/comparison.csv`.

### Ресурсы (замер на RTX 4050 Laptop, 6 ГБ)

| N | train-окон | сборка датасетов | RAM (PSS, с 4 workers) | VRAM | скорость fp32 | эпоха |
|---|---|---|---|---|---|---|
| 1000 | 7,06 млн | 15 с | ≈ 2,5–2,9 ГБ | ≈ 160–240 МБ | ≈ 32 тыс. окон/с | ≈ 3,7 мин |

На этой карте bf16 медленнее fp32 (≈ 27 тыс./с) из-за маленькой модели, поэтому по умолчанию `amp: none`.

## JupyterHub на кластере

> **Кластер DGX Spark (Ray)**: GPU там у Ray-воркеров, не у ноутбука. Используйте
> [standalone/lstm_transfer_all_in_one.ipynb](standalone/lstm_transfer_all_in_one.ipynb) с `EXECUTION = "ray"`
> (инструкция — [standalone/README.md](standalone/README.md)). Шаги ниже — для JupyterHub, где GPU есть у самого ядра.

1. **Окружение** — один раз, в терминале JupyterHub:
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh      # uv в ~/.local/bin, если его нет
   git clone https://github.com/Almas-Alz/lstm-transfer-cluster-test.git lstm-transfer && cd lstm-transfer
   # приватный репозиторий: нужен personal access token; без доступа к GitHub —
   # `git archive -o code.zip HEAD` локально, Upload, `unzip code.zip -d lstm-transfer`
   uv sync
   uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   uv run python -m ipykernel install --user --name lstm-transfer --display-name "Python (lstm-transfer)"
   ```
   После этого в JupyterLab появится ядро **Python (lstm-transfer)**; в ноутбуках выбирайте его.
2. **Данные**: `GITHUB_TOKEN=<токен> bash scripts/fetch_data_release.sh` — скачивает релиз `data-v1` в `~/data`
   (см. [Перенос на кластер](#перенос-на-кластер)).
3. **Настройки**: `cp config/settings.example.yaml config/settings.yaml`. Поменять:
   * `paths.data_root` — каталог данных на кластере;
   * `paths.runs_root` — лучше на постоянном диске, не в /tmp;
   * при наличии Pushgateway: `telemetry.backends: [file, prometheus_pushgateway]` и `telemetry.pushgateway.url`.
4. **Полный запуск**: в `02_pretrain` задать `SMOKE_TEST = False` и `N_BASINS = 100 / 300 / 500 / 1000`, затем «Run All».
   После него в `03_finetune` задать `SMOKE_TEST = False` и тот же `N_BASINS`. Таблицу собирает `04_compare`.
5. **Обрыв сессии**: открыть ноутбук, задать `RESUME = True`, «Run All». Обучение продолжится с последней эпохи;
   на дашборде это будет тот же запуск (тот же `run_id`).
6. **num_workers**: `auto` = min(4, доступные CPU − 1) с учётом лимита cgroup. Если `/dev/shm` в контейнере
   JupyterHub маленький (по умолчанию в Docker 64 МБ), число процессов уменьшается вплоть до 0, и выдаётся
   предупреждение. Значение можно задать явно: `LSTM_NUM_WORKERS=2`.
7. **Без браузера**: на кластере со SLURM пример задачи — `scripts/slurm_pretrain.sbatch` (`--resume auto`).
   Иначе в терминале JupyterHub: `nohup uv run python scripts/pretrain.py --n 1000 --resume auto > pre1000.log 2>&1 &`.
   Обучение переживёт закрытие вкладки, но не остановку сервера пользователя.

## Телеметрия

`lab_telemetry` — небольшой пакет для общей Grafana лаборатории: какие обучения идут сейчас, кто их запустил,
на каком GPU, сколько осталось, как идут loss и метрика. Пакет зависит только от stdlib и от этого проекта
не зависит, поэтому его можно скопировать в любой проект.

### В этом проекте
Телеметрия уже подключена к pretraining и fine-tuning (`domain=hydrology`, `model_name=LSTMStreamflow`,
`stage=pretrain|finetune`, `n_basins`) — и в ноутбуках, и в CLI. Бэкенды задаются в `settings.yaml` → `telemetry.backends`
или в `LAB_TELEMETRY_BACKENDS`. Для одного запуска CLI можно указать `--telemetry none`.

* `file` — по умолчанию: `telemetry.jsonl` в папке запуска (`pandas.read_json(path, lines=True)`).
* `prometheus_pushgateway` — отправка в Pushgateway.
* `mlflow` — заготовка: нужен `pip install mlflow`.
* `none` — выключено.

Бэкенды можно комбинировать. Если сервер недоступен, обучение продолжается: в лог пишется предупреждение
(не чаще раза в 5 минут), отправка повторяется с увеличивающейся паузой.

### Что нужно от администраторов кластера
1. **Prometheus Pushgateway**, доступный с GPU-узлов и из контейнеров JupyterHub (порт 9091). При необходимости
   включить basic auth — клиент его поддерживает (`LAB_TELEMETRY_PUSHGATEWAY_USER` / `_PASSWORD`).
2. **Prometheus**, который опрашивает Pushgateway с `honor_labels: true`. Пример — `monitoring/prometheus.yml`.
3. **Grafana** с источником Prometheus (uid `prometheus`) и дашбордом `monitoring/grafana/dashboards/lab_training.json`
   (provisioning — `monitoring/grafana/provisioning/`).
4. **Очистка Pushgateway** (сам он ничего не забывает): по cron или как сервис
   ```bash
   python -m lab_telemetry.cleanup --gateway http://pushgateway:9091 --finished-ttl 6h --stale-ttl 24h --loop 300
   ```
   Команда удаляет завершённые и упавшие запуски через 6 ч после окончания. Запуски со статусом «running», которые
   не присылали heartbeat 24 ч (убитый процесс, упавший узел), считаются потерянными и тоже удаляются.
5. **Рекомендуется**:
   * [NVIDIA DCGM exporter](https://github.com/NVIDIA/dcgm-exporter) на GPU-узлах — загрузка, память, температура
     и мощность каждого GPU независимо от того, шлёт ли код телеметрию;
   * метрики JupyterHub (`/hub/metrics`) — активные пользователи и серверы.

   Задания для обоих есть в `monitoring/prometheus.yml` (закомментированы).

Пример всего стека — `monitoring/docker-compose.yml`:
* Pushgateway :9091;
* Prometheus :9090;
* Grafana :3000 (admin/admin) с готовым дашбордом;
* сервис cleanup.

```bash
cd monitoring && docker compose up -d
uv run python -m lab_telemetry.demo --gateway http://localhost:9091     # эмулятор запусков разных групп
LAB_TELEMETRY_BACKENDS=file,prometheus_pushgateway uv run python scripts/pretrain.py --smoke
```

> На машине разработки (WSL без Docker) демо-стек не запускался. Проверено:
> * file-бэкенд вживую (smoke pretrain/FT, kill -9 + resume);
> * формат и адресация Pushgateway, basic auth и cleanup — на mock-сервере в `tests/test_telemetry.py`;
> * в дашборде используются только метрики, которые пакет действительно экспортирует.
>
> Запросы PromQL на настоящем Prometheus не выполнялись: их нужно один раз проверить при развёртывании.

**Дашборд «Lab training runs»** содержит:
* число активных, зависших и упавших за 24 ч запусков;
* активные запуски по областям;
* таблицу активных запусков: пользователь, область, проект, модель, стадия, эпоха / всего, прогресс, ETA, метрика,
  val loss, возраст heartbeat, память GPU, GPU, хост, время работы, run_id;
* графики train/val loss, основной метрики (её имя — в легенде), прогресса, samples/s и памяти GPU по run_id;
* таблицы зависших и недавно завершённых запусков.

Фильтры: область, пользователь, проект.

### Для других групп: подключение за 5 строк
Скопируйте папку `src/lab_telemetry/` в свой проект (или добавьте её в `PYTHONPATH`); зависимостей нет.

```python
from lab_telemetry import TrainingReporter

with TrainingReporter(project="kk-ner", domain="nlp", model_name="bert-base-kk",
                      total_epochs=EPOCHS, primary_metric="f1",
                      backends=["prometheus_pushgateway"],
                      config={"pushgateway": {"url": "http://pushgateway.lab:9091"}}) as rep:
    step = 0
    for epoch in range(EPOCHS):
        model.train()
        for i, (x, y) in enumerate(train_loader):
            loss = criterion(model(x.cuda()), y.cuda())
            optimizer.zero_grad(); loss.backward(); optimizer.step(); step += 1
            if step % 50 == 0:      # report() дешёвый: только обновляет снимок в памяти
                rep.report(epoch=epoch + i / len(train_loader), global_step=step, train_loss=loss.item())
        val_loss, f1 = evaluate(model, val_loader)
        rep.report(epoch=epoch + 1, val_loss=val_loss, metric=f1)
# выход из with -> "finished"; исключение, Ctrl-C или остановка ячейки -> "failed"
```

* **Без `with`**: `rep = TrainingReporter(...).start()`, затем в конце `rep.finish("finished")` или `rep.finish("failed")`.
  Если процесс завершился, а `finish()` не вызван, статус станет `failed` (atexit).
* **Отправка**: фоновый поток шлёт последний снимок не чаще `min_interval_sec` (10 с); раз в 60 с идёт keepalive.
* **ETA и samples/s** считаются сами, если их не передать.
* **Память GPU** берётся из torch, если он загружен; TensorFlow и JAX тоже работают, просто без этой метрики.
* **Метки**:
  * `user` — `$JUPYTERHUB_USER`, иначе логин;
  * `host`, `gpu_name`, `project`, `domain`, `model_name`, `run_id`, `slurm_job_id` (`$SLURM_JOB_ID`);
  * любые `extra_labels={...}`.
* **`run_id`**: передайте его явно, если обучение продолжается после перезапуска, — тогда на дашборде это будет один запуск.
* **Настройка через окружение** вместо кода: `LAB_TELEMETRY_BACKENDS=prometheus_pushgateway`,
  `LAB_TELEMETRY_PUSHGATEWAY_URL=http://pushgateway.lab:9091`.
* **Метрики** (`lab_training_*`, gauge):
  * `info` — с метками `status` и `primary_metric_name`;
  * `status_code` — 0 running, 1 finished, 2 failed;
  * `epoch`, `total_epochs`, `global_step`, `total_steps`, `progress_ratio`, `train_loss`, `val_loss`;
  * `primary_metric{metric_name}`, `samples_per_second`, `eta_seconds`;
  * `gpu_memory_used_bytes`, `gpu_memory_total_bytes`;
  * `start_time_seconds`, `heartbeat_timestamp_seconds`, `end_time_seconds`;
  * дополнительные именованные значения из `report(**extra)`.

  Статус — метка только у `info`. Иначе кривая loss распадалась бы на две серии в момент смены статуса.

## Тесты и smoke-проверка

```bash
uv run pytest -q                 # 50 тестов, ~25 с, на синтетических данных из tests/fixtures (CPU)
uv run pytest -q -m data         # проверки на реальных данных: числа N=300 и UBA из логов Colab (пропускаются без данных)
bash scripts/smoke_all.sh        # prepare -> pretrain smoke -> kill -9 + resume -> finetune smoke -> ноутбуки 01-04 -> телеметрия -> pytest
```

**Что проверяют тесты:**
* окна Dataset против дословной копии эталонного класса (NaN, пропущенные даты, дубликаты);
* NSE\*-loss, скейлеры и `basin_std` против эталона;
* модель (имена параметров, `input_size=13`, одинаковый выход);
* фильтр покрытия против `basin_passes_coverage`;
* вложенность и правило выборок; Parquet = CSV;
* resume (обрыв во 2-й эпохе + продолжение = непрерывный запуск, побитово), `RESUME="auto"`;
* `strict=True` отклоняет чужие веса;
* FT использует скейлеры pretrain: любой `fit` во время FT роняет тест;
* проверка UBA (нет столбца, 2 строки attributes, NaN в статике, дубли дат, `column_map`);
* телеметрия без сервера; исключение → `failed`; формат Pushgateway; cleanup;
* метрики дашборда ⊆ метрик пакета; отсутствие путей Colab;
* `ray_runner` без кластера: распаковка архива с проверкой сумм, бэкап run dirs туда и обратно, выбор CPU на N,
  `NTrainer.run` на синтетике (pretrain + FT), восстановление из бэкапа без повторного обучения.

## Отличия от эталона

Отличия осознанные, численно пренебрежимые; модель, loss, сплиты, признаки, пороги, метрики и форматы артефактов
не менялись:
* динамика хранится в Parquet как float32 (эталон читал CSV в float64), разница ~1e-7;
* скейлеры обучаются порциями (`partial_fit`) и с весами по числу train-строк для статиков. Это эквивалентно
  построчному `fit` эталона на объединённой таблице (проверено тестом);
* loss векторизован; значение равно эталонному;
* порядок перемешивания батчей задаёт собственный sampler с seed (seed, epoch), а dropout переинициализируется
  от (seed, epoch) в начале эпохи. Это нужно для побитово точного resume на GPU. Поэтому конкретные числа
  обучения отличаются от Colab на уровне случайности, но не систематически;
* тест pretraining оценивается одним проходом по всем бассейнам (те же окна и метрики, что поштучно в эталоне);
  в fine-tuning добавлены оценка на UBA-test и zero-shot.
