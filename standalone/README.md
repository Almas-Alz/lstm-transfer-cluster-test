# Всё в одном ноутбуке

`lstm_transfer_all_in_one.ipynb` — весь проект в одном файле, для JupyterLab на сервере без git и uv.
Ноутбук генерируется из `src/` командой `uv run python scripts/build_standalone_notebook.py`.
Руками его не править: после изменений кода пересобрать.

Два режима, параметр `EXECUTION`:

| | `"ray"` (по умолчанию) | `"local"` |
|---|---|---|
| где считается | GPU-воркеры кластера DGX Spark (GB10), по одному GPU на каждое N, разные N параллельно | GPU самого ядра JupyterLab |
| что нужно ядру | Python 3.12 и `ray[client]==2.46.0` (ноутбук ставит сам); torch не нужен | torch с CUDA (ноутбук ставит cu128, если torch нет) |
| данные | воркеры читают `/shared/datasets/lstm_transfer`; если его нет — архив один раз уходит через Ray | архив распаковывается в `DATA_ROOT` |
| результаты | копируются в `RESULTS_ROOT` (по умолчанию `/research/spark-01/lstm_runs`) | пишутся в `RESULTS_ROOT` |

## Кластер DGX Spark (режим `ray`)

1. Загрузите в одну папку JupyterLab (**Upload**):
   * `lstm_transfer_all_in_one.ipynb`;
   * `cluster_data.tar` — локально `bash scripts/pack_for_cluster.sh` или из релиза `data-v1` на GitHub.
     Не нужен, если администратор уже опубликовал данные (см. ниже). Вместо архива можно указать `GITHUB_TOKEN`.
2. Ядро **Python 3.12**. Выполните **Run All**. По умолчанию `SMOKE_TEST = False`. Запускается полное обучение до 50 эпох предобучения и 40 эпох дообучения с ранней остановкой.
   * Если ноутбук поставил `ray[client]==2.46.0` и просит перезапустить ядро: **Kernel → Restart**, затем снова **Run All**.
3. Проверьте вывод ячейки подключения:
   * таблицу узлов Ray (CPU, GPU, память);
   * описание GPU-воркера: GPU, `cuda_test: true`, версии библиотек, свободное место в `/tmp`;
   * строку «на воркеры будет доставлено через pip»: если она не пустая, воркерам нужен интернет для pip.
4. По умолчанию N = 100, 300, 500, 1000, до четырёх GPU одновременно (`MAX_PARALLEL`). Для короткой проверки установите `SMOKE_TEST = True` перед запуском.

Что важно знать:
* **Ядро должно жить**, пока идёт обучение. Если ядро умирает, Ray останавливает воркеры этого ноутбука.
  Закрыть вкладку браузера можно: ячейка продолжает работать.
* **Ход обучения:** журнал — в `RESULTS_ROOT/ray_launch.log`. Каждые `BACKUP_EVERY_SEC` секунд (по умолчанию 180) в
  `RESULTS_ROOT` копируются `train.log`, `history.csv` и `checkpoint_last.pt` каждого N.
* **Обрыв** (умерло ядро, нажали Stop, перезапустился под): снова **Run All**.
  * Готовые N пропускаются.
  * Незавершённые продолжаются с последней сохранённой эпохи, на любом свободном GPU.
  * Потеряется не больше `BACKUP_EVERY_SEC` секунд работы.
* **GPU освобождаются**, как только N досчитано, и при остановке ячейки. В конце ноутбук отключается от Ray (`ray.shutdown()`).
* **Head-под** кластера маленький: 2 CPU, 8 ГБ. При `RAY_NUM_CPUS = "auto"` каждое N просит столько CPU, сколько есть у
  GPU-воркеров (до 4), поэтому большие обучения на head не попадают, если у воркеров больше 2 CPU.
* **`RESULTS_ROOT`:** диски `/research/spark-NN` видны только ноутбуку, и каждая машина хранит свои файлы.
  Указывайте всегда один и тот же диск.

**Попросить администратора** (необязательно, но удобнее): опубликовать содержимое `cluster_data.tar` как
`/shared/datasets/lstm_transfer/` — так же, как `ray_linear_demo.csv`:
```bash
# на spark-03, в каталоге экспорта /srv/dgx-research/datasets
mkdir lstm_transfer && tar -xf cluster_data.tar -C lstm_transfer && (cd lstm_transfer && sha256sum -c SHA256SUMS)
```
Тогда воркеры читают данные прямо оттуда, и архив через Ray не передаётся.

Если не работает:
* **Ray Client не подключается.** Сообщите администратору первую ошибку, версии Python и Ray в ноутбуке, и работает ли Ray Jobs на 8265.
* **`cuda_test` не `true`, или задача долго ждёт GPU.** Нужны имя воркера, время и текст ошибки: администратор отличит занятый GPU от неисправного.
* **Ошибка `RuntimeEnvSetupError`.** Воркеры не смогли поставить пакеты через pip (нет интернета). Попросите администратора добавить
  библиотеки из строки «на воркеры будет доставлено» в образ Ray.

## Обычный JupyterLab с GPU (режим `local`)

`EXECUTION = "local"`, затем **Run All**. Архив распаковывается в `DATA_ROOT`, обучение идёт в этом ядре.
После обрыва сессии снова **Run All**: готовые N пропускаются, незавершённые продолжаются с последней эпохи.

## Проверка без кластера

Ray-режим проверяется на локальном Ray (один узел, тот же код акторов, загрузки архива и бэкапов):
```bash
uv sync --group ray                      # Ray 2.46.0 в .venv (обычный `uv sync` его снова уберёт)
R=$PWD; mkdir -p /tmp/lstm_nb            # ноутбук пишет lstm_code/ в свою рабочую папку
$R/.venv/bin/ray start --head --num-gpus=1 --port=6390 --disable-usage-stats
$R/.venv/bin/papermill $R/standalone/lstm_transfer_all_in_one.ipynb /tmp/lstm_nb/out.ipynb -k lstm-transfer \
    --cwd /tmp/lstm_nb -p RAY_ADDRESS 127.0.0.1:6390 -p RESULTS_ROOT /tmp/lstm_nb/results \
    -p SHARED_DATA_DIR /nonexistent -p DATA_ARCHIVE $R/standalone/cluster_data.tar
$R/.venv/bin/ray stop
```
