#!/usr/bin/env python
"""Build standalone/lstm_transfer_all_in_one.ipynb: ONE notebook that carries the whole code base
(src/lstm_transfer_cluster_test + src/lab_telemetry as %%writefile cells), so it can be uploaded to any
JupyterLab (no git, no uv) next to cluster_data.tar and run with "Run All".

Two execution modes (parameter EXECUTION):
* "ray"   - the lab's DGX Spark cluster: the notebook pod is a Ray Client driver without GPU; every N is
            trained on its own GPU worker (ray_runner.launch), results are copied back into RESULTS_ROOT;
* "local" - the notebook kernel itself has the GPU (any ordinary JupyterLab / workstation).

    uv run python scripts/build_standalone_notebook.py      # re-run after every code change
"""
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "standalone" / "lstm_transfer_all_in_one.ipynb"
CODE_DIR = "lstm_code"
PACKAGES = ["lstm_transfer_cluster_test", "lab_telemetry"]

cells: list = []


def md(s):
    cells.append(new_markdown_cell(s.strip("\n")))


def code(s, tags=None):
    c = new_code_cell(s.strip("\n"))
    if tags:
        c.metadata["tags"] = tags
    cells.append(c)


md(r"""
# LSTM transfer CAMELS → UBA-KZ: всё в одном ноутбуке (кластер DGX Spark / Ray)

Самодостаточная версия проекта: без git, uv и установки пакета. Код пакета записывается из ячеек этого ноутбука.

**Режимы** (параметр `EXECUTION`):
* **`"ray"`** — по умолчанию, кластер DGX Spark. Ноутбук работает как клиент Ray, своего GPU у него нет.
  * Каждое N учится на отдельном GPU-воркере (GB10): pretraining, затем fine-tuning на UBA-KZ.
  * Разные N идут параллельно, до `MAX_PARALLEL` штук.
  * Код уходит на воркеры автоматически.
  * Данные воркеры читают из `/shared/datasets/lstm_transfer`, если администратор их туда опубликовал. Иначе архив `cluster_data.tar` один раз передаётся через Ray.
  * Результаты копируются обратно в `RESULTS_ROOT`: по умолчанию `/research/spark-01/lstm_runs`.
  * Ход обучения каждого N виден в «Статистике JupyterLab» (`dgx_monitor`): loss, val NSE и пик памяти GPU по эпохам.
* **`"local"`** — GPU есть у самого ядра (обычный JupyterLab или рабочая станция): всё считается прямо здесь.

**Как запустить на DGX**
1. Загрузите в одну папку JupyterLab **этот ноутбук** и **`cluster_data.tar`** (кнопка **Upload**).
   * Архив не нужен, если данные уже лежат в `/shared/datasets/lstm_transfer`.
   * Вместо архива можно указать `GITHUB_TOKEN`: ноутбук скачает данные сам.
2. Штатное ядро **Python 3 (ipykernel)**, Python 3.12. Ray Client 2.46.0, pandas, matplotlib и pyyaml в нём
   уже установлены, ставить ничего не нужно. torch в ноутбуке нужен только для режима `local`.
3. **Run → Run All Cells** запускает полное обучение для N = 100, 300, 500, 1000 на четырёх GPU при их наличии.
   Предобучение длится до 50 эпох, дообучение до 40. Ранняя остановка срабатывает после 15 и 8 эпох без улучшения соответственно.
   Для короткой проверки перед запуском установите `SMOKE_TEST = True`.

**Важно для режима Ray**
* **Ядро должно оставаться живым**, пока идёт обучение: если ядро умрёт, Ray остановит воркеры этого ноутбука.
  Вкладку браузера закрывать можно. Ход обучения:
  * пишется в `RESULTS_ROOT/ray_launch.log`;
  * каждые `BACKUP_EVERY_SEC` секунд копируется в `RESULTS_ROOT`: `train.log`, `history.csv`, `checkpoint_last.pt`.
* **Если всё же оборвалось** (умерло ядро, нажали Stop, перезапустился под): снова **Run All**.
  * Готовые N пропускаются.
  * Незавершённые продолжаются с последней сохранённой эпохи, на любом свободном GPU.
* **GPU освобождаются**, как только N досчитано, и при остановке ячейки. В конце ноутбук закрывает клиент (`ray.shutdown()`).
* **Повторный Run All в том же ядре** сначала закрывает прежнее подключение к Ray (так советует памятка DGX).
""")

code(r"""
# ===================== ПАРАМЕТРЫ =====================
EXECUTION = "ray"                  # "ray": GPU-воркеры кластера DGX Spark | "local": GPU этого ядра
SMOKE_TEST = False                 # True: быстрая проверка (N из N_LIST_SMOKE, 2 эпохи по 20 батчей)
N_LIST = [100, 300, 500, 1000]     # число pretraining-бассейнов для настоящих запусков (выборки вложенные)
N_LIST_SMOKE = [10, 20]
SEED = 42                          # seed обучения и выборки бассейнов (как в Colab)
RUN_PRETRAIN = True
RUN_FINETUNE = True
SKIP_FINISHED = True               # не повторять N, для которых уже есть завершённый запуск

# --- где что лежит
RESULTS_ROOT = "auto"              # папки запусков (модели, метрики, логи). auto: /research/spark-01/lstm_runs,
                                   # если этот диск смонтирован и доступен на запись, иначе ~/lstm_runs
DATA_ARCHIVE = "cluster_data.tar"  # архив с данными рядом с ноутбуком (или полный путь)
GITHUB_TOKEN = ""                  # если архива нет: токен (Contents: Read-only) для скачивания релиза data-v1
DATA_ROOT = "~/data"               # только для режима local: куда распаковать архив

# --- кластер (EXECUTION="ray")
RAY_ADDRESS = "ray://dgx-ray-pytorch-head-svc.dgx-ray-test.svc:10001"
SHARED_DATA_DIR = "/shared/datasets/lstm_transfer"  # данные, опубликованные администратором (видны воркерам)
MAX_PARALLEL = 4                   # сколько N учить одновременно (по 1 GPU; в кластере 6 GPU, он общий)
BACKUP_EVERY_SEC = 180             # как часто копировать промежуточное состояние в RESULTS_ROOT
PROGRESS_EVERY_SEC = 5            # как часто спрашивать воркеры о ходе обучения (вывод + статистика JupyterLab)
DGX_MONITOR = True                 # показывать запуски в «Статистике JupyterLab» (dgx_monitor.track), если он есть
RAY_NUM_CPUS = "auto"              # CPU на одно N; auto: сколько есть у GPU-воркеров, но не больше 4
WORKER_PIP = "auto"                # auto: доставить на воркеры недостающие библиотеки (pip) | []: не ставить

# --- обучение
RESUME = "auto"                    # "auto": продолжить незавершённый запуск, иначе новый | False: всегда новый
                                   # (в режиме ray незавершённые запуски продолжаются всегда)
DEVICE = "auto"                    # auto | cuda | cpu
NUM_WORKERS = "auto"               # auto | 0, 1, 2...  (при ошибках shared memory поставьте 0)
AMP = "none"                       # none (как в Colab) | bf16
TELEMETRY_BACKENDS = ["file"]      # + "prometheus_pushgateway", если в лаборатории есть Pushgateway
PUSHGATEWAY_URL = None             # например "http://pushgateway.lab:9091"
""", tags=["parameters"])

md("## 1. Окружение")
code(r"""
import importlib, importlib.util, site, subprocess, sys

assert EXECUTION in ("ray", "local"), f"EXECUTION = {EXECUTION!r}: нужно 'ray' или 'local'"
RAY_VERSION = "2.46.0"             # версия Ray на кластере: клиент должен совпадать


def pip_install(*pkgs):
    print("pip install", *pkgs)
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])
    except subprocess.CalledProcessError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--user", "-q", *pkgs])
        site.addsitedir(site.getusersitepackages())
    importlib.invalidate_caches()


# notebook side: in "ray" mode only results/plots are handled here (no torch needed)
NEED = {"numpy": "numpy", "pandas": "pandas>=2.2", "matplotlib": "matplotlib", "yaml": "pyyaml"}
if EXECUTION == "local":
    NEED.update({"pyarrow": "pyarrow>=17", "sklearn": "scikit-learn", "tqdm": "tqdm", "psutil": "psutil"})
missing = [pip for mod, pip in NEED.items() if importlib.util.find_spec(mod) is None]
if importlib.util.find_spec("pandas") is not None:
    import pandas as _pd
    if tuple(int(x) for x in _pd.__version__.split(".")[:2]) < (2, 2):
        missing.append("pandas>=2.2")
if missing:
    pip_install(*missing)

if EXECUTION == "ray":
    if sys.version_info[:2] != (3, 12):
        print(f"!! Python {sys.version.split()[0]}: на кластере Python 3.12, Ray Client требует ту же версию. "
              "Выберите ядро Python 3 (ipykernel) с Python 3.12.")
    if importlib.util.find_spec("ray") is None:          # not the DGX image: install the cluster's version
        pip_install(f"ray[client]=={RAY_VERSION}")
        try:
            import ray
        except ImportError as e:
            raise RuntimeError("ray установлен: перезапустите ядро (Kernel -> Restart) и снова Run All") from e
    import ray
    if ray.__version__ != RAY_VERSION:   # DGX guide: never upgrade Ray independently of the cluster
        raise RuntimeError(f"В ядре ray {ray.__version__}, на кластере {RAY_VERSION}. Проверьте ядро и путь "
                           "(%pip show ray: пакеты из ~/.local могут перекрывать базовые); Ray не обновляйте сами - "
                           "при необходимости обратитесь к администратору")
    print(f"python {sys.version.split()[0]} | ray {ray.__version__} | pandas {importlib.import_module('pandas').__version__}")
else:
    if importlib.util.find_spec("torch") is None:
        print("torch not found -> installing torch (CUDA 12.8 wheels, ~3 GB)")
        pip_install("torch", "--index-url", "https://download.pytorch.org/whl/cu128")
    import numpy, pandas, pyarrow, sklearn, torch
    print(f"python {sys.version.split()[0]} | numpy {numpy.__version__} | pandas {pandas.__version__} | "
          f"pyarrow {pyarrow.__version__} | sklearn {sklearn.__version__} | torch {torch.__version__}")
    if torch.cuda.is_available():
        cap = torch.cuda.get_device_capability(0)
        print(f"GPU: {torch.cuda.get_device_name(0)} (sm_{cap[0]}{cap[1]}), "
              f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB")
        if f"sm_{cap[0]}{cap[1]}" not in torch.cuda.get_arch_list():
            print(f"!! эта сборка torch не поддерживает sm_{cap[0]}{cap[1]} (есть {torch.cuda.get_arch_list()}). "
                  "Нужен torch с CUDA 12.8: pip install torch --index-url https://download.pytorch.org/whl/cu128")
    else:
        print("!! CUDA недоступна - обучение пойдёт на CPU (для полных запусков это слишком медленно). "
              "На кластере DGX используйте EXECUTION = 'ray'.")
""")

md(f"""
## 2. Код проекта

Ячейки ниже записывают пакет в `{CODE_DIR}/` рядом с ноутбуком. Это тот же протестированный код, что в
репозитории; менять в них ничего не нужно, можно свернуть. В режиме Ray эта же папка уходит на GPU-воркеры.
""")
code(f"""
import os
for p in {PACKAGES!r}:
    os.makedirs(os.path.join({CODE_DIR!r}, p), exist_ok=True)
""")
for pkg in PACKAGES:
    for f in sorted((ROOT / "src" / pkg).glob("*.py")):
        src = f.read_text()
        code(f"%%writefile {CODE_DIR}/{pkg}/{f.name}\n{src}")

code(f"""
import importlib, os, sys
CODE = os.path.abspath({CODE_DIR!r})
CODE_DIRS = [os.path.join(CODE, p) for p in {PACKAGES!r}]
if CODE not in sys.path:
    sys.path.insert(0, CODE)
for m in [m for m in sys.modules if m.split(".")[0] in {PACKAGES!r}]:
    del sys.modules[m]                     # re-run of the notebook: take the freshly written code
os.environ["LSTM_PROJECT_ROOT"] = os.getcwd()
importlib.invalidate_caches()
import lstm_transfer_cluster_test, lab_telemetry
print("code:", os.path.dirname(lstm_transfer_cluster_test.__file__))
""")

md("""
## 3. Результаты, кластер, данные

`RESULTS_ROOT` — куда сохраняются папки запусков. На DGX это ваш диск `/research/spark-NN`: он виден только
ноутбуку, и каждая машина хранит свои файлы. Поэтому указывайте всегда один и тот же.
""")
code(r"""
from pathlib import Path


def _writable_dir(p):
    try:
        p.mkdir(parents=True, exist_ok=True)
        t = p / ".write_test"
        t.write_text("ok"); t.unlink()
        return True
    except OSError:
        return False


if RESULTS_ROOT == "auto":
    research = Path("/research/spark-01")
    runs_root = research / "lstm_runs" if research.is_mount() and _writable_dir(research / "lstm_runs") \
        else Path("~/lstm_runs").expanduser()
else:
    runs_root = Path(RESULTS_ROOT).expanduser()
if not _writable_dir(runs_root):
    raise PermissionError(f"нет доступа на запись в {runs_root}: укажите RESULTS_ROOT")
print("results:", runs_root)
""")
code(r"""
import json
from lstm_transfer_cluster_test import ray_runner as RR

if EXECUTION == "ray":
    RR.connect(RAY_ADDRESS, code_dirs=CODE_DIRS)      # stops here with an error if the cluster is not reachable
    import pandas as pd
    nodes = RR.cluster_overview()
    display(pd.DataFrame(nodes))
    for key, v in RR.resources().items():
        print(key, "всего", v["total"], "свободно", v["free"])
    print("проверка воркера: библиотеки, данные, диск; CUDA - если сейчас есть свободный GPU ...")
    worker = RR.probe(SHARED_DATA_DIR, gpu="auto", timeout=180)
    print(json.dumps({k: v for k, v in worker.items() if k != "shared_datasets_listing"}, indent=1))
    if worker["gpu_checked"] and not worker.get("cuda_test"):
        raise RuntimeError(f"CUDA на воркере {worker.get('host')} не работает: {worker.get('cuda_error')} - "
                           "сообщите администратору (имя воркера и время)")
    if not worker["gpu_checked"]:
        print("!! свободных GPU сейчас нет: CUDA проверится при старте обучения, N подождут в очереди Ray")
    worker_pip = RR.missing_worker_packages(worker) if WORKER_PIP == "auto" else list(WORKER_PIP)
    print("на воркеры будет доставлено через pip:", worker_pip or "ничего")
    print("/shared/datasets:", worker.get("shared_datasets_listing"))
else:
    print("EXECUTION = 'local': кластер не используется")
""")
code(r"""
import hashlib, tarfile, urllib.request


def _download_release(dest, token, repo="Almas-Alz/lstm-transfer-cluster-test", tag="data-v1", name="cluster_data.tar"):
    h = {"Authorization": f"Bearer {token}", "X-GitHub-Api-Version": "2022-11-28"}
    rel = json.load(urllib.request.urlopen(urllib.request.Request(
        f"https://api.github.com/repos/{repo}/releases/tags/{tag}", headers=h), timeout=60))
    asset = next(a for a in rel["assets"] if a["name"] == name)
    req = urllib.request.Request(asset["url"], headers={**h, "Accept": "application/octet-stream"})
    print(f"downloading {name} ({asset['size'] / 2**20:.0f} MB) ...")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(req, timeout=600) as r, open(dest, "wb") as f:
        while chunk := r.read(1 << 22):
            f.write(chunk)
    return dest


def _archive():
    arch = Path(DATA_ARCHIVE).expanduser()
    if not arch.exists() and GITHUB_TOKEN:
        arch = _download_release(Path("~/cluster_data.tar").expanduser(), GITHUB_TOKEN)
    if not arch.exists():
        raise FileNotFoundError(
            f"Нет архива {arch.resolve()}. Загрузите cluster_data.tar рядом с ноутбуком (Upload в JupyterLab), "
            "укажите GITHUB_TOKEN / DATA_ARCHIVE в параметрах"
            + (" или попросите администратора опубликовать данные в " + SHARED_DATA_DIR if EXECUTION == "ray" else ""))
    return arch


if EXECUTION == "ray":
    data_root = Path(SHARED_DATA_DIR)
    if worker.get("shared_data"):
        archive_for_workers = None
        print(f"воркеры читают данные из {SHARED_DATA_DIR}")
    else:
        archive_for_workers = _archive()
        print(f"в {SHARED_DATA_DIR} данных нет -> {archive_for_workers.name} "
              f"({archive_for_workers.stat().st_size / 2**20:.0f} MB) будет передан воркерам через Ray "
              "и распакован у них в /tmp (контрольные суммы проверяются)")
else:
    data_root = Path(DATA_ROOT).expanduser()
    if not RR.data_complete(data_root):
        arch = _archive()
        print(f"unpacking {arch} -> {data_root}")
        RR.extract_archive(arch, data_root)          # raises if a SHA256SUMS checksum does not match
        print("checksums OK")
    print("data root:", data_root)
    for p in sorted((data_root / "prepared").glob("*/*")) + sorted((data_root / "input_data_uba").glob("*")):
        if p.is_file():
            print(f"  {p.relative_to(data_root)}  {p.stat().st_size / 2**20:.1f} MB")
""")
code(r"""
import yaml
from lstm_transfer_cluster_test.settings import load_settings

compute = {"device": "cuda" if EXECUTION == "ray" and DEVICE == "auto" else DEVICE, "num_workers": NUM_WORKERS, "amp": AMP}
telemetry = {"backends": list(TELEMETRY_BACKENDS), "project": "lstm-transfer", "domain": "hydrology",
             "min_interval_sec": 10, "pushgateway": {"url": PUSHGATEWAY_URL, "job": "lab_training"}}
settings_file = Path(CODE) / "settings.yaml"
settings_file.write_text(yaml.safe_dump({"paths": {"data_root": str(data_root), "runs_root": str(runs_root)},
                                         "compute": compute, "telemetry": telemetry}))
settings = load_settings(settings_file)
print(settings.describe())
n_list = N_LIST_SMOKE if SMOKE_TEST else N_LIST
stages = tuple(s for s, on in (("pretrain", RUN_PRETRAIN), ("finetune", RUN_FINETUNE)) if on)
print("N:", n_list, "| stages:", stages, "| smoke:", SMOKE_TEST)
""")

md("""
## 4. Обучение: pretraining для каждого N, затем fine-tuning на UBA-KZ

Модель, loss, сплиты, признаки, скейлеры и гиперпараметры — как в эталонном Colab-ноутбуке:
50 эпох, early stopping 15, batch 512, lr 1e-4. Ориентир по времени — около 3–4 минут на эпоху для N=1000 на RTX 4050.

Fine-tuning:
* Использует только собственные данные `input_data_uba` (не Caravan `ubakz`).
* Веса загружаются со `strict=True`, скейлеры берутся из pretrain-run.
* Перед обучением данные проверяются. При ошибках обучение останавливается с понятным сообщением, предупреждения только выводятся.
* Для сравнения считается и zero-shot: pretrain-модель без дообучения.

**Режим Ray.**
* Ячейка печатает, на каком воркере идёт каждое N, и после каждой эпохи — val loss, val NSE и пик памяти GPU
  (воркеры опрашиваются каждые `PROGRESS_EVERY_SEC` секунд). Для каждой эпохи ядро отправляет в `dgx_monitor`
  loss, lr и пик памяти GPU на момент завершения эпохи. Если версия монитора поддерживает val loss и NSE, отправляются и они.
* Остановить можно кнопкой **Stop**: последнее состояние сохранится, GPU освободятся, а следующий **Run All** продолжит.
""")
code(r"""
import time

ray_results = {}
if EXECUTION == "ray" and stages:
    launch_log = runs_root / "ray_launch.log"

    def log(msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
        print(line, flush=True)
        with open(launch_log, "a") as f:
            f.write(line + "\n")

    log(f"launch: N={n_list} smoke={SMOKE_TEST} seed={SEED} stages={stages} -> {runs_root}")
    monitor = None
    if DGX_MONITOR:
        try:
            from dgx_monitor import track            # lab statistics in JupyterLab (standalone/reference/Monitoring.md)
            monitor = RR.TrackMonitor(track, log=log)
            log("dgx_monitor: runs appear in the JupyterLab statistics as 'LSTMStreamflow pretrain/finetune UBA N=...'")
        except ImportError:
            log("dgx_monitor is not installed in this kernel: no JupyterLab statistics (training is not affected)")
    ray_results = RR.launch(n_list, results_dir=runs_root, smoke=SMOKE_TEST, seed=SEED,
                            shared_dir=SHARED_DATA_DIR, archive=archive_for_workers,
                            max_parallel=MAX_PARALLEL, backup_every=BACKUP_EVERY_SEC,
                            progress_every=PROGRESS_EVERY_SEC, monitor=monitor,
                            compute=compute, telemetry=telemetry, pip=worker_pip, num_cpus=RAY_NUM_CPUS,
                            skip_finished=SKIP_FINISHED, stages=stages, log=log)
    failed = {n: r["error"] for n, r in ray_results.items() if "error" in r}
    if failed:
        print("\n!! с ошибкой:", list(failed), "- текст ошибки выше; уже сохранённое лежит в", runs_root)
""")
code(r"""
import matplotlib.pyplot as plt
import pandas as pd
from lstm_transfer_cluster_test import compare as CMP, constants as C, plotting

if EXECUTION == "ray":                   # per-N results, read from the files copied back to RESULTS_ROOT
    for n in n_list:
        st = RR.local_status(runs_root, n, SEED, SMOKE_TEST)
        print(f"\n===== N={n}")
        if st["pretrain"] is None:
            print("  pretraining не завершён", "-", ray_results.get(n, {}).get("error", "")[:300])
            continue
        print("  pretrain run:", st["pretrain"])
        plotting.learning_curves(CMP.load_history(st["pretrain"]), f"pretrain N={n}")
        plt.show()
        by_lead, by_region = CMP.pretrain_tables(pd.read_csv(st["pretrain"] / "test_metrics_per_basin.csv"), C.HORIZON)
        display(by_lead); display(by_region)
        if st["finetune"] is not None:
            print("  fine-tune run:", st["finetune"])
            plotting.learning_curves(CMP.load_history(st["finetune"]), f"fine-tuning UBA from N={n}")
            plt.show()
            pred = pd.read_csv(st["finetune"] / "predictions_test.csv", parse_dates=["issue_date", "target_date"])
            plotting.obs_vs_pred(pred, leads=(1, 7), title=f"UBA-KZ test (pretrain N={n})")
            plt.show()
""")
code(r"""
if EXECUTION == "local" and RUN_PRETRAIN:
    from lstm_transfer_cluster_test import pipelines as PL, prepare as P
    prepared_dir = P.default_prepared_dir(settings.prepared_root)
    print("samples:", {n: P.region_counts(P.load_sample(prepared_dir, n, SEED)) for n in n_list})
    for n in n_list:
        done = PL.find_pretrain_runs(settings, SMOKE_TEST, n, SEED)
        if done and SKIP_FINISHED:
            print(f"\n===== N={n}: already finished -> {done[0].name} (skip)")
            continue
        print(f"\n===== pretraining N={n}")
        cfg = C.PretrainConfig.create(smoke=SMOKE_TEST, n_basins=n, seed=SEED, sample_seed=SEED)
        sess = PL.run_pretrain(cfg, settings, resume=RESUME)
        plotting.learning_curves(sess.hist, f"pretrain N={n}")
        plt.show()
        by_lead, by_region = PL.pretrain_tables(sess.per_basin, cfg.horizon)
        display(by_lead.round(3)); display(by_region.round(3))
""")
code(r"""
if EXECUTION == "local" and RUN_FINETUNE:
    from lstm_transfer_cluster_test import pipelines as PL
    for n in n_list:
        pre = PL.find_pretrain_runs(settings, SMOKE_TEST, n, SEED)
        if not pre:
            print(f"\n===== N={n}: нет завершённого pretraining - fine-tuning пропущен")
            continue
        prev = PL.find_finetune_for(settings, pre[0], SMOKE_TEST, SEED) if SKIP_FINISHED else None
        if prev:
            print(f"\n===== FT from N={n}: already done -> {prev.name} (skip)")
            continue
        print(f"\n===== fine-tuning from N={n}")
        ft = PL.run_finetune(C.FinetuneConfig.create(smoke=SMOKE_TEST, seed=SEED), settings, pretrained_run=pre[0])
        plotting.learning_curves(ft.hist, f"fine-tuning UBA from N={n}")
        plt.show()
        plotting.obs_vs_pred(ft.predictions, leads=(1, 7), title=f"UBA-KZ test (pretrain N={n})")
        plt.show()
""")

md("## 5. Сравнение по N")
code(r"""
pre = CMP.collect_pretrain(runs_root, SMOKE_TEST, True)
ftt = CMP.collect_finetune(runs_root, SMOKE_TEST, True)
if not ftt.empty:
    ftt = ftt[ftt["freeze_shared"] == False]
table = CMP.comparison_table(pre, ftt)
out = runs_root / ("smoke" if SMOKE_TEST else "") / "compare"
out.mkdir(parents=True, exist_ok=True)
table.to_csv(out / "comparison.csv", index=False)
print("saved", out / "comparison.csv")
CMP.headline(table).round(3) if len(table) else "нет завершённых запусков"
""")
code(r"""
if len(table):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    for lead, ls in ((1, "-"), (7, "--")):
        plotting.metric_vs_n(table, f"pre_nse_median_lead{lead}", f"median NSE, lead {lead}", ax=axes[0], ls=ls)
        if "ft_nse_lead1" in table:
            plotting.metric_vs_n(table, f"ft_nse_lead{lead}", f"fine-tuned, lead {lead}", ax=axes[1], ls=ls)
            plotting.metric_vs_n(table, f"zs_nse_lead{lead}", f"zero-shot, lead {lead}", ax=axes[1], ls=ls, alpha=.6)
    axes[0].set_ylabel("NSE"); axes[0].set_title("Pretraining basins (test years)"); axes[0].legend()
    axes[1].set_ylabel("NSE"); axes[1].set_title("UBA-KZ (test years)"); axes[1].legend()
    fig.tight_layout(); plt.show()

    if "ft_nse_lead1" in table:
        leads = range(1, C.HORIZON + 1)
        g = table.groupby("n_basins")[[f"ft_nse_lead{h}" for h in leads]].mean()
        fig, ax = plt.subplots(figsize=(7, 4))
        for n, row in g.iterrows():
            ax.plot(list(leads), row.values, "o-", label=f"N={n}")
        ax.set_xlabel("lead, days"); ax.set_ylabel("NSE"); ax.set_title("UBA-test, fine-tuned"); ax.grid(alpha=.3)
        ax.legend(); plt.show()

    reg_cols = [c for c in table.columns if c.startswith("pre_nse_median_lead1_")]
    if reg_cols:
        g = table.groupby("n_basins")[reg_cols].mean()
        g.columns = [C.REGION_DISPLAY.get(c.rsplit("_", 1)[-1], c) for c in g.columns]
        ax = g.plot(marker="o", figsize=(7, 4))
        ax.set_xlabel("N pretraining basins"); ax.set_ylabel("median NSE lead 1"); ax.grid(alpha=.3)
        plt.show()
        display(g.round(3))
""")
code(r"""
if EXECUTION == "ray":
    ray.shutdown()                   # disconnect from the cluster (all actors of this notebook are already gone)
    print("Ray: disconnected")
""")
md("""
**Где результаты:** `RESULTS_ROOT/pretrain/...` и `RESULTS_ROOT/finetune/...`; в smoke-режиме — `RESULTS_ROOT/smoke/...`.

В каждой папке запуска лежат:
* `model_state.pt`, `scalers.pkl`, конфиги;
* `history.csv`, `train.log`;
* метрики: `summary.json`, `results_uba_test.json`, `predictions_test.csv`;
* `telemetry.jsonl`.

Сводная таблица — `RESULTS_ROOT/compare/comparison.csv`. Журнал запусков на кластере — `RESULTS_ROOT/ray_launch.log`.
""")

nb = new_notebook()
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["language_info"] = {"name": "python"}
nb.cells = cells
for i, c in enumerate(nb.cells):
    c["id"] = f"c{i:03d}"
nbformat.validate(nb)
OUT.parent.mkdir(exist_ok=True)
nbformat.write(nb, OUT)
print(f"wrote {OUT.relative_to(ROOT)}: {len(cells)} cells, {OUT.stat().st_size / 1024:.0f} KB")
