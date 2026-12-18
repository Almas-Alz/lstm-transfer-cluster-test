#!/usr/bin/env python
"""Build standalone/lstm_transfer_all_in_one.ipynb: ONE notebook that carries the whole code base
(src/lstm_transfer_cluster_test + src/lab_telemetry as %%writefile cells), so it can be uploaded to any
JupyterLab (no git, no uv) next to cluster_data.tar and run with "Run All".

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
# LSTM transfer CAMELS → UBA-KZ: всё в одном ноутбуке

Самодостаточная версия проекта для JupyterLab на сервере: без git, uv и установки пакета.

**Как запустить**
1. Загрузите в одну папку JupyterLab (кнопка **Upload**, стрелка вверх, или перетаскиванием)
   **этот ноутбук** и **`cluster_data.tar`**. Архив делается локально командой
   `bash scripts/pack_for_cluster.sh` или скачивается из релиза `data-v1` на GitHub.
   Вместо архива можно указать `GITHUB_TOKEN` ниже: ноутбук скачает данные сам.
2. Выберите ядро с Python 3.10+ и GPU.
3. **Run All**. Первый прогон — с `SMOKE_TEST = True` (около 1–2 минут): проверка, что всё работает.
4. Для настоящих запусков: `SMOKE_TEST = False`, снова **Run All**.

Что произойдёт:
* **Окружение:** проверяются библиотеки; недостающие ставятся через `pip install --user`.
* **Код:** записывается в папку `lstm_code/` рядом с ноутбуком. Это тот же протестированный код, что в репозитории.
* **Данные:** архив распаковывается в `DATA_ROOT`, контрольные суммы сверяются.
* **Pretraining:** для каждого N из списка, затем fine-tuning на UBA-KZ, затем таблица и графики «метрика от N».

**Если сессия оборвалась** (закрыли вкладку, перезапустилось ядро): просто снова **Run All**.
* Завершённые N пропускаются.
* Незавершённые продолжаются с последней эпохи (`checkpoint_last.pt` после каждой эпохи, `RESUME = "auto"`).
* Пока ядро работает, обучение идёт и при закрытой вкладке. Ход обучения пишется в `train.log` в папке каждого запуска.
""")

code(r"""
# ===================== ПАРАМЕТРЫ =====================
SMOKE_TEST = True                  # True: быстрая проверка (N из N_LIST_SMOKE, 2 эпохи по 20 батчей)
N_LIST = [100, 300, 500, 1000]     # число pretraining-бассейнов для настоящих запусков (выборки вложенные)
N_LIST_SMOKE = [10, 20]
SEED = 42                          # seed обучения и выборки бассейнов (как в Colab)
RUN_PRETRAIN = True
RUN_FINETUNE = True
RESUME = "auto"                    # "auto": продолжить незавершённый запуск, иначе новый | False: всегда новый
SKIP_FINISHED = True               # не повторять N, для которых уже есть завершённый запуск

DATA_ROOT = "~/data"               # куда распаковать / где уже лежат prepared/ и input_data_uba/
RUNS_ROOT = "~/lstm_runs"          # папки запусков (модели, метрики, логи)
DATA_ARCHIVE = "cluster_data.tar"  # архив рядом с ноутбуком (или полный путь)
GITHUB_TOKEN = ""                  # если архива нет: токен (Contents: Read-only) для скачивания релиза data-v1

DEVICE = "auto"                    # auto | cuda | cpu
NUM_WORKERS = "auto"               # auto | 0, 1, 2...  (при ошибках shared memory поставьте 0)
AMP = "none"                       # none (как в Colab) | bf16
TELEMETRY_BACKENDS = ["file"]      # + "prometheus_pushgateway", если в лаборатории есть Pushgateway
PUSHGATEWAY_URL = None             # например "http://pushgateway.lab:9091"
""", tags=["parameters"])

md("## 1. Окружение")
code(r"""
import importlib, importlib.util, site, subprocess, sys

NEED = {"numpy": "numpy", "pandas": "pandas>=2.2", "pyarrow": "pyarrow>=17", "sklearn": "scikit-learn",
        "matplotlib": "matplotlib", "tqdm": "tqdm", "yaml": "pyyaml", "psutil": "psutil"}
missing = [pip for mod, pip in NEED.items() if importlib.util.find_spec(mod) is None]
import pandas as _pd
if tuple(int(x) for x in _pd.__version__.split(".")[:2]) < (2, 2):
    missing.append("pandas>=2.2")
if missing:
    print("installing:", missing)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--user", "-q", *missing])
if importlib.util.find_spec("torch") is None:
    print("torch not found -> installing torch (CUDA 12.8 wheels, ~3 GB)")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--user", "-q", "torch",
                           "--index-url", "https://download.pytorch.org/whl/cu128"])
site.addsitedir(site.getusersitepackages())
importlib.invalidate_caches()

import numpy, pandas, pyarrow, sklearn, torch
print(f"python {sys.version.split()[0]} | numpy {numpy.__version__} | pandas {pandas.__version__} | "
      f"pyarrow {pyarrow.__version__} | sklearn {sklearn.__version__} | torch {torch.__version__}")
if torch.cuda.is_available():
    cap = torch.cuda.get_device_capability(0)
    print(f"GPU: {torch.cuda.get_device_name(0)} (sm_{cap[0]}{cap[1]}), "
          f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB")
    if f"sm_{cap[0]}{cap[1]}" not in torch.cuda.get_arch_list():
        print(f"!! эта сборка torch не поддерживает sm_{cap[0]}{cap[1]} (есть {torch.cuda.get_arch_list()}). "
              "Нужен torch с CUDA 12.8: pip install --user torch --index-url https://download.pytorch.org/whl/cu128")
else:
    print("!! CUDA недоступна - обучение пойдёт на CPU (для полных запусков это слишком медленно)")
""")

md(f"""
## 2. Код проекта

Ячейки ниже записывают пакет в `{CODE_DIR}/` рядом с ноутбуком. Менять в них ничего не нужно; можно свернуть.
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
if CODE not in sys.path:
    sys.path.insert(0, CODE)
for m in [m for m in sys.modules if m.split(".")[0] in {PACKAGES!r}]:
    del sys.modules[m]                     # re-run of the notebook: take the freshly written code
os.environ["LSTM_PROJECT_ROOT"] = os.getcwd()
importlib.invalidate_caches()
import lstm_transfer_cluster_test, lab_telemetry
print("code:", os.path.dirname(lstm_transfer_cluster_test.__file__))
""")

md("## 3. Данные и настройки")
code(r"""
import hashlib, json, tarfile, urllib.request
from pathlib import Path

data_root = Path(DATA_ROOT).expanduser()
prepared_ok = (data_root / "prepared" / "caravan5_filterseq180_h7" / "dynamic.parquet").exists()
uba_ok = all((data_root / "input_data_uba" / f).exists() for f in ("dynamic_forcings.csv", "attributes.csv"))

def _download_release(dest, token, repo="Almas-Alz/lstm-transfer-cluster-test", tag="data-v1", name="cluster_data.tar"):
    h = {"Authorization": f"Bearer {token}", "X-GitHub-Api-Version": "2022-11-28"}
    rel = json.load(urllib.request.urlopen(urllib.request.Request(
        f"https://api.github.com/repos/{repo}/releases/tags/{tag}", headers=h), timeout=60))
    asset = next(a for a in rel["assets"] if a["name"] == name)
    req = urllib.request.Request(asset["url"], headers={**h, "Accept": "application/octet-stream"})
    print(f"downloading {name} ({asset['size'] / 2**20:.0f} MB) ...")
    with urllib.request.urlopen(req, timeout=600) as r, open(dest, "wb") as f:
        while chunk := r.read(1 << 22):
            f.write(chunk)
    return dest

if not (prepared_ok and uba_ok):
    arch = Path(DATA_ARCHIVE).expanduser()
    if not arch.exists() and GITHUB_TOKEN:
        data_root.mkdir(parents=True, exist_ok=True)
        arch = _download_release(data_root / "cluster_data.tar", GITHUB_TOKEN)
    if not arch.exists():
        raise FileNotFoundError(
            f"Нет данных в {data_root} и нет архива {arch.resolve()}. Загрузите cluster_data.tar рядом с ноутбуком "
            "(Upload в JupyterLab) или укажите GITHUB_TOKEN / DATA_ARCHIVE в параметрах.")
    print(f"unpacking {arch} -> {data_root}")
    data_root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(arch) as t:
        t.extractall(data_root, filter="data") if hasattr(tarfile, "data_filter") else t.extractall(data_root)
    bad = []
    for line in (data_root / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        h = hashlib.sha256()
        with open(data_root / name.strip(), "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        if h.hexdigest() != digest:
            bad.append(name)
    if bad:
        raise RuntimeError(f"контрольные суммы не совпали: {bad} - архив повреждён, загрузите его заново")
    print("checksums OK")
print("data root:", data_root)
for p in sorted((data_root / "prepared").glob("*/*")) + sorted((data_root / "input_data_uba").glob("*")):
    if p.is_file():
        print(f"  {p.relative_to(data_root)}  {p.stat().st_size / 2**20:.1f} MB")
""")
code(r"""
import yaml
from lstm_transfer_cluster_test.settings import load_settings

settings_file = Path(CODE) / "settings.yaml"
settings_file.write_text(yaml.safe_dump({
    "paths": {"data_root": str(data_root), "runs_root": str(Path(RUNS_ROOT).expanduser())},
    "compute": {"device": DEVICE, "num_workers": NUM_WORKERS, "amp": AMP},
    "telemetry": {"backends": list(TELEMETRY_BACKENDS), "project": "lstm-transfer", "domain": "hydrology",
                  "min_interval_sec": 10, "pushgateway": {"url": PUSHGATEWAY_URL, "job": "lab_training"}},
}))
settings = load_settings(settings_file)
print(settings.describe())
""")

md("""
## 4. Pretraining для каждого N

Модель, loss, сплиты, признаки, скейлеры и гиперпараметры — как в эталонном Colab-ноутбуке
(50 эпох, early stopping 15, batch 512, lr 1e-4). Ориентир по времени: N=1000 — около 3–4 минут на эпоху
на RTX 4050.
""")
code(r"""
import matplotlib.pyplot as plt
from lstm_transfer_cluster_test import constants as C, pipelines as PL, plotting, prepare as P

n_list = N_LIST_SMOKE if SMOKE_TEST else N_LIST
prepared_dir = P.default_prepared_dir(settings.prepared_root)
print("samples:", {n: P.region_counts(P.load_sample(prepared_dir, n, SEED)) for n in n_list})

pre_runs = {}
if RUN_PRETRAIN:
    for n in n_list:
        done = PL.find_pretrain_runs(settings, SMOKE_TEST, n, SEED)
        if done and SKIP_FINISHED:
            print(f"\n===== N={n}: already finished -> {done[0].name} (skip)")
            pre_runs[n] = done[0]
            continue
        print(f"\n===== pretraining N={n}")
        cfg = C.PretrainConfig.create(smoke=SMOKE_TEST, n_basins=n, seed=SEED, sample_seed=SEED)
        sess = PL.run_pretrain(cfg, settings, resume=RESUME)
        pre_runs[n] = sess.run_dir
        plotting.learning_curves(sess.hist, f"pretrain N={n}")
        plt.show()
        by_lead, by_region = PL.pretrain_tables(sess.per_basin, cfg.horizon)
        display(by_lead.round(3)); display(by_region.round(3))
else:
    pre_runs = {n: r[0] for n in n_list if (r := PL.find_pretrain_runs(settings, SMOKE_TEST, n, SEED))}
print("\npretrain runs:", {n: str(p) for n, p in pre_runs.items()})
""")

md("""
## 5. Fine-tuning на UBA-KZ

Только собственные данные `input_data_uba` (не Caravan `ubakz`). Веса pretrain-модели загружаются со
`strict=True`, скейлеры берутся из pretrain-run. Перед обучением выполняется проверка данных: при ошибках
ноутбук остановится с понятным сообщением, предупреждения только выводятся. Для сравнения считается и zero-shot
(pretrain-модель без дообучения).
""")
code(r"""
from lstm_transfer_cluster_test.runs import list_runs, load_json, rel_to

def finetuned_already(pre_dir):
    base = settings.runs_root / ("smoke" if SMOKE_TEST else "") / "finetune"
    pre_rel = rel_to(pre_dir, settings.runs_root)
    for r in list_runs(base, "*/*/n*/seed*/seq*", statuses=("finished",)):
        c = load_json(r / "config.json") if (r / "config.json").exists() else {}
        if c.get("pretrained_run_dir") == pre_rel and c.get("seed") == SEED and not c.get("freeze_shared"):
            return r
    return None

if RUN_FINETUNE:
    for n, pre_dir in pre_runs.items():
        prev = finetuned_already(pre_dir) if SKIP_FINISHED else None
        if prev:
            print(f"\n===== FT from N={n}: already done -> {prev.name} (skip)")
            continue
        print(f"\n===== fine-tuning from N={n}")
        ft = PL.run_finetune(C.FinetuneConfig.create(smoke=SMOKE_TEST, seed=SEED), settings, pretrained_run=pre_dir)
        plotting.learning_curves(ft.hist, f"fine-tuning UBA from N={n}")
        plt.show()
        plotting.obs_vs_pred(ft.predictions, leads=(1, 7), title=f"UBA-KZ test (pretrain N={n})")
        plt.show()
""")

md("## 6. Сравнение по N")
code(r"""
from lstm_transfer_cluster_test import compare as CMP

pre = CMP.collect_pretrain(settings.runs_root, SMOKE_TEST, True)
ftt = CMP.collect_finetune(settings.runs_root, SMOKE_TEST, True)
if not ftt.empty:
    ftt = ftt[ftt["freeze_shared"] == False]
table = CMP.comparison_table(pre, ftt)
out = settings.runs_root / ("smoke" if SMOKE_TEST else "") / "compare"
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
md("""
**Где результаты:** `RUNS_ROOT/pretrain/...` и `RUNS_ROOT/finetune/...` (в smoke-режиме — `RUNS_ROOT/smoke/...`).
* В каждой папке запуска: `model_state.pt`, `scalers.pkl`, конфиги, `history.csv`, `train.log`, метрики (`summary.json`,
  `results_uba_test.json`, `predictions_test.csv`), `telemetry.jsonl`.
* Сводная таблица: `RUNS_ROOT/compare/comparison.csv`.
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
