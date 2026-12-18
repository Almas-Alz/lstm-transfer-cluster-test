# Всё в одном ноутбуке

`lstm_transfer_all_in_one.ipynb` — весь проект в одном файле, для JupyterLab на сервере без git и uv.

1. Загрузите в одну папку JupyterLab (**Upload**) два файла:
   * `lstm_transfer_all_in_one.ipynb`;
   * `cluster_data.tar` — локально `bash scripts/pack_for_cluster.sh` или из релиза `data-v1` на GitHub.
2. Откройте ноутбук и выполните **Run All**. По умолчанию `SMOKE_TEST = True` (проверка за 1–2 минуты).
3. Для настоящих запусков: `SMOKE_TEST = False`, `N_LIST = [100, 300, 500, 1000]`, затем **Run All**.
   После обрыва сессии снова **Run All**: готовые N пропускаются, незавершённые продолжаются с последней эпохи.

Ноутбук генерируется из `src/` командой `uv run python scripts/build_standalone_notebook.py`.
Руками его не править: после изменений кода пересобрать.
