# CLAUDE.md

## Project
Transfer-learning experiment for 7-day streamflow forecasting with an LSTM:
pretraining on Caravan CAMELS basins (camels, camelsgb, camelsaus, camelsbr, camelscl), then
fine-tuning on one basin, UBA-KZ (the user's own data). The research question: how pretrain-test and
UBA-test quality depend on the number of pretraining basins N = 100 / 300 / 500 / 1000 (and more later).
Full runs happen on the lab GPU cluster via JupyterHub; the local machine (WSL, RTX 4050 6 GB) is
for development and smoke checks only.

## Ground truth
`notebooks/reference/LSTM_Transfer pretraining.ipynb` and `LSTM_Transfer finetuning.ipynb` (Colab).
The following MUST stay identical to them (results are compared with past Colab runs):
model `LSTMStreamflow` (incl. parameter names, strict=True loading), `smooth_joint_nse_star_loss`,
`REGION_SPLITS`, `UBA_SPLIT`, `EXCLUDE_YEARS`, features, statics, scalers (fit on pretraining train
rows; fine-tuning reuses the pretraining scalers), metrics, coverage-filter rules, sampling rule,
hyperparameters and the artifact files/format. All reference values live in
`src/lstm_transfer_cluster_test/constants.py`. Changing any of them needs an explicit OK from the user.
The coverage filter uses a 180+7 day window (`FILTER_SEQ_LEN`), not the training `SEQ_LEN=30`: that is how the
Colab basin list was built, and with it N=300/seed 42 reproduces the Colab log exactly (user decision 2026-12-18).

## Data rules
- Never substitute data. UBA fine-tuning uses only `$DATA_ROOT/input_data_uba/{dynamic_forcings,attributes}.csv`
  (NOT Caravan `ubakz`). If something does not match the reference or the Colab logs: stop and report.
- Raw Caravan CSVs are read only by `prepare` (once). Everything else reads the prepared Parquet + JSON.
- Synthetic data only in `tests/fixtures` (tests), never in notebooks.
- No `/content/drive`, no `google.colab`. Paths come from `config/settings.yaml` (template:
  `config/settings.example.yaml`) with env overrides (`DATA_ROOT`, `RUNS_ROOT`, ...), never from ~/.bashrc.

## Layout
- `src/lstm_transfer_cluster_test/` — shared code (settings, constants, prepare, data, uba, dataset,
  scaling, model, losses, metrics, training, runs, pipelines, compare, plotting, resources).
- `src/lab_telemetry/` — lab-wide telemetry, stdlib only, must NOT import from this project.
- `standalone/reference/` — the user's DGX Spark cluster docs + example (Ray 2.46.0 Client at
  `ray://dgx-ray-pytorch-head-svc.dgx-ray-test.svc:10001`, Python 3.12, GPUs only on Ray workers, workers see only
  read-only `/shared/datasets`, notebook-only writable `/research/spark-NN`). Not in git unless the user says so.
- `src/lstm_transfer_cluster_test/ray_runner.py` — Ray mode: one actor (1 GPU) per N runs pretrain+FT, code shipped
  via job-level `py_modules` in `connect()` (actor-level local dirs are rejected by Ray), data from
  `/shared/datasets/lstm_transfer` or the archive via `ray.put`, periodic backups into the notebook's RESULTS_ROOT,
  resume from backup. Local check: `uv sync --group ray` + local `ray start --head` (Ray Client server does not
  start in this WSL; use a direct `127.0.0.1:6390` address). Stop the local head afterwards.
- `standalone/lstm_transfer_all_in_one.ipynb` — GENERATED from src by `scripts/build_standalone_notebook.py`
  (whole code base as %%writefile cells, for JupyterLab without git/uv). Rebuild it after every code change.
- `notebooks/01..04_*.ipynb` — main interface (config cell tagged `parameters`, `SMOKE_TEST=True` by default).
- `scripts/` — thin CLI wrappers (`prepare.py`, `pretrain.py`, `finetune.py`), `pack_for_cluster.sh` (data archive) + `fetch_data_release.sh`
  (cluster: download it from the GitHub release data-v1),
  `sync_to_cluster.sh` (rsync, needs SSH), `smoke_all.sh`,
  `slurm_pretrain.sbatch` (example).
- `monitoring/` — Grafana dashboard + docker-compose demo (Docker is NOT available in this WSL: do not install it).
  The dashboard may only use metrics listed in `lab_telemetry.exposition.METRICS` (a test checks this).
- `tests/` — pytest; `tests/fixtures/reference_impl.py` = verbatim copies of reference functions (do not edit),
  `tests/fixtures/synthetic.py` = synthetic data generator (tests only).

## Commands
```bash
uv sync                                   # env (torch cu128)
uv run python -m ipykernel install --user --name lstm-transfer --display-name "Python (lstm-transfer)"
uv run pytest -q                          # tests (synthetic fixtures; `-m data` ones need real data)
uv run python scripts/prepare.py          # one-off data preparation (Parquet + JSON)
uv run python scripts/pretrain.py --smoke # smoke pretraining
uv run python scripts/finetune.py --smoke # smoke fine-tuning from the latest smoke pretrain run
bash scripts/smoke_all.sh                 # whole pipeline + all notebooks in smoke mode
```

## Working rules
- Talk to the user in Russian.
- After each change: run the smoke check (and pytest), then commit.
- Keep notebooks thin: config, calls into the package, printed output, plots. Commit them without outputs.
- Do not run full trainings locally.
