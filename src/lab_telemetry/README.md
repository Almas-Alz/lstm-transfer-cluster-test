# lab_telemetry

Телеметрия обучения для общего дашборда Grafana лаборатории. Только стандартная библиотека Python,
без зависимостей: папку можно просто скопировать в свой проект.

```python
from lab_telemetry import TrainingReporter

with TrainingReporter(project="my-project", domain="nlp", model_name="bert-base",
                      total_epochs=10, primary_metric="accuracy") as rep:
    for epoch in range(10):
        for i, batch in enumerate(loader):
            ...
            if step % 50 == 0:
                rep.report(epoch=epoch + i / len(loader), global_step=step, train_loss=loss.item())
        rep.report(epoch=epoch + 1, val_loss=val_loss, metric=acc)
# выход из with -> finished; исключение / Ctrl-C -> failed
```

## Бэкенды
Бэкенды задаются аргументом `backends=[...]`, словарём `config` или переменной `LAB_TELEMETRY_BACKENDS`:

| бэкенд | что делает |
|---|---|
| `file` | по умолчанию: JSONL в `run_dir/telemetry.jsonl` или в `~/.lab_telemetry/<run_id>.jsonl` |
| `prometheus_pushgateway` | URL из `LAB_TELEMETRY_PUSHGATEWAY_URL` или `config={"pushgateway": {"url": ...}}`; basic auth через `LAB_TELEMETRY_PUSHGATEWAY_USER` / `_PASSWORD` |
| `mlflow` | заготовка, нужен `pip install mlflow` |
| `none` | выключено |

`report()` не делает ввода-вывода. Отправляет фоновый поток, не чаще `min_interval_sec` (10 с).
Если сервер недоступен, в лог пишется предупреждение, а обучение продолжается.

## Утилиты
* `python -m lab_telemetry.cleanup --gateway URL [--finished-ttl 6h] [--stale-ttl 24h] [--dry-run] [--loop 300]` —
  удаляет из Pushgateway завершённые и потерянные запуски.
* `python -m lab_telemetry.demo --gateway URL` — эмулятор нескольких запусков для показа дашборда.

Метрики, метки, дашборд и требования к администраторам описаны в разделе «Телеметрия» README репозитория
`lstm-transfer-cluster-test`. Дашборд лежит в `monitoring/grafana/dashboards/lab_training.json`.
