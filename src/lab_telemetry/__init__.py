"""Lab-wide training telemetry for the shared Grafana dashboard (stdlib only, no project dependency).

    from lab_telemetry import TrainingReporter

    with TrainingReporter(project="my-project", domain="nlp", model_name="bert-base",
                          total_epochs=3, primary_metric="accuracy") as rep:
        for epoch in range(3):
            ...
            rep.report(epoch=epoch + 1, global_step=step, train_loss=tl, val_loss=vl, metric=acc)

Backends (config ``backends:`` or env LAB_TELEMETRY_BACKENDS): none, file, prometheus_pushgateway, mlflow.
See README.md next to this file.
"""
from .backends import Snapshot
from .core import TrainingReporter, current_user, gpu_name, load_config
from .exposition import METRICS, PREFIX, STATUS_CODES, render

__version__ = "0.1.0"
__all__ = ["TrainingReporter", "load_config", "current_user", "gpu_name", "render", "METRICS", "PREFIX",
           "STATUS_CODES", "Snapshot"]
