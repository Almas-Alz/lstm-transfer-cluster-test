"""Emulate several training runs of different groups, for showing the Grafana dashboard.

    python -m lab_telemetry.demo --gateway http://localhost:9091 [--minutes 10]
"""
from __future__ import annotations

import argparse
import logging
import math
import random
import threading
import time

from .core import TrainingReporter

RUNS = [
    # domain, model, metric, user, epochs, sec/epoch, fails_at
    ("hydrology", "LSTMStreamflow", "nse", "almas", 40, 8, None),
    ("hydrology", "LSTMStreamflow-finetune", "nse", "aigerim", 30, 5, None),
    ("nlp", "bert-base-kk", "accuracy", "daniyar", 12, 25, None),
    ("nlp", "llama-3-8b-lora", "perplexity", "saule", 20, 15, 9),
    ("vision", "resnet50", "accuracy", "timur", 25, 10, None),
]


def run_one(domain, model, metric, user, epochs, sec, fails_at, gateway, interval):
    rep = TrainingReporter(project=f"{domain}-demo", domain=domain, model_name=model, total_epochs=epochs,
                           primary_metric=metric, backends=["prometheus_pushgateway"], min_interval_sec=interval,
                           config={"pushgateway": {"url": gateway}}, extra_labels={"demo": "true"})
    rep.labels["user"] = user
    rep.labels["gpu_name"] = random.choice(["NVIDIA A100-SXM4-80GB", "NVIDIA RTX 6000 Ada", "NVIDIA RTX 5060 Ti"])
    steps = 100
    try:
        with rep:
            for ep in range(epochs):
                for s in range(steps):
                    time.sleep(sec / steps)
                    x = ep + s / steps
                    rep.report(epoch=x, global_step=ep * steps + s, train_loss=1.2 * math.exp(-x / 8) + 0.2 + random.gauss(0, .02),
                               samples_per_sec=random.gauss(5000, 300))
                    if fails_at is not None and x >= fails_at:
                        raise RuntimeError("CUDA out of memory (demo)")
                q = 1 - math.exp(-(ep + 1) / 6)
                val = {"nse": 0.2 + 0.6 * q, "accuracy": 0.5 + 0.45 * q, "perplexity": 30 - 22 * q}[metric]
                rep.report(epoch=ep + 1, val_loss=1.1 * math.exp(-(ep + 1) / 9) + 0.3, metric=val)
    except RuntimeError:
        pass


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gateway", default="http://localhost:9091")
    ap.add_argument("--interval", type=float, default=5.0)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ths = [threading.Thread(target=run_one, args=(*r, a.gateway, a.interval)) for r in RUNS]
    for t in ths:
        t.start(); time.sleep(2)
    for t in ths:
        t.join()


if __name__ == "__main__":
    main()
