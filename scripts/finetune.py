#!/usr/bin/env python
"""Fine-tuning on UBA-KZ (data: paths.uba_dir) from a pretrain run (same functions as 03_finetune.ipynb).

    uv run python scripts/finetune.py --smoke                       # latest finished smoke pretrain run, 2 epochs
    uv run python scripts/finetune.py --n 300                        # latest finished N=300 pretrain run
    uv run python scripts/finetune.py --pretrained-run runs/pretrain/.../seq30_hid64_20261218_120000
    uv run python scripts/finetune.py --all                          # every finished pretrain run without FT yet
"""
import argparse

from lstm_transfer_cluster_test import constants as C
from lstm_transfer_cluster_test import pipelines as PL
from lstm_transfer_cluster_test.runs import list_runs, load_json, rel_to
from lstm_transfer_cluster_test.settings import load_settings


def already_finetuned(settings, smoke, pre_rel, seed, freeze) -> bool:
    base = settings.runs_root / ("smoke" if smoke else "") / "finetune"
    for r in list_runs(base, "*/*/n*/seed*/seq*", statuses=("finished",)):
        c = load_json(r / "config.json") if (r / "config.json").exists() else {}
        if c.get("pretrained_run_dir") == pre_rel and c.get("seed") == seed and c.get("freeze_shared") == freeze:
            return True
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="2 epochs on the real UBA data, from a smoke pretrain run")
    ap.add_argument("--pretrained-run", default="latest", help='"latest" (default) or a pretrain run dir')
    ap.add_argument("--n", type=int, help="with latest: N of the pretrain run")
    ap.add_argument("--pretrain-seed", type=int, help="with latest: seed of the pretrain run")
    ap.add_argument("--all", action="store_true", help="fine-tune every finished pretrain run that has no FT yet")
    ap.add_argument("--seed", type=int, help="fine-tuning seed (default 42)")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--freeze-shared", action="store_true", help="freeze lstm_shared (train stream branch + head)")
    ap.add_argument("--telemetry", help="override telemetry backends, e.g. file,prometheus_pushgateway or none")
    args = ap.parse_args()
    settings = load_settings()
    backends = args.telemetry.split(",") if args.telemetry else None

    def reporter(sess):
        return PL.make_reporter(sess, backends)

    def cfg():
        return C.FinetuneConfig.create(smoke=args.smoke, seed=args.seed, epochs=args.epochs,
                                       freeze_shared=True if args.freeze_shared else None)

    if args.all:
        runs = PL.find_pretrain_runs(settings, args.smoke, args.n, args.pretrain_seed)
        todo = [r for r in runs if not already_finetuned(settings, args.smoke, rel_to(r, settings.runs_root),
                                                          cfg().seed, cfg().freeze_shared)]
        print(f"{len(runs)} finished pretrain runs, {len(todo)} without fine-tuning")
        for r in todo:
            PL.run_finetune(cfg(), settings, pretrained_run=r, reporter_factory=reporter)
        return
    sess = PL.run_finetune(cfg(), settings, args.pretrained_run, args.n, args.pretrain_seed,
                           reporter_factory=reporter)
    print(f"\nFT RUN DIR: {sess.run_dir}")


if __name__ == "__main__":
    main()
