#!/usr/bin/env python
"""Pretraining on N Caravan CAMELS basins (same functions as notebooks/02_pretrain.ipynb).

    uv run python scripts/pretrain.py --smoke                 # N=10, 2 epochs, 20 steps/epoch
    uv run python scripts/pretrain.py --n 300 --seed 42       # full run (reference hyperparameters)
    uv run python scripts/pretrain.py --n 300 --resume        # continue the newest unfinished N=300 run
    uv run python scripts/pretrain.py --resume runs/pretrain/.../seq30_hid64_20261218_120000
    uv run python scripts/pretrain.py --n 300 --resume auto   # batch jobs: continue or start
"""
import argparse

from lstm_transfer_cluster_test import constants as C
from lstm_transfer_cluster_test import pipelines as PL
from lstm_transfer_cluster_test.settings import load_settings


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="quick pipeline check (N=10, 2 epochs, 20 steps, batch 64)")
    ap.add_argument("--n", type=int, help="number of pretraining basins N (nested sample)")
    ap.add_argument("--seed", type=int, help="training seed (default 42)")
    ap.add_argument("--sample-seed", type=int, help="basin sampling seed (default 42)")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--max-steps-per-epoch", type=int)
    ap.add_argument("--amp", choices=["none", "bf16"], help="default: compute.amp from settings")
    ap.add_argument("--num-workers", help="DataLoader workers (int or auto)")
    ap.add_argument("--resume", nargs="?", const=True, default=False,
                    help="continue the newest unfinished run, or the given run dir; "
                         "'--resume auto': continue if there is one, else start a new run")
    ap.add_argument("--no-eval", action="store_true", help="skip the test-years evaluation")
    ap.add_argument("--telemetry", help="override telemetry backends, e.g. file,prometheus_pushgateway or none")
    args = ap.parse_args()

    nw = args.num_workers
    if nw is not None and nw != "auto":
        nw = int(nw)
    cfg = C.PretrainConfig.create(smoke=args.smoke, n_basins=args.n, seed=args.seed, sample_seed=args.sample_seed,
                                  epochs=args.epochs, batch=args.batch, max_steps_per_epoch=args.max_steps_per_epoch,
                                  amp=args.amp, num_workers=nw)
    settings = load_settings()
    sess = PL.start_pretrain(cfg, settings, resume=args.resume)
    PL.load_pretrain_data(sess)
    PL.prepare_pretrain(sess)
    backends = args.telemetry.split(",") if args.telemetry else None
    with PL.make_reporter(sess, backends) as rep:  # exception / Ctrl-C -> status "failed"
        PL.train_pretrain(sess, rep)
    if not args.no_eval:
        PL.evaluate_pretrain(sess)
    print(f"\nRUN DIR: {sess.run_dir}")


if __name__ == "__main__":
    main()
