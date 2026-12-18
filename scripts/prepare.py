#!/usr/bin/env python
"""One-off data preparation for pretraining: raw Caravan CSV -> Parquet + JSON (see prepare.py).

    uv run python scripts/prepare.py                      # paths from config/settings.yaml
    uv run python scripts/prepare.py --samples 100 300 500 1000 1500
"""
import argparse
import logging

from lstm_transfer_cluster_test import constants as C
from lstm_transfer_cluster_test import prepare as P
from lstm_transfer_cluster_test.settings import load_settings


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", help="output dir (default: <prepared_root>/caravan5_filterseq180_h7)")
    ap.add_argument("--workers", type=int, default=None, help="worker processes (default: CPUs-1, max 10)")
    ap.add_argument("--force", action="store_true", help="rebuild even if up to date")
    ap.add_argument("--samples", type=int, nargs="+", default=C.SAMPLE_SIZES, help="sample sizes N to save")
    ap.add_argument("--seed", type=int, default=C.SAMPLE_SEED, help="sampling seed (reference: 42)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

    s = load_settings()
    out = args.out or P.default_prepared_dir(s.prepared_root)
    print(s.describe())
    meta = P.run_prepare(s.caravan_dir, out, workers=args.workers, force=args.force,
                         sample_sizes=args.samples, sample_seed=args.seed)
    print(f"\nprepared dir: {out}{'  (up to date, skipped)' if meta.get('skipped') else ''}")
    print(P.describe_meta(meta))
    print("\nbasins per region (candidates / passed / per sample N):")
    print(P.summary_table(out, args.samples, args.seed).to_string())
    print("\nrejections:")
    print(P.rejection_table(out).to_string())


if __name__ == "__main__":
    main()
